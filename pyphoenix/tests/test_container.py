"""Tests for the container launch path (no docker, no solver required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pyphoenix import container, runner


class _Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.fixture
def fake_docker(monkeypatch):
    """Record docker calls and answer them from a script."""
    calls: list[list[str]] = []
    answers: dict[str, _Result] = {}

    def fake(args, *, timeout=600.0, check=True):
        calls.append(list(args))
        key = " ".join(args[:2])
        result = answers.get(key, _Result())
        if check and result.returncode != 0:
            raise container.ContainerError("boom: %s" % key)
        return result

    monkeypatch.setattr(container, "_docker", fake)
    monkeypatch.setattr(container, "docker_binary", lambda: "docker")
    return calls, answers


def test_image_reference_names_lanes():
    assert container.image_reference("vulkan", tag="1.2.3").endswith(":1.2.3-vulkan")
    assert container.image_reference("cuda", repository="ghcr.io/x/y", tag="latest") == (
        "ghcr.io/x/y:latest-cuda13.3"
    )
    with pytest.raises(ValueError):
        container.image_reference("rocm")


def test_host_workspace_is_absolute_and_follows_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert container.host_workspace(None, None) == tmp_path.resolve()
    assert container.host_workspace("out", None) == (tmp_path / "out").resolve()
    assert container.host_workspace(tmp_path / "deep", tmp_path) == (tmp_path / "deep").resolve()


def test_run_command_mounts_workspace_and_jit_cache(tmp_path, fake_docker, monkeypatch):
    calls, _ = fake_docker
    monkeypatch.setattr(container, "_is_windows", lambda: True)
    monkeypatch.setattr(container, "host_has_nvidia", lambda: True)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    launch = container.run_command(
        "ghcr.io/x/y:latest-cuda", variant="cuda", workspace=tmp_path, env={"PHOENIX_PRECISION": "fp64"}
    )
    command = list(launch.command)

    assert command[0] == "docker" and command[1] == "run"
    assert "--rm" in command and "--init" in command
    # GPU flags only for the CUDA lane, and only when the host has a driver.
    assert command[command.index("--gpus") + 1] == "all"
    assert "NVIDIA_DRIVER_CAPABILITIES=all" in command
    # Windows mounts the workspace at /work, POSIX keeps the host path.
    assert launch.container_workspace == container.WINDOWS_MOUNT
    assert any(str(tmp_path) in part for part in command)
    assert "PHOENIX_PRECISION=fp64" in command
    assert command[-1] == "ghcr.io/x/y:latest-cuda"


def test_run_command_no_gpu_flags_without_driver(tmp_path, fake_docker, monkeypatch):
    monkeypatch.setattr(container, "_is_windows", lambda: False)
    monkeypatch.setattr(container, "host_has_nvidia", lambda: False)
    monkeypatch.setattr(container, "host_has_dri", lambda: False)

    launch = container.run_command("phoenix:vulkan", variant="vulkan", workspace=tmp_path)
    assert "--gpus" not in launch.command
    assert "--device" not in launch.command
    assert launch.container_workspace == str(tmp_path)


def test_probe_parses_and_caches(tmp_path, fake_docker, monkeypatch):
    calls, answers = fake_docker
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    answers["image inspect"] = _Result(stdout="sha256:abc\n")
    answers["run --rm"] = _Result(
        stdout=json.dumps(
            [
                {"backend": "vulkan", "name": "llvmpipe (LLVM 20)", "description": "CPU (software)"},
                {"backend": "vulkan", "name": "NVIDIA GeForce RTX 3070 Ti", "description": "fp32"},
            ]
        )
    )

    caps = container.probe("phoenix:vulkan")
    assert len(caps.devices) == 2
    assert not caps.software_only
    assert len(caps.gpu_devices) == 1
    cached = list((tmp_path / "cache" / "pyphoenix" / "containers").glob("*.json"))
    assert cached, "probe result should be cached per digest"

    before = len([c for c in calls if c[0] == "run"])
    container.probe("phoenix:vulkan")  # cache hit: no second probe run
    assert len([c for c in calls if c[0] == "run"]) == before


def test_probe_puts_run_options_after_run(tmp_path, fake_docker, monkeypatch):
    """--gpus/-e are `docker run` options; putting them before `run` fails."""
    calls, answers = fake_docker
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(container, "host_has_nvidia", lambda: True)
    answers["image inspect"] = _Result(stdout="sha256:abc\n")

    container.probe("phoenix:cuda")

    probe_call = [call for call in calls if "run" in call][0]
    assert probe_call[0] == "run", probe_call
    assert probe_call.index("--gpus") > probe_call.index("run")


def test_prepare_launch_prefers_present_variant(tmp_path, fake_docker, monkeypatch):
    _, answers = fake_docker
    answers["image inspect"] = _Result(returncode=1, stderr="no such image")
    monkeypatch.setattr(
        container, "image_present", lambda ref: ref.endswith("-vulkan")
    )
    launch = container.prepare_launch(workspace=tmp_path)
    assert launch.reference.endswith("-vulkan")


def test_prepare_launch_pulls_requested_lane(tmp_path, fake_docker, monkeypatch):
    calls, answers = fake_docker
    answers["image inspect"] = _Result(returncode=1)
    pulled: list[str] = []

    def fake_pull(reference):
        pulled.append(reference)
        return "sha256:deadbeef"

    monkeypatch.setattr(container, "image_present", lambda ref: bool(pulled))
    monkeypatch.setattr(container, "pull", fake_pull)

    launch = container.prepare_launch(backend="cuda", pull_if_missing=True, workspace=tmp_path)
    assert pulled == [launch.reference]
    assert launch.reference.endswith("-cuda13.3")


def test_prepare_launch_without_image_explains_itself(tmp_path, fake_docker, monkeypatch):
    monkeypatch.setattr(container, "image_present", lambda ref: False)
    with pytest.raises(container.ContainerError) as excinfo:
        container.prepare_launch(workspace=tmp_path)
    assert "no PHOENIX container image found" in str(excinfo.value)


def test_runner_uses_container_when_no_executable(tmp_path, monkeypatch):
    """runtime='auto' with no binary falls through to docker; --path is remapped."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_resolve_binary", _raise_not_found)
    monkeypatch.setattr(container, "image_present", lambda ref: True)
    monkeypatch.setattr(container, "image_digest", lambda ref: "sha256:feed")

    seen: dict = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        seen["command"] = list(command)
        return 0, "ok\n"

    monkeypatch.setattr(runner, "_launch", fake_launch)

    result = runner.run(["--system", "gpscalar", "--N", "16", "16"], path="out")

    command = seen["command"]
    assert Path(command[0]).name.lower().startswith("docker")
    assert "run" in command
    assert result.path == str((tmp_path / "out").resolve())
    # The workspace is mounted, and --path points at the container mount.
    joined = " ".join(command)
    assert container.WINDOWS_MOUNT in joined if sys.platform == "win32" else str(tmp_path) in joined


def test_runner_rejects_absolute_windows_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_resolve_binary", _raise_not_found)
    monkeypatch.setattr(runner.os, "name", "nt")

    with pytest.raises(ValueError) as excinfo:
        runner.run(["--config", r"D:\data\run.txt"], runtime="docker")
    assert "absolute Windows paths" in str(excinfo.value)


def test_runner_native_wins(monkeypatch, tmp_path):
    """A local executable means the container path is never consulted."""
    monkeypatch.setattr(runner, "_resolve_binary", lambda binary, directory: str(tmp_path / "PHOENIX_GUI"))
    monkeypatch.setattr(
        container, "prepare_launch", lambda **kwargs: pytest.fail("container must not be used")
    )
    monkeypatch.setattr(runner, "_launch", lambda command, **kwargs: (0, "ok\n"))
    result = runner.run(["--system", "gpscalar"])
    assert result.command[0] == str(tmp_path / "PHOENIX_GUI")


def _raise_not_found(binary=None, directory=None):
    raise runner.BinaryNotFoundError("no binary")
