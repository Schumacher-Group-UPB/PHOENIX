"""Tests for argv preparation, launching, sidecars and batch-mode plumbing."""

from __future__ import annotations

import json
import os

import pytest

from pyphoenix import runner
from pyphoenix._batch import _batch_line
from pyphoenix._spec import quote_token


def _binary(tmp_path):
    path = tmp_path / "PHOENIX"
    path.write_text("", encoding="utf-8")
    return path


def test_prepare_args_forces_npy_and_replaces_format(tmp_path):
    prepared = runner._prepare_args(
        ["--system", "gpscalar", "--outputFileType", "txt", "--tmax", 1],
        path=tmp_path / "out",
    )
    assert prepared[-6:] == ["--path", str(tmp_path / "out"), "--process", "output", "type", "npy"]
    assert "txt" not in prepared


def test_run_builds_command_and_output_path(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command, cwd=cwd, quiet=quiet, env=env)
        return 0, "ok\n"

    monkeypatch.setattr(runner, "_launch", fake_launch)
    result = runner.run(
        ["--system", "gpscalar", "--N", 8, 8],
        binary=binary,
        cwd=tmp_path,
        path="results",
        quiet=True,
    )

    assert captured["command"][0] == str(binary)
    assert captured["command"][-4:] == ["--process", "output", "type", "npy"]
    assert ("--path", "results") == tuple(captured["command"][-6:-4])
    assert result.path == str((tmp_path / "results").resolve())
    assert result.returncode == 0
    assert result.ok
    assert not hasattr(result, "load")


def test_run_writes_a_launch_sidecar(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))

    result = runner.run(["--system", "gpscalar"], binary=binary, cwd=tmp_path, path="results")

    sidecar = json.loads((tmp_path / "results" / runner.SIDECAR_NAME).read_text(encoding="utf-8"))
    assert sidecar["schema"] == 1
    assert sidecar["args"] == result.args
    assert sidecar["path"] == result.path
    assert sidecar["command"][0] == str(binary)
    assert sidecar["returncode"] == 0
    assert sidecar["started"] and sidecar["finished"]


def test_run_can_skip_recording(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))
    runner.run(
        ["--system", "gpscalar"], binary=binary, cwd=tmp_path, path="results", record=False
    )
    assert not (tmp_path / "results" / runner.SIDECAR_NAME).exists()


def test_run_sidecar_records_a_launch_failure(tmp_path, monkeypatch):
    binary = _binary(tmp_path)

    def boom(*a, **k):
        raise OSError("cannot start")

    monkeypatch.setattr(runner, "_launch", boom)
    with pytest.raises(OSError):
        runner.run(["--system", "gpscalar"], binary=binary, cwd=tmp_path, path="results")

    sidecar = json.loads((tmp_path / "results" / runner.SIDECAR_NAME).read_text(encoding="utf-8"))
    assert "cannot start" in sidecar["error"]
    assert "returncode" not in sidecar


def test_run_without_path_uses_solver_default(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))
    result = runner.run(["--system", "gpscalar"], binary=binary, cwd=tmp_path)
    assert result.path == str((tmp_path / "data").resolve())


def test_run_check_raises(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (2, "boom"))
    with pytest.raises(runner.PhoenixError) as excinfo:
        runner.run(["--system", "gpscalar"], binary=binary, cwd=tmp_path)
    assert "boom" in str(excinfo.value)


def test_run_batch_writes_spec_and_returns_runs(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command, cwd=cwd)
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    batch = runner.run_batch(
        [
            ["--system", "gpscalar", "--tmax", 1],
            ["--system", "gpscalar", "--tmax", 2],
        ],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        quiet=True,
    )

    spec = tmp_path / "runs" / "scan.spec.txt"
    assert spec.is_file()
    lines = spec.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(line.endswith("--process output type npy") for line in lines)
    assert captured["command"][1:3] == ["--runs", str(spec)]
    assert captured["command"][3:7] == ["path", str(tmp_path / "runs"), "name", "scan"]
    assert "skip" not in captured["command"]
    assert [os.path.basename(run.path) for run in batch] == ["scan_000", "scan_001"]
    assert batch.root == str(tmp_path / "runs")
    assert batch.name == "scan"
    assert batch.executed == 2 and batch.skipped == 0
    for run in batch:
        assert (tmp_path / "runs" / os.path.basename(run.path) / runner.SIDECAR_NAME).is_file()


def test_run_batch_rejects_newlines_in_arguments(tmp_path):
    binary = _binary(tmp_path)
    with pytest.raises(ValueError):
        runner.run_batch(
            [["--system", "gpscalar", "--note", "two\nlines"]],
            binary=binary,
            cwd=tmp_path,
        )


def test_quote_token_matches_the_solver_rules():
    assert quote_token("plain") == "plain"
    assert quote_token(r"C:\path\to") == r"C:\path\to"
    assert quote_token("two words") == '"two words"'
    assert quote_token("") == '""'
    assert quote_token('a"b') == '"a\\"b"'
    assert quote_token("a#b") == '"a#b"'
    assert quote_token("a'b") == '"a\'b"'
    assert quote_token("a\\b c") == '"a\\\\b c"'


def test_run_batch_quotes_spec_tokens(tmp_path, monkeypatch):
    from pyphoenix._spec import split_args

    binary = _binary(tmp_path)
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))
    args = ["--system", "gpscalar", "--name", "has space", "--note", "a#b"]
    runner.run_batch(
        [args],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        quiet=True,
        progress=False,
    )

    line = (tmp_path / "runs" / "scan.spec.txt").read_text(encoding="utf-8").splitlines()[0]
    assert '"has space"' in line
    assert '"a#b"' in line
    assert split_args(line) == [*args, "-headless", "--process", "output", "type", "npy"]


def _completed_run(root, name, index, line):
    """Create the minimum a finished run leaves behind (for resume tests)."""
    from pyphoenix.results import MANIFEST_NAME

    run_dir = root / ("%s_%03d" % (name, index))
    run_dir.mkdir(parents=True)
    (run_dir / MANIFEST_NAME).write_text(
        json.dumps({"schema": 1, "grid": {"N": [8, 8]}, "system": {"name": "gpscalar"},
                    "outputs": {"matrices": ["psi"]}}),
        encoding="utf-8",
    )
    (run_dir / "psi.npy").write_bytes(b"")
    return run_dir


def test_run_batch_skip_existing_marks_and_skips(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    lines = [
        "--system gpscalar --tmax 1 -headless --process output type npy",
        "--system gpscalar --tmax 2 -headless --process output type npy",
    ]
    root.mkdir()
    (root / "scan.spec.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _completed_run(root, "scan", 0, lines[0])

    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command)
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    batch = runner.run_batch(
        [
            ["--system", "gpscalar", "--tmax", 1],
            ["--system", "gpscalar", "--tmax", 2],
        ],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        skip_existing=True,
        quiet=True,
    )

    assert captured["command"][-2:] == ["skip", "0"]
    assert batch.skipped == 1 and batch.executed == 1
    assert batch[0].skipped and not batch[1].skipped
    sidecar = json.loads(
        (root / "scan_000" / runner.SIDECAR_NAME).read_text(encoding="utf-8")
    )
    assert sidecar["skipped"] is True


def test_run_batch_skip_existing_launches_nothing_when_all_done(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    lines = ["--system gpscalar --tmax 1 -headless --process output type npy"]
    root.mkdir()
    (root / "scan.spec.txt").write_text(lines[0] + "\n", encoding="utf-8")
    _completed_run(root, "scan", 0, lines[0])

    def should_not_launch(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("PHOENIX was launched although every run was complete")

    monkeypatch.setattr(runner, "_launch", should_not_launch)
    batch = runner.run_batch(
        [["--system", "gpscalar", "--tmax", 1]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        skip_existing=True,
    )

    assert batch.returncode == 0
    assert batch.skipped == 1 and batch.executed == 0
    assert batch[0].skipped


def test_run_batch_records_a_launch_failure(tmp_path, monkeypatch):
    binary = _binary(tmp_path)

    def boom(*a, **k):
        raise OSError("cannot start")

    monkeypatch.setattr(runner, "_launch", boom)
    with pytest.raises(OSError):
        runner.run_batch(
            [["--system", "gpscalar"]], binary=binary, cwd=tmp_path, root="runs", name="scan"
        )

    sidecar = json.loads(
        (tmp_path / "runs" / "scan_000" / runner.SIDECAR_NAME).read_text(encoding="utf-8")
    )
    assert "cannot start" in sidecar["error"]


def test_run_batch_reruns_changed_lines(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    root.mkdir()
    (root / "scan.spec.txt").write_text(
        "--system gpscalar --tmax 1 -headless --process output type npy\n", encoding="utf-8"
    )
    _completed_run(root, "scan", 0, "old")

    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command)
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    batch = runner.run_batch(
        [["--system", "gpscalar", "--tmax", 2]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        skip_existing=True,
    )
    assert "skip" not in captured["command"]
    assert batch.skipped == 0


def test_batch_line_parser():
    parsed = _batch_line("?  | [ 3/75] C:\\tmp\\runs\\scan_002/  (skipped)\n")
    assert parsed == (3, 75, "scan_002", True)
    assert _batch_line("no banner here") is None
    plain = _batch_line("\x1b[90m|\x1b[0m [1/2] /tmp/runs/scan_000/")
    assert plain is not None and plain[:3] == (1, 2, "scan_000")


def test_run_batch_prints_progress(tmp_path, monkeypatch, capsys):
    binary = _binary(tmp_path)

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        on_line("[1/2] %s\n" % (tmp_path / "runs" / "scan_000"))
        on_line("[2/2] %s\n" % (tmp_path / "runs" / "scan_001"))
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    runner.run_batch(
        [["--system", "gpscalar", "--tmax", 1], ["--system", "gpscalar", "--tmax", 2]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        quiet=True,
        progress=True,
    )

    output = capsys.readouterr().out
    assert "pyphoenix: batch scan - 2 run(s)" in output
    assert "[1/2] scan_000" in output
    assert "[2/2] scan_001" in output
    assert "pyphoenix: batch finished" in output


def test_run_batch_progress_can_be_disabled(tmp_path, monkeypatch, capsys):
    binary = _binary(tmp_path)

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        on_line("[1/1] %s\n" % (tmp_path / "runs" / "scan_000"))
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    runner.run_batch(
        [["--system", "gpscalar"]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        quiet=True,
        progress=False,
    )
    assert "pyphoenix:" not in capsys.readouterr().out


def test_run_batch_reports_when_everything_is_skipped(tmp_path, monkeypatch, capsys):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    lines = ["--system gpscalar --tmax 1 -headless --process output type npy"]
    root.mkdir()
    (root / "scan.spec.txt").write_text(lines[0] + "\n", encoding="utf-8")
    _completed_run(root, "scan", 0, lines[0])

    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    runner.run_batch(
        [["--system", "gpscalar", "--tmax", 1]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        skip_existing=True,
        progress=True,
    )
    assert "nothing to run" in capsys.readouterr().out


def test_run_clean_removes_previous_output(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    out = tmp_path / "results"
    out.mkdir()
    (out / "stale.npy").write_bytes(b"stale")
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))

    runner.run(["--system", "gpscalar"], binary=binary, cwd=tmp_path, path="results",
               clean=True)

    assert not (out / "stale.npy").exists()
    assert (out / runner.SIDECAR_NAME).is_file()


def test_run_batch_clean_removes_stale_outputs(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    run_dir = root / "scan_000"
    run_dir.mkdir(parents=True)
    (run_dir / "stale.npy").write_bytes(b"stale")
    monkeypatch.setattr(runner, "_launch", lambda *a, **k: (0, ""))

    runner.run_batch(
        [["--system", "gpscalar"]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        clean=True,
    )

    assert not (run_dir / "stale.npy").exists()
    assert (run_dir / runner.SIDECAR_NAME).is_file()


def test_run_batch_clean_leaves_skipped_runs_untouched(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    root = tmp_path / "runs"
    lines = ["--system gpscalar --tmax 1 -headless --process output type npy"]
    root.mkdir()
    (root / "scan.spec.txt").write_text(lines[0] + "\n", encoding="utf-8")
    run_dir = _completed_run(root, "scan", 0, lines[0])
    (run_dir / "stale.npy").write_bytes(b"keep")

    def should_not_launch(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("skipped run was launched")

    monkeypatch.setattr(runner, "_launch", should_not_launch)
    runner.run_batch(
        [["--system", "gpscalar", "--tmax", 1]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        skip_existing=True,
        clean=True,
        progress=False,
    )

    assert (run_dir / "stale.npy").is_file()
    assert (run_dir / "psi.npy").is_file()

def test_prepare_args_defaults_to_headless(tmp_path):
    prepared = runner.prepare(["--system", "gpscalar"], path=tmp_path / "out")
    assert "-headless" in prepared
    assert prepared[-6:] == ["--path", str(tmp_path / "out"), "--process", "output", "type", "npy"]


def test_prepare_args_does_not_duplicate_headless(tmp_path):
    prepared = runner.prepare(["-headless", "--system", "gpscalar"], path=tmp_path / "out")
    assert prepared.count("-headless") == 1


def test_prepare_args_gui_strips_render_switches(tmp_path):
    prepared = runner.prepare(
        ["-headless", "-norender", "-nosfml", "--system", "gpscalar"],
        path=tmp_path / "out",
        gui=True,
    )
    assert "-headless" not in prepared
    assert "-norender" not in prepared
    assert "-nosfml" not in prepared
    assert "-start" in prepared


def test_runstring_is_copy_pasteable(tmp_path):
    binary = _binary(tmp_path)
    text = runner.runstring(["--system", "gpscalar"], binary=binary, path="results")
    assert str(binary) in text
    assert "-headless" in text
    assert "--process output type npy" in text


def test_run_gui_returns_the_created_run_directory(tmp_path, monkeypatch):
    binary = tmp_path / "PHOENIX_GUI"
    binary.write_text("", encoding="utf-8")
    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command)
        run_dir = tmp_path / "results" / "run_001"
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
        return 0, "Run output directory: '%s'\n" % run_dir

    monkeypatch.setattr(runner, "_launch", fake_launch)
    result = runner.run(
        ["--system", "gpscalar"], binary=binary, cwd=tmp_path, path="results", gui=True
    )

    assert "-start" in captured["command"]
    assert "-headless" not in captured["command"]
    assert captured["command"][-4:] == ["--process", "output", "type", "npy"]
    assert result.path == str((tmp_path / "results" / "run_001").resolve())
    assert (tmp_path / "results" / "run_001" / runner.SIDECAR_NAME).is_file()
    assert not (tmp_path / "results" / runner.SIDECAR_NAME).exists()


def test_run_batch_gui_keyword(tmp_path, monkeypatch):
    binary = tmp_path / "PHOENIX_GUI"
    binary.write_text("", encoding="utf-8")
    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command)
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    runner.run_batch(
        [["--system", "gpscalar"], ["--system", "gpscalar"], ["--system", "gpscalar"]],
        binary=binary,
        cwd=tmp_path,
        root="runs",
        name="scan",
        gui=[0, 2],
        quiet=True,
        progress=False,
    )

    assert captured["command"][-3:] == ["gui", "0", "2"]
    line = (tmp_path / "runs" / "scan.spec.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "-headless" in line


def test_run_batch_gui_all(tmp_path, monkeypatch):
    binary = tmp_path / "PHOENIX_GUI"
    binary.write_text("", encoding="utf-8")
    captured = {}

    def fake_launch(command, *, cwd, quiet, env, on_line=None):
        captured.update(command=command)
        return 0, ""

    monkeypatch.setattr(runner, "_launch", fake_launch)
    runner.run_batch(
        [["--system", "gpscalar"]],
        binary=binary,
        cwd=tmp_path,
        gui=True,
        quiet=True,
        progress=False,
    )
    assert captured["command"][-1] == "gui"
