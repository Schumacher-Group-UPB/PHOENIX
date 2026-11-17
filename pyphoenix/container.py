"""Run PHOENIX inside a container image.

:mod:`pyphoenix.binary` answers "which executable do I launch?".  This module
answers the other half of the question: *when the executable is a container
image, what exactly do I type?*  It owns

* which image reference to use (variant ``vulkan`` or ``cuda``, tag, overrides),
* capability probing (does this image see a real GPU, or only a software
  rasterizer such as ``llvmpipe``/``lavapipe``?),
* the ``docker run`` argv, including the bind mounts and the host->container
  path mapping,
* a small on-disk cache so probing happens once per image digest.

Design rules that keep this predictable:

* **Native wins.**  Nothing here is consulted while a local executable exists;
  :func:`pyphoenix.run` only calls into this module when it has to.
* **The image is the unit of truth.**  Everything is derived from the image
  reference and its digest, so a re-pull invalidates the cached capabilities
  automatically.
* **POSIX hosts mount the workspace at its own absolute path**, so no argument
  has to be rewritten.  Windows cannot do that (``D:\\...`` does not exist in a
  Linux container), so the workspace is mounted at :data:`WINDOWS_MOUNT` and
  ``--path`` is rewritten to it; any other absolute host path is rejected
  rather than silently mis-mounted.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

__all__ = [
    "IMAGE_ENV",
    "RUNTIME_ENV",
    "DEFAULT_REPOSITORY",
    "DEFAULT_TAG",
    "VARIANTS",
    "ContainerError",
    "Capabilities",
    "Launch",
    "docker_binary",
    "host_has_nvidia",
    "host_has_dri",
    "image_reference",
    "image_present",
    "image_digest",
    "present_variants",
    "pull",
    "probe",
    "prepare_launch",
    "run_command",
]

IMAGE_ENV = "PHOENIX_IMAGE"
RUNTIME_ENV = "PHOENIX_RUNTIME"
REPOSITORY_ENV = "PHOENIX_IMAGE_REPOSITORY"
TAG_ENV = "PHOENIX_IMAGE_TAG"

DEFAULT_REPOSITORY = "ghcr.io/davidsteinmeyer/phoenix_new"
DEFAULT_TAG = "latest"

#: Image variants, most capable first.  ``cuda`` ships ``PHOENIX_GUI_cuda_vulkan``
#: (CUDA with a Vulkan fallback); ``vulkan`` ships ``PHOENIX_GUI_vulkan`` and
#: needs no CUDA toolkit at run time.
VARIANTS: tuple[str, ...] = ("cuda", "vulkan")

#: Per-lane tag suffix.  The CUDA lane names its toolkit, so two toolkit builds
#: can coexist in the registry: ``v0.9.3-vulkan`` / ``v0.9.3-cuda13.3``.
CUDA_LANE_SUFFIX_ENV = "PHOENIX_CUDA_LANE"
DEFAULT_CUDA_LANE = "cuda13.3"

#: Where the host workspace is mounted when the host paths cannot be reused.
WINDOWS_MOUNT = "/work"

#: The container-side JIT cache (PHOENIX defaults to ``~/.cache/phoenix``).
CONTAINER_JIT_CACHE = "/root/.cache/phoenix"

_PROBE_SCHEMA = 1


class ContainerError(RuntimeError):
    """Raised when the container route is requested but cannot be taken."""


def _is_windows() -> bool:
    return platform.system() == "Windows"


def docker_binary() -> Optional[str]:
    """Path of the docker client, or ``None`` when it is not installed."""
    return shutil.which("docker")


def _require_docker() -> str:
    docker = docker_binary()
    if docker is None:
        raise ContainerError(
            "No 'docker' executable on PATH. Install Docker Desktop (Windows/macOS) "
            "or docker-ce (Linux), start it, and retry - or pass runtime='native'."
        )
    return docker


def _docker(
    args: Sequence[str],
    *,
    timeout: float = 600.0,
    check: bool = True,
) -> subprocess.CompletedProcess:
    command = [_require_docker(), *args]
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - environment dependent
        raise ContainerError("docker %s timed out after %.0fs" % (args[0], timeout)) from exc
    except OSError as exc:  # pragma: no cover - environment dependent
        raise ContainerError("could not run docker: %s" % exc) from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ContainerError(
            "docker %s failed (exit %d): %s" % (args[0], proc.returncode, detail or "no output")
        )
    return proc


def _repository() -> str:
    return os.environ.get(REPOSITORY_ENV) or DEFAULT_REPOSITORY


def _default_tag() -> str:
    return os.environ.get(TAG_ENV) or DEFAULT_TAG


def lane_suffix(variant: str) -> str:
    """Tag suffix of *variant*: ``vulkan`` or ``cuda13.3`` (env-overridable)."""
    if variant == "cuda":
        return os.environ.get(CUDA_LANE_SUFFIX_ENV) or DEFAULT_CUDA_LANE
    return variant


def _variant_of(reference: str) -> str:
    """Which lane an image reference belongs to, from its tag or name."""
    text = reference.lower()
    if "cuda" in text:
        return "cuda"
    if "vulkan" in text:
        return "vulkan"
    raise ContainerError(
        "cannot tell whether %r is the cuda or the vulkan lane; pass variant explicitly "
        "via image_reference() or name the tag '...-vulkan'/'-cuda13.3'" % reference
    )


def image_reference(
    variant: str = "vulkan",
    *,
    tag: Optional[str] = None,
    repository: Optional[str] = None,
) -> str:
    """Build ``<repository>:<tag>-<lane>``, e.g. ``…:v0.9.3-cuda13.3``.

    ``image=`` overrides in :func:`pyphoenix.run` replace this entirely, which is
    how a locally built image (``phoenix:vulkan``) is used.
    """
    if variant not in VARIANTS:
        raise ValueError("unknown image variant %r (expected one of %s)" % (variant, ", ".join(VARIANTS)))
    return "%s:%s-%s" % (repository or _repository(), tag or _default_tag(), lane_suffix(variant))


def image_present(reference: str) -> bool:
    """Whether *reference* exists in the local image store."""
    if docker_binary() is None:
        return False
    proc = _docker(["image", "inspect", reference], check=False)
    return proc.returncode == 0


def image_digest(reference: str) -> str:
    """Content digest of a local image (``sha256:...``), or ``""``."""
    proc = _docker(["image", "inspect", "--format", "{{.Id}}", reference], check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def present_variants(*, tag: Optional[str] = None) -> list[str]:
    """Variants that are already pulled, most capable first."""
    return [v for v in VARIANTS if image_present(image_reference(v, tag=tag))]


def pull(reference: str) -> str:
    """Pull *reference*; returns its digest once present."""
    _docker(["pull", reference], timeout=3600.0)
    digest = image_digest(reference)
    if not digest:
        raise ContainerError("pulled %s but it is still not in the local image store" % reference)
    return digest


def host_has_nvidia() -> bool:
    """Whether this host can pass an NVIDIA GPU into a container."""
    return shutil.which("nvidia-smi") is not None


def host_has_dri() -> bool:
    """Whether this host exposes DRM render nodes (AMD/Intel under Linux)."""
    if _is_windows():
        return False
    return Path("/dev/dri").is_dir()


# ---------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Capabilities:
    """What one image can actually do on *this* host, right now."""

    reference: str
    digest: str
    variant: str
    devices: tuple[dict, ...] = ()

    @property
    def software_only(self) -> bool:
        """True when every visible device is a CPU rasterizer."""
        if not self.devices:
            return True
        return all(_is_software_device(device) for device in self.devices)

    @property
    def gpu_devices(self) -> tuple[dict, ...]:
        return tuple(d for d in self.devices if not _is_software_device(d))

    def describe(self) -> str:
        if not self.devices:
            return "%s: no compute device visible" % self.reference
        parts = [
            "%s%s [%s]" % (d.get("name", "?"), " (software)" if _is_software_device(d) else "", d.get("backend", "?"))
            for d in self.devices
        ]
        return "%s: %s" % (self.reference, ", ".join(parts))

    def to_json(self) -> dict:
        return {
            "schema": _PROBE_SCHEMA,
            "reference": self.reference,
            "digest": self.digest,
            "variant": self.variant,
            "devices": list(self.devices),
        }

    @classmethod
    def from_json(cls, payload: Mapping) -> "Capabilities":
        return cls(
            reference=str(payload.get("reference", "")),
            digest=str(payload.get("digest", "")),
            variant=str(payload.get("variant", "")),
            devices=tuple(payload.get("devices") or ()),
        )


def _is_software_device(device: Mapping) -> bool:
    text = " ".join(str(device.get(k, "")) for k in ("name", "description")).lower()
    return any(marker in text for marker in ("llvmpipe", "lavapipe", "softpipe", "swiftshader", "software"))


def _cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "pyphoenix"
    return Path.home() / ".cache" / "pyphoenix"


def _probe_cache_path(digest: str) -> Path:
    return _cache_root() / "containers" / ("%s.json" % digest.replace("sha256:", ""))


def probe(reference: str, *, refresh: bool = False) -> Capabilities:
    """Enumerate the compute devices *reference* sees on this host.

    The image entrypoint is PHOENIX itself, so ``--list-devices json`` is the
    cheapest possible probe: it starts the binary, prints JSON and exits without
    compiling a kernel.  Results are cached per image digest.
    """
    digest = image_digest(reference)
    if not digest:
        raise ContainerError("%s is not available locally; pull it first" % reference)
    cache = _probe_cache_path(digest)
    if not refresh and cache.is_file():
        try:
            return Capabilities.from_json(json.loads(cache.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    variant = _variant_of(reference)
    proc = _docker(
        ["run", "--rm", *_gpu_flags(variant), reference, "--list-devices", "json"],
        timeout=180.0,
        check=False,
    )
    devices: tuple[dict, ...] = ()
    if proc.returncode == 0:
        try:
            payload = json.loads(proc.stdout or "[]")
            devices = tuple(dict(item) for item in payload if isinstance(item, dict))
        except ValueError:
            devices = ()
    caps = Capabilities(reference=reference, digest=digest, variant=variant, devices=devices)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(caps.to_json(), indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return caps


# ---------------------------------------------------------------------------
# Launch construction
# ---------------------------------------------------------------------------
def _gpu_flags(variant: str) -> list[str]:
    """Docker flags that expose this host's GPUs to *variant*."""
    flags: list[str] = []
    if variant == "cuda" and host_has_nvidia():
        flags += ["--gpus", "all", "-e", "NVIDIA_DRIVER_CAPABILITIES=all"]
    if variant == "vulkan" and host_has_dri():
        flags += ["--device", "/dev/dri"]
    return flags


def host_workspace(path: Optional[os.PathLike], cwd: Optional[os.PathLike]) -> Path:
    """The host directory that becomes the container workspace."""
    base = Path(cwd).expanduser().resolve() if cwd is not None else Path.cwd().resolve()
    if path is None:
        return base
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class Launch:
    """A fully prepared container invocation."""

    reference: str
    variant: str
    workspace: Path
    container_workspace: str
    command: tuple[str, ...]
    digest: str = ""

    def argv(self, args: Sequence[str]) -> list[str]:
        """Complete argv: ``docker run ... <image> <args>``."""
        return [*self.command, *args]


def _mount(source: Path, target: str) -> list[str]:
    return ["--mount", "type=bind,source=%s,target=%s" % (source, target)]


def run_command(
    reference: str,
    *,
    variant: str,
    workspace: Path,
    env: Optional[Mapping[str, str]] = None,
    jit_cache: bool = True,
) -> Launch:
    """Build the ``docker run`` command for one launch.

    The workspace is mounted read-write.  On POSIX hosts it keeps its absolute
    host path (so every argument works unchanged); on Windows it lands on
    :data:`WINDOWS_MOUNT` and the caller rewrites ``--path``.
    """
    container_workspace = WINDOWS_MOUNT if _is_windows() else str(workspace)
    command: list[str] = [
        _require_docker(),
        "run",
        "--rm",
        "--init",
        *_gpu_flags(variant),
        *_mount(workspace, container_workspace),
        "--workdir",
        container_workspace,
    ]

    if jit_cache:
        cache = _cache_root() / "jit" / variant
        try:
            cache.mkdir(parents=True, exist_ok=True)
            command += _mount(cache, CONTAINER_JIT_CACHE)
        except OSError:
            pass

    for key, value in sorted((env or {}).items()):
        if str(key).startswith("PHOENIX_"):
            command += ["-e", "%s=%s" % (key, value)]

    command.append(reference)
    return Launch(
        reference=reference,
        variant=variant,
        workspace=workspace,
        container_workspace=container_workspace,
        command=tuple(command),
        digest=image_digest(reference),
    )


def prepare_launch(
    *,
    backend: Optional[str] = None,
    image: Optional[str] = None,
    pull_if_missing: bool = False,
    tag: Optional[str] = None,
    workspace: Path,
    env: Optional[Mapping[str, str]] = None,
) -> Launch:
    """Resolve an image (optionally pulling it) and build its launch command.

    Resolution order:

    1. an explicit ``image`` (or ``$PHOENIX_IMAGE``), used verbatim,
    2. the locally present variant that matches *backend* (``cuda`` first, then
       ``vulkan``), 
    3. with ``pull_if_missing=True``: the variant *backend* asked for, else the
       slim ``vulkan`` image.
    """
    reference = image or os.environ.get(IMAGE_ENV)
    if reference:
        variant = _variant_of(reference)
        if not image_present(reference):
            if not pull_if_missing:
                raise ContainerError(
                    "%s is not available locally. Pull it with "
                    "pyphoenix images pull, or pass pull=True." % reference
                )
            pull(reference)
        return run_command(reference, variant=variant, workspace=workspace, env=env)

    wanted = [backend] if backend in VARIANTS else []
    candidates = wanted + [v for v in VARIANTS if v not in wanted]
    for variant in candidates:
        candidate = image_reference(variant, tag=tag)
        if image_present(candidate):
            return run_command(candidate, variant=variant, workspace=workspace, env=env)

    if not pull_if_missing:
        looked = ", ".join(image_reference(v, tag=tag) for v in candidates)
        raise ContainerError(
            "no PHOENIX container image found locally (looked for %s). "
            "Pull one with 'pyphoenix images pull', or pass pull=True." % looked
        )

    variant = backend if backend in VARIANTS else "vulkan"
    candidate = image_reference(variant, tag=tag)
    pull(candidate)
    return run_command(candidate, variant=variant, workspace=workspace, env=env)
