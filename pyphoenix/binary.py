"""Locate a PHOENIX executable and discover its runtime capabilities.

PHOENIX ships as **one** executable: precision, compute backend, GUI and
device are all runtime choices. This module finds a usable build (a dev
``bin/PHOENIX`` or an extracted release bundle that carries its own ``slangc``)
and parses its ``--help``/startup output into a :class:`Capabilities` record so
the rest of the package can validate configs without launching a simulation.

The old public API returned ``None`` from discovery; this one raises
:class:`BinaryNotFoundError` so callers can react instead of silently running a
bogus argv.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "BinaryNotFoundError",
    "BinaryInfo",
    "Capabilities",
    "PHOENIX_STEMS",
    "find_binary",
    "capabilities",
]

# Executable stems PHOENIX can ship as. A development build is `PHOENIX` /
# `PHOENIX_GUI`; a release bundle appends the compiled-in backend set, e.g.
# `PHOENIX_GUI_cuda_vulkan` (see .github/workflows/release-*.yml). Ordered by
# preference: a plain headless build first, backend-suffixed release bundles
# after it.
PHOENIX_STEMS: tuple[str, ...] = (
    "PHOENIX",
    "PHOENIX_GUI",
    "PHOENIX_cuda",
    "PHOENIX_vulkan",
    "PHOENIX_cuda_vulkan",
    "PHOENIX_GUI_cuda",
    "PHOENIX_GUI_vulkan",
    "PHOENIX_GUI_cuda_vulkan",
)

_KNOWN_BACKENDS = ("cuda", "vulkan")
_KNOWN_PRECISIONS = ("fp16", "fp32", "fp64")
_KNOWN_RNG = ("philox", "curand")
_DEFAULT_SYSTEMS = ("gpscalar", "gptetm", "nlse2d")


class BinaryNotFoundError(RuntimeError):
    """Raised when no usable PHOENIX executable can be located."""


@dataclass(frozen=True)
class Capabilities:
    """Runtime capabilities advertised by a PHOENIX binary."""

    backends: tuple[str, ...] = _KNOWN_BACKENDS
    precisions: tuple[str, ...] = _KNOWN_PRECISIONS
    systems: tuple[str, ...] = _DEFAULT_SYSTEMS
    rng_engines: tuple[str, ...] = _KNOWN_RNG
    supports_project_none: bool = False
    supports_list_devices: bool = False
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "backends": list(self.backends),
            "precisions": list(self.precisions),
            "systems": list(self.systems),
            "rng_engines": list(self.rng_engines),
            "supports_project_none": self.supports_project_none,
            "supports_list_devices": self.supports_list_devices,
        }

    def __bool__(self) -> bool:  # truthiness mirrors "was parsed from real output"
        return bool(self.raw)


@dataclass
class BinaryInfo:
    """A located executable plus its (lazily resolved) capabilities."""

    path: str
    slangc: Optional[str] = None
    stems: tuple[str, ...] = PHOENIX_STEMS
    _caps: Optional[Capabilities] = field(default=None, repr=False, compare=False)

    def capabilities(self) -> Capabilities:
        if self._caps is None:
            self._caps = _parse_capabilities(_help_text(self.path), self.path)
        return self._caps

    def __fspath__(self) -> str:
        return self.path

    @property
    def directory(self) -> str:
        return os.path.dirname(os.path.abspath(self.path))


# --- discovery helpers ------------------------------------------------------


def _matches_stem(path: str) -> bool:
    name = os.path.basename(path)
    if platform.system() == "Windows" and name.lower().endswith(".exe"):
        name = name[:-4]
    return name in PHOENIX_STEMS


def _stem_rank(path: str) -> int:
    name = os.path.basename(path)
    if platform.system() == "Windows" and name.lower().endswith(".exe"):
        name = name[:-4]
    try:
        return PHOENIX_STEMS.index(name)
    except ValueError:
        return len(PHOENIX_STEMS)


def _runs(exe: str) -> bool:
    try:
        proc = subprocess.run(
            [exe, "--help"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _slangc_beside(exe: str) -> Optional[str]:
    top = os.path.dirname(exe)
    for name in ("slangc.exe", "slangc"):
        for base in (top, os.path.join(top, "bin")):
            candidate = os.path.join(base, name)
            if os.path.isfile(candidate):
                return candidate
    return None


def _slangc_from_env_or_path() -> Optional[str]:
    env = os.environ.get("PHOENIX_SLANGC")
    if env and os.path.isfile(env):
        return env
    return shutil.which("slangc") or shutil.which("slangc.exe")


def find_binary(
    hint_path: Optional[str] = None,
    explicit: Optional[str] = None,
    env: str = "PHOENIX_PATH",
) -> BinaryInfo:
    """Locate a usable PHOENIX executable.

    Resolution order: *explicit* path, *hint_path* directory tree, the
    environment variable *env* (a directory), then the repository default
    ``../..``. Candidates that ship their own ``slangc`` beside them are
    preferred, because PHOENIX JIT-compiles its kernels at runtime and cannot
    run without Slang. There is no download fallback.

    Raises:
        BinaryNotFoundError: if no candidate responds to ``--help``.
    """
    candidates: list[str] = []
    if explicit is not None:
        exe = os.path.abspath(explicit)
        if os.path.isfile(exe):
            candidates.append(exe)
        else:
            raise BinaryNotFoundError("Explicit PHOENIX binary not found: " + exe)
    else:
        if hint_path is None:
            if env and os.environ.get(env):
                hint_path = os.environ[env]
            else:
                hint_path = os.path.abspath("../..")
        root = os.path.abspath(hint_path)
        for path in glob.glob(os.path.join(root, "**", "PHOENIX*"), recursive=True):
            if os.path.isfile(path) and _matches_stem(path):
                candidates.append(os.path.abspath(path))

    seen: set[str] = set()
    ordered: list[str] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)

    runnable: list[tuple[str, Optional[str]]] = []
    for candidate in ordered:
        if _runs(candidate):
            runnable.append((candidate, _slangc_beside(candidate)))

    if not runnable:
        raise BinaryNotFoundError(
            "No working PHOENIX binary found. Point pyphoenix at a build or an "
            "extracted release bundle (the executable plus its Slang compiler): "
            "pass binary=<path>, hint_path=<dir>, or set PHOENIX_PATH."
        )

    # Prefer a bundle that carries its own slangc, then the canonical stems.
    runnable.sort(key=lambda entry: (0 if entry[1] else 1, _stem_rank(entry[0])))
    path, bundled_slangc = runnable[0]
    return BinaryInfo(
        path=path,
        slangc=bundled_slangc or _slangc_from_env_or_path(),
    )


# --- capabilities -----------------------------------------------------------

_CAP_CACHE: dict[str, Capabilities] = {}


def _help_text(exe: str) -> str:
    """Run ``exe --help`` and return merged stdout+stderr (best effort)."""
    try:
        proc = subprocess.run(
            [exe, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        return proc.stdout.decode("utf-8", "replace")
    except Exception:
        return ""


def _project_block_has_none(text: str) -> bool:
    """True when the ``--project`` help block documents a bare ``none`` verb."""
    idx = text.find("--project")
    if idx < 0:
        return False
    block = text[idx : idx + 2000]
    if re.search(r"--project\s+none\b", block):
        return True
    return re.search(r"(?m)^\s*\|?\s*none\b", block) is not None


def _parse_capabilities(text: str, path: str = "") -> Capabilities:
    """Parse a binary's help/startup text into a :class:`Capabilities`."""
    low = text.lower()

    backends: list[str] = []
    m = re.search(r"compiled into this binary:\s*([^\n]*)", text, re.I)
    if m:
        for token in re.split(r"[,\s]+", m.group(1)):
            token = token.strip().lower().strip(".")
            if token in _KNOWN_BACKENDS and token not in backends:
                backends.append(token)
    if not backends:
        backends = [b for b in _KNOWN_BACKENDS if re.search(r"\b%s\b" % b, low)]

    precisions = [p for p in _KNOWN_PRECISIONS if re.search(r"\b%s\b" % p, low)]
    if not precisions:
        precisions = list(_KNOWN_PRECISIONS)

    rng_engines = [e for e in _KNOWN_RNG if re.search(r"\b%s\b" % e, low)]
    if not rng_engines:
        rng_engines = ["philox"]

    systems: list[str] = []
    for match in re.finditer(r"system:\s*([A-Za-z_][\w.-]*)", text, re.I):
        name = match.group(1)
        if name.lower() not in ("the", "definition", "parameters") and name not in systems:
            systems.append(name)
    if not systems:
        systems = list(_DEFAULT_SYSTEMS)

    return Capabilities(
        backends=tuple(backends),
        precisions=tuple(precisions),
        systems=tuple(systems),
        rng_engines=tuple(rng_engines),
        supports_project_none=_project_block_has_none(text),
        supports_list_devices="--list-devices" in low,
        raw=text,
    )


def capabilities(binary: Union[None, str, BinaryInfo] = None) -> Capabilities:
    """Capabilities of *binary* (or of the discovered default), cached per path."""
    if binary is None:
        binary = find_binary()
    if isinstance(binary, str):
        info = BinaryInfo(path=os.path.abspath(binary))
    else:
        info = binary
    key = os.path.abspath(info.path)
    cached = _CAP_CACHE.get(key)
    if cached is None:
        cached = info.capabilities()
        _CAP_CACHE[key] = cached
    return cached


def _clear_cache() -> None:
    """Test hook: drop the per-path capabilities cache."""
    _CAP_CACHE.clear()
