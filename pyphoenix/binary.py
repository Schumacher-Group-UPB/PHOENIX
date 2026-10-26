"""Locate a PHOENIX executable.

The wrapper deliberately does not probe capabilities or parse ``--help``.  It
only answers one question: *which PHOENIX binary should I launch?*

Search order (first hit wins):

1. an explicit ``path=`` (a file, or a directory to search),
2. the current working directory and ``<cwd>/bin``,
3. the user-supplied ``directory`` and ``<directory>/bin``,
4. ``PHOENIX_PATH`` (a file or a directory).

Only the known executable stems are considered, so an unrelated ``PHOENIX_*``
test binary is never selected by accident.
"""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Iterable, Optional, Union

__all__ = ["PHOENIX_STEMS", "PHOENIX_PATH_ENV", "BinaryNotFoundError", "find_binary"]

PHOENIX_PATH_ENV = "PHOENIX_PATH"

#: Executable stems PHOENIX ships as, best first.  A development build is
#: ``PHOENIX`` / ``PHOENIX_GUI``; release bundles append their backend set.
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


class BinaryNotFoundError(RuntimeError):
    """Raised when no PHOENIX executable can be found."""


def _is_windows() -> bool:
    return platform.system() == "Windows"


def _names_for(stem: str) -> tuple[str, ...]:
    if _is_windows():
        return (stem + ".exe", stem + ".EXE", stem)
    return (stem,)


def _candidates_in(root: Path) -> list[Path]:
    """Known executables directly in *root* and in *root*/bin, best first."""
    found: list[tuple[int, Path]] = []
    for rank, stem in enumerate(PHOENIX_STEMS):
        for base in (root, root / "bin"):
            for name in _names_for(stem):
                candidate = base / name
                if candidate.is_file():
                    found.append((rank, candidate))
    found.sort(key=lambda item: item[0])
    return [path for _, path in found]


def _search_roots(cwd: Path, directory: Optional[Union[str, os.PathLike]]) -> Iterable[Path]:
    seen: set[str] = set()
    roots = [cwd]
    if directory is not None:
        roots.append(Path(directory).expanduser())
    env = os.environ.get(PHOENIX_PATH_ENV)
    if env:
        roots.append(Path(env).expanduser())
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        yield resolved


def find_binary(
    directory: Optional[Union[str, os.PathLike]] = None,
    path: Optional[Union[str, os.PathLike]] = None,
) -> str:
    """Return the path of a PHOENIX executable.

    Parameters
    ----------
    directory:
        Extra directory to search after the current working directory.  The
        ``PHOENIX_PATH`` environment variable is used as a final fallback.
    path:
        Explicit executable or directory.  An explicit executable wins over
        every search rule.

    Raises
    ------
    BinaryNotFoundError
        If no candidate exists.
    """
    if path is not None:
        explicit = Path(path).expanduser()
        if explicit.is_dir():
            directory = explicit
        elif explicit.is_file():
            return str(explicit.resolve())
        else:
            raise BinaryNotFoundError("PHOENIX binary not found: %s" % explicit)

    cwd = Path.cwd()
    searched: list[str] = []
    for root in _search_roots(cwd, directory):
        searched.append(str(root))
        candidates = _candidates_in(root)
        if candidates:
            return str(candidates[0].resolve())

    raise BinaryNotFoundError(
        "No PHOENIX executable found. Searched: %s. Pass directory=... or set %s."
        % (", ".join(searched), PHOENIX_PATH_ENV)
    )
