"""Argument-list preparation and path resolution for PHOENIX launches.

Everything here works on the plain argv list; nothing launches a process.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Union

PathLike = Union[str, os.PathLike]

_PATH_FLAGS = ("--path", "--workspace", "--outputPath")
_FORMAT_FLAGS = ("--outputFileType", "--of")
#: Bare switches that turn the window off. A GUI launch drops all of them.
_RENDER_OFF_FLAGS = ("-headless", "-norender", "-nosfml")
_DATA_DIR = "data"


def _as_args(args: Sequence[object]) -> list[str]:
    """*args* as a list of strings; a bare string is rejected with :class:`TypeError`."""
    if isinstance(args, str):
        raise TypeError("run() expects a list of arguments, not a single string")
    return [str(value) for value in args]


def _strip_flag(args: list[str], flags: Sequence[str]) -> list[str]:
    """Remove every ``flag value`` pair and ``flag=value`` token for the given *flags*."""
    out: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token in flags:
            index += 2
            continue
        if any(token.startswith(flag + "=") for flag in flags):
            index += 1
            continue
        out.append(token)
        index += 1
    return out


def _strip_bare_flags(args: list[str], flags: Sequence[str]) -> list[str]:
    """Remove exact bare switches without consuming a following value."""
    return [token for token in args if token not in flags]


def _prepare_args(args: Sequence[object], path: Optional[PathLike], *, gui: bool = False) -> list[str]:
    """The argv pyphoenix actually launches (and records).

    Headless is the wrapper's default: ``-headless`` is appended when the
    caller did not already pass it, so a printed runstring behaves like the
    notebook run. ``gui=True`` is the explicit opt-out: every render-disabling
    switch is removed and ``-start`` begins the run instead of opening the
    Setup workspace.
    """
    prepared = _strip_flag(_as_args(args), _FORMAT_FLAGS)
    if gui:
        prepared = _strip_bare_flags(prepared, _RENDER_OFF_FLAGS)
        if "-start" not in prepared:
            prepared.append("-start")
    elif "-headless" not in prepared:
        prepared.append("-headless")
    if path is not None:
        prepared = _strip_flag(prepared, _PATH_FLAGS)
        prepared.extend(["--path", os.fspath(path)])
    prepared.extend(["--process", "output", "type", "npy"])
    return prepared


def _absolute(path: PathLike, cwd: Optional[PathLike]) -> str:
    """*path* as an absolute string, resolved against *cwd* (default: the current directory)."""
    target = Path(path).expanduser()
    if target.is_absolute():
        return str(target)
    base = Path(cwd).expanduser() if cwd is not None else Path.cwd()
    return str((base / target).resolve())


def _path_from_args(args: Sequence[str], cwd: Optional[PathLike]) -> str:
    """Output directory a run with *args* writes to: its path flag, else ``<cwd>/data``."""
    for index, token in enumerate(args):
        if token in _PATH_FLAGS and index + 1 < len(args):
            return _absolute(args[index + 1], cwd)
    return _absolute(_DATA_DIR, cwd)


def _requested_backend(args: Sequence[str]) -> Optional[str]:
    """Value of ``--backend`` in *args*, if the caller passed one."""
    for index, token in enumerate(args):
        if token == "--backend" and index + 1 < len(args):
            return str(args[index + 1])
        if token.startswith("--backend="):
            return token.split("=", 1)[1]
    return None
