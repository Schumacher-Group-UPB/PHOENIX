"""The ``pyphoenix.json`` launch sidecar written next to each run's outputs.

The sidecar records the argv as typed, the binary and the timing so that
:func:`pyphoenix.results` can find and describe a run after a restart.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional, Sequence, Union

from pyphoenix._spec import SIDECAR_NAME
from pyphoenix._version import __version__

PathLike = Union[str, os.PathLike]


def _now_iso() -> str:
    """The current UTC time as an ISO-8601 string."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_sidecar(directory: PathLike, payload: dict) -> None:
    """Write ``<directory>/pyphoenix.json``; never fail a launch over it."""
    target = Path(directory) / SIDECAR_NAME
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        pass


def _sidecar(
    args: Sequence[str],
    command: Sequence[str],
    binary: str,
    cwd: Optional[PathLike],
    path: str,
) -> dict:
    """The initial sidecar document for one launch (``schema`` 1, ``started`` now)."""
    return {
        "schema": 1,
        "pyphoenix_version": __version__,
        "args": list(args),
        "command": list(command),
        "binary": binary,
        "cwd": str(cwd) if cwd is not None else None,
        "path": path,
        "started": _now_iso(),
    }


def _stamp(started: float) -> dict:
    """Completion fields (``finished`` timestamp, ``duration_s``) for a sidecar."""
    return {"finished": _now_iso(), "duration_s": round(time.monotonic() - started, 3)}
