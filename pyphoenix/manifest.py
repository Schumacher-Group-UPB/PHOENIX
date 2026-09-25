"""Resumable workspace manifest.

A :class:`Workspace` keeps a ``manifest.json`` beside a run's output directory
recording every completed run keyed by a stable :func:`config_hash`. Sweeps and
``resume=True`` use it to skip work that has already been done; the file is
written atomically (tmp + rename) so a crash never leaves a half-written
manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from pyphoenix.config import RunConfig

__all__ = ["Workspace", "RunRecord", "config_hash"]

SCHEMA = 1
_MANIFEST_NAME = "manifest.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def config_hash(config, *, binary=None) -> str:
    """Stable sha256 of a config's argv, ignoring ``--path``/``--name``.

    The executable token (which varies per machine) and the volatile output
    location are stripped so the same physical run hashes identically across
    hosts.
    """
    cfg = config if isinstance(config, RunConfig) else RunConfig.from_dict(config)
    argv = cfg.to_argv(binary)
    if argv:
        argv = argv[1:]
    stripped: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--path", "--name"):
            i += 2
            continue
        stripped.append(argv[i])
        i += 1
    payload = json.dumps(stripped, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class RunRecord:
    """One manifest entry."""

    id: str
    config_hash: str
    config: dict = field(default_factory=dict)
    runstring: str = ""
    path: str = ""
    status: str = "running"
    returncode: int = 0
    started: str = ""
    finished: str = ""
    duration_s: float = 0.0
    system: str = ""
    precision: str = ""
    backend: str = ""
    device: Any = None
    tags: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "RunRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


class Workspace:
    """A run output directory with a resumable ``manifest.json``."""

    def __init__(self, path):
        self.path = os.path.abspath(str(path))
        self._manifest_path = os.path.join(self.path, _MANIFEST_NAME)
        self._data = self._load()

    # --- persistence ----------------------------------------------------

    def _load(self) -> dict:
        try:
            with open(self._manifest_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict) and isinstance(data.get("runs"), list):
                data.setdefault("schema", SCHEMA)
                return data
        except (OSError, ValueError):
            pass
        return {"schema": SCHEMA, "runs": []}

    def _write(self) -> None:
        os.makedirs(self.path, exist_ok=True)
        payload = json.dumps(self._data, indent=2, default=str)
        fd, tmp = _tmp_path(self._manifest_path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp, self._manifest_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # --- inspection -----------------------------------------------------

    @property
    def runs(self) -> list[RunRecord]:
        return [RunRecord.from_dict(d) for d in self._data.get("runs", [])]

    def completed(self) -> set[str]:
        """Hashes of every run recorded with status ``done``."""
        return {
            r["config_hash"]
            for r in self._data.get("runs", [])
            if r.get("status") == "done" and r.get("config_hash")
        }

    def find(self, config) -> Optional[RunRecord]:
        """The most recent record matching *config*'s hash, or ``None``."""
        target = config_hash(config)
        for record in reversed(self.runs):
            if record.config_hash == target:
                return record
        return None

    # --- mutation -------------------------------------------------------

    def record(self, result) -> RunRecord:
        """Append a :class:`RunRecord` derived from a finished run *result*."""
        cfg = getattr(result, "config", None)
        cfg_hash = config_hash(cfg) if cfg is not None else getattr(result, "config_hash", "")
        started = getattr(result, "started", None)
        finished = getattr(result, "finished", None)
        record = RunRecord(
            id=self._next_id(),
            config_hash=cfg_hash,
            config=cfg.to_dict() if isinstance(cfg, RunConfig) else {},
            runstring=getattr(result, "runstring", ""),
            path=getattr(result, "path", ""),
            status="done" if getattr(result, "returncode", 0) == 0 else "failed",
            returncode=getattr(result, "returncode", 0),
            started=started.isoformat() if hasattr(started, "isoformat") else str(started or ""),
            finished=finished.isoformat() if hasattr(finished, "isoformat") else str(finished or ""),
            duration_s=getattr(result, "duration", 0.0) or 0.0,
            system=str(getattr(result, "system", "") or ""),
            precision=str(getattr(result, "precision", "") or ""),
            backend=str(getattr(result, "backend", "") or ""),
            device=getattr(result, "device", None),
            tags=dict(getattr(result, "tags", {}) or {}),
        )
        self._data.setdefault("runs", []).append(record.to_dict())
        self._write()
        return record

    def reset(self) -> None:
        self._data = {"schema": SCHEMA, "runs": []}
        if os.path.exists(self._manifest_path):
            os.remove(self._manifest_path)

    def to_dataframe(self):
        """The runs as a ``pandas.DataFrame`` when pandas is available."""
        try:
            import pandas as pd
        except ImportError:  # pragma: no cover - pandas is a base dep
            return [r.to_dict() for r in self.runs]
        return pd.DataFrame([r.to_dict() for r in self.runs])

    def _next_id(self) -> str:
        highest = 0
        for record in self._data.get("runs", []):
            try:
                highest = max(highest, int(record.get("id", "0")))
            except (TypeError, ValueError):
                continue
        return "%04d" % (highest + 1)


def _tmp_path(target: str) -> tuple[int, str]:
    directory = os.path.dirname(os.path.abspath(target)) or "."
    import tempfile
    return tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=directory)
