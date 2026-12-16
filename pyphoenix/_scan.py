"""Find PHOENIX run directories on disk and read their sidecar files.

Pure directory discovery: which folders look like a run, whether a run
finished, and the batch index / spec files that sit next to a batch's run
directories.  Nothing here builds a :class:`pyphoenix._result.Result`.

This module is private; :func:`is_complete` is re-exported by
:mod:`pyphoenix.results`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Union

from pyphoenix._spec import MANIFEST_NAME, SIDECAR_NAME, runstring_lines, split_args
from pyphoenix.io import MATRIX_SUFFIXES

PathLike = Union[str, os.PathLike]

#: Directories that never hold a run, pruned from every scan.  History/interval
#: matrices live in ``matrices/<batch>/``; ``timeoutput`` is the legacy spelling
#: of the same thing.
_PRUNE = {
    ".git",
    ".ipynb_checkpoints",
    "__pycache__",
    "analysis",
    "matrices",
    "node_modules",
    "snapshots",
    "timeoutput",
}

#: Plain tables PHOENIX writes next to the matrices; never treated as matrices.
_TABLES = {"scalar.txt", "times.txt"}



def _read_json(path: Path) -> dict:
    """Parse *path* as a JSON object; ``{}`` when it is missing, unreadable or not an object."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}



def _is_run_manifest(document: dict) -> bool:
    """True when *document* is a single run's ``manifest.json`` (not a batch index)."""
    if not document or "runs" in document:
        return False
    return any(key in document for key in ("grid", "system", "outputs", "phoenix_version"))


def _has_outputs(path: Path) -> bool:
    """Evidence that a directory holds a (finished) run: times.txt + data.

    ``scalar.txt`` alone is not enough: a hand-written table can sit in any
    folder.  PHOENIX's solver always writes ``times.txt`` when a run finishes and
    a ``scalar.txt`` or at least one matrix next to it.
    """
    if not (path / "times.txt").is_file():
        return False
    if (path / "scalar.txt").is_file():
        return True
    try:
        return any(
            entry.is_file() and entry.suffix.lower() in MATRIX_SUFFIXES
            for entry in path.iterdir()
        )
    except OSError:
        return False


def _matrix_frame_files(directory: Path) -> list[Path]:
    """Matrix files sitting directly in a history directory (not recursive)."""
    try:
        return [
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in MATRIX_SUFFIXES
            and path.name.lower() not in _TABLES
        ]
    except OSError:
        return []


def is_complete(path: PathLike) -> bool:
    """True when *path* holds a run whose outputs were written successfully."""
    target = Path(path)
    manifest = _read_json(target / MANIFEST_NAME)
    if _is_run_manifest(manifest):
        outputs = manifest.get("outputs") or {}
        return bool(outputs.get("matrices")) or _has_outputs(target)
    return _has_outputs(target)


def _is_run_dir(path: Path) -> bool:
    """True when *path* is a run directory: a run manifest, a pyphoenix sidecar or finished outputs."""
    if not path.is_dir():
        return False
    if _is_run_manifest(_read_json(path / MANIFEST_NAME)):
        return True
    if (path / SIDECAR_NAME).is_file():
        return True
    return _has_outputs(path)


def _scan(root: Path, max_depth: Optional[int]) -> list[Path]:
    """Run directories under *root* (or *root* itself), sorted case-insensitively.

    Descent stops at a run directory, at ``max_depth`` levels below *root*
    when given, and at hidden or :data:`_PRUNE` directories.  Raises
    :class:`FileNotFoundError` when *root* is neither a run nor a directory.
    """
    if _is_run_dir(root):
        return [root]
    if not root.is_dir():
        raise FileNotFoundError("no such directory: %s" % root)

    base_depth = len(root.parts)
    found: list[Path] = []
    for dirpath, dirnames, _filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.parts) - base_depth
        if max_depth is not None and depth >= max_depth:
            dirnames[:] = []
        if current != root and _is_run_dir(current):
            found.append(current)
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            name for name in dirnames if name not in _PRUNE and not name.startswith(".")
        )
    found.sort(key=lambda item: item.as_posix().casefold())
    return found


def _batch_entries(parent: Path) -> dict[str, dict]:
    """PHOENIX batch index (``<name>.manifest.json``) keyed by resolved path."""
    index: dict[str, dict] = {}
    for file in sorted(parent.glob("*.manifest.json")):
        document = _read_json(file)
        name = str(document.get("name") or file.name[: -len(".manifest.json")])
        entries = document.get("runs")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw = entry.get("path")
            candidates = []
            if raw:
                candidate = Path(str(raw))
                candidates.append(candidate if candidate.is_absolute() else parent / candidate)
            if entry.get("id") is not None:
                candidates.append(parent / ("%s_%s" % (name, entry["id"])))
            for candidate in candidates:
                try:
                    key = os.path.normcase(str(candidate.resolve()))
                except OSError:
                    continue
                index.setdefault(key, entry)
    return index


def _spec_lines(parent: Path) -> dict[str, list[str]]:
    """pyphoenix batch spec (``<name>.spec.txt``) keyed by resolved run path."""
    index: dict[str, list[str]] = {}
    for file in sorted(parent.glob("*.spec.txt")):
        name = file.name[: -len(".spec.txt")]
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for position, line in enumerate(runstring_lines(text)):
            candidate = parent / ("%s_%03d" % (name, position))
            try:
                key = os.path.normcase(str(candidate.resolve()))
            except OSError:
                continue
            index.setdefault(key, split_args(line))
    return index

