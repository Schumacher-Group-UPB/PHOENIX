"""Find, inspect and load PHOENIX results that are already on disk.

Nothing in this module launches the solver, and nothing here defines a
configuration model: a run's configuration *is* its argument list.  PHOENIX
writes a ``manifest.json`` into every run directory (identity, outputs and a
canonical ``runstring``), and :func:`pyphoenix.run` / :func:`pyphoenix.run_batch`
additionally write a small ``pyphoenix.json`` sidecar with the argv as typed.
:func:`pyphoenix.results` reads those files, so a notebook that was restarted can
pick up its results without re-running anything::

    import pyphoenix as px

    runs = px.results("runs")
    runs.summary()
    psi = runs.get(["g_c", "1.0"]).latest().load("psi")

Collections (:class:`Results`) are immutable: filtering returns a new
``Results``, iterating yields :class:`Result` objects, and the loader methods
live on ``Result`` only.  A single run directory is also a collection of one.
"""

from __future__ import annotations

import json
import math
import operator
import os
import re
import textwrap
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

import numpy as np

from pyphoenix.io import MATRIX_SUFFIXES, load_analysis, load_matrix, load_table

__all__ = ["results", "Result", "Results", "is_complete", "MANIFEST_NAME", "SIDECAR_NAME"]

PathLike = Union[str, os.PathLike]

#: The per-run sidecar PHOENIX writes (identity + outputs + canonical runstring).
MANIFEST_NAME = "manifest.json"
#: The per-run sidecar pyphoenix writes (the argv as typed, binary, timing).
SIDECAR_NAME = "pyphoenix.json"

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

#: Argument keys that say where/how a run was written rather than what it is.
_NOISY_KEYS = {
    "--name",
    "--outputFileType",
    "--outputPath",
    "--path",
    "--workspace",
    "-headless",
}


# ---------------------------------------------------------------------------
# small parsing helpers
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _split_args(text: str) -> list[str]:
    """Split a runstring into argv tokens, honouring the solver's quoting.

    Double-quoted segments stay one token (an empty ``""`` token is kept) and
    inside them ``\\"`` / ``\\\\`` are unescaped, mirroring
    ``CLIO::tokenizeConfigLine`` / ``CLIO::quoteArg`` so a spec line written by
    pyphoenix reads back as the same argument list.

    Deliberately not :mod:`shlex`: outside quotes a backslash is literal, so a
    Windows path keeps all of its separators, and single quotes are accepted
    only as plain quoting characters (no backslash escaping inside them).
    """
    out: list[str] = []
    token: list[str] = []
    has = False
    quote: Optional[str] = None
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if quote is not None:
            if quote == '"' and char == "\\" and index + 1 < length:
                following = text[index + 1]
                if following in '"\\':
                    token.append(following)
                    index += 2
                    continue
            if char == quote:
                quote = None
            else:
                token.append(char)
        elif char in "\"'":
            quote = char
            has = True
        elif char.isspace():
            if has:
                out.append("".join(token))
                token = []
                has = False
        else:
            token.append(char)
            has = True
        index += 1
    if has:
        out.append("".join(token))
    return out


def _is_number(text: str) -> Optional[float]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _is_flag(token: str) -> bool:
    if not token.startswith("-") or token == "-":
        return False
    return _is_number(token) is None


def _args_groups(args: Sequence[str]) -> dict[str, list[list[str]]]:
    """Group an argv list into ``{key: [[values of each occurrence]]}``.

    Repeating a flag is legal on the PHOENIX command line: a scalar flag is
    last-wins, while a structured flag (``--envelope``, ``--output``, ...)
    usually appears once per channel.  Keeping the occurrences separate lets
    :func:`_effective_values` apply that rule without a schema.
    """
    groups: dict[str, list[list[str]]] = {}
    items = list(args)
    index = 0
    # Tolerate a leading executable token (the old workspace runstring format).
    if items and not _is_flag(items[0]) and index + 1 < len(items) and _is_flag(items[1]):
        index = 1

    def add(key: str, values: Iterable[str]) -> None:
        groups.setdefault(key, []).append(list(values))

    while index < len(items):
        token = items[index]
        if not _is_flag(token):
            index += 1
            continue
        if "=" in token:
            key, _, value = token.partition("=")
            add(key, [value])
            index += 1
            continue
        key = token
        index += 1
        values: list[str] = []
        while index < len(items) and not _is_flag(items[index]):
            values.append(items[index])
            index += 1
        if key.lstrip("-") == "system":
            if values:
                add(key, [values[0]])
                params = values[1:]
                for position in range(0, len(params) - 1, 2):
                    add(params[position], [params[position + 1]])
            else:
                add(key, [])
            continue
        add(key, values)
    return groups


def _effective_values(groups: Sequence[Sequence[str]]) -> list[str]:
    """Values a key takes on the command line.

    When every occurrence carries exactly one value the flag is a scalar and
    the last occurrence wins (the solver's own precedence).  A structured flag
    (several values per occurrence) keeps all values so a scan can match any of
    them.
    """
    if groups and all(len(group) == 1 for group in groups):
        return list(groups[-1])
    return [value for group in groups for value in group]


def _config_from_args(args: Sequence[str]) -> dict[str, list[str]]:
    """Group an argv list into ``{key: [raw values]}``.

    This is a *view of the command line*, not a configuration schema: flags keep
    their spelling, values keep their text, defaults are never invented.  Bare
    ``<name> <value>`` pairs after ``--system`` are system parameters and are
    grouped the same way.
    """
    return {
        key: _effective_values(groups)
        for key, groups in _args_groups(args).items()
    }


def _config_from_runstring(text: str, args: Sequence[str]) -> dict[str, list[str]]:
    """Effective configuration: *args* spelling first, then the canonical runstring.

    PHOENIX's ``toRunstring()`` expands what the solver actually resolved, so the
    canonical text carries values that were never typed (``--N``, ``--L``,
    ``--time``, ``--boundary``, the system defaults).  Merging it under the argv
    keeps the keys the user typed exactly as typed while adding the resolved
    configuration for everything else.  Merging never overwrites an argv key:
    the argv that was launched is the authority.
    """
    merged = _config_from_args(args)
    for key, values in _config_from_args(_split_args(text)).items():
        merged.setdefault(key, values)
    return merged


def _normalised(value) -> tuple:
    """Comparison key: numbers by value, everything else case-insensitively."""
    number = _is_number(str(value))
    if number is not None:
        return ("n", number)
    return ("s", str(value).casefold())


def _value_equal(actual, wanted) -> bool:
    if wanted is None:
        return actual is None
    left, right = _normalised(actual), _normalised(wanted)
    if left[0] == "n" and right[0] == "n":
        return math.isclose(left[1], right[1], rel_tol=1e-9, abs_tol=1e-12)
    return left == right


def _format_number(value: float) -> str:
    return ("%g" % value) if abs(value) < 1e6 else ("%.6g" % value)


def _boundary_axes(boundary) -> list[str]:
    """Boundary axis specs from whatever shape the manifest recorded.

    Three spellings exist in the wild: the legacy ``["periodic", "periodic"]``,
    a spec per axis such as ``["absorber 0.5", "zero"]``, and the same tokens
    fully split as ``["absorber", "0.5", "zero"]``.  No shape is privileged: a
    bare ``absorber`` followed by its coefficient is folded into one axis spec
    so all three normalise to the same list (``["absorber 0.5", "zero"]``).
    Unknown specs are passed through unchanged rather than guessed at.
    """
    if isinstance(boundary, str):
        entries = [boundary]
    elif isinstance(boundary, (list, tuple)):
        entries = [str(item) for item in boundary]
    else:
        return []
    axes: list[str] = []
    index = 0
    while index < len(entries):
        item = entries[index].strip()
        if item.lower() == "absorber" and index + 1 < len(entries):
            axes.append((item + " " + entries[index + 1].strip()).strip())
            index += 2
            continue
        if item:
            axes.append(item)
        index += 1
    return axes


def _clip(text: str, width: int = 34) -> str:
    text = str(text)
    return text if len(text) <= width else text[: width - 3] + "..."


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def _is_run_manifest(document: dict) -> bool:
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
    if not path.is_dir():
        return False
    if _is_run_manifest(_read_json(path / MANIFEST_NAME)):
        return True
    if (path / SIDECAR_NAME).is_file():
        return True
    return _has_outputs(path)


def _scan(root: Path, max_depth: Optional[int]) -> list[Path]:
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
            lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        position = 0
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            candidate = parent / ("%s_%03d" % (name, position))
            try:
                key = os.path.normcase(str(candidate.resolve()))
            except OSError:
                continue
            index.setdefault(key, _split_args(stripped))
            position += 1
    return index


def _normalise_pairs(query) -> list[tuple[str, object]]:
    if hasattr(query, "items"):
        return [(str(key), value) for key, value in query.items()]
    if isinstance(query, (str, bytes)):
        raise TypeError("a bare string is a name/regex query, not a config pair")
    items = list(query)
    if not items:
        return []
    if len(items) == 2 and not isinstance(items[0], (list, tuple, dict)):
        return [(str(items[0]), items[1])]
    pairs: list[tuple[str, object]] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise TypeError(
                "expected [key, value] or a list of [key, value] pairs, got %r" % (item,)
            )
        pairs.append((str(item[0]), item[1]))
    return pairs


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------


class Result:
    """One finished PHOENIX run directory."""

    def __init__(
        self,
        path: PathLike,
        *,
        args: Optional[Sequence[str]] = None,
        manifest: Optional[dict] = None,
        launch: Optional[dict] = None,
        batch: Optional[dict] = None,
    ):
        self.path = str(Path(path).expanduser().resolve())
        self.name = Path(path).name
        self.manifest = dict(manifest or {})
        self.launch = dict(launch or {})
        self.batch = dict(batch or {})
        self._args = [str(token) for token in (args or [])]
        self._config: Optional[dict[str, list[str]]] = None

    # -- identity --------------------------------------------------------

    @property
    def args(self) -> list[str]:
        """The argument list as typed/recorded (empty when unknown)."""
        return list(self._args)

    @property
    def config(self) -> dict[str, list[str]]:
        """The *effective* configuration as ``key -> raw values``.

        The argv as launched (:attr:`args`) is the base, so what you typed keeps
        its spelling and its text.  When PHOENIX's manifest carries a canonical
        ``runstring``, the values it resolved are merged in for keys the argv
        does not mention: the expanded system defaults, and the resolved
        ``N``/``L``/``tmax``/``boundary`` even when they were not typed.  An argv
        key is never overwritten by the runstring.

        There is still no schema: values stay text, a scalar flag keeps the
        last-wins rule, and a structured flag keeps all of its values.
        """
        if self._config is None:
            runstring = self.manifest.get("runstring")
            if isinstance(runstring, str) and runstring.strip():
                self._config = _config_from_runstring(runstring, self._args)
            else:
                self._config = _config_from_args(self._args)
        return self._config

    def _config_values(self, key: str) -> list[str]:
        wanted = str(key).lstrip("-")
        values: list[str] = []
        for name, items in self.config.items():
            if name.lstrip("-") == wanted:
                values.extend(items)
        return values

    @property
    def metadata(self) -> dict[str, list[str]]:
        """Scalar identity fields from the manifests, keyed like config entries."""
        out: dict[str, list[str]] = {}
        skip = {"args", "command", "binary", "cwd", "runstring", "spec", "schema",
                "phoenix_version", "pyphoenix_version", "path"}

        def add(key: str, value) -> None:
            if value is None or isinstance(value, (dict, list, tuple)) or key in skip:
                return
            out.setdefault(key, []).append(str(value))

        manifest = self.manifest
        system = manifest.get("system") or {}
        add("system", system.get("name") if isinstance(system, dict) else system)
        add("precision", manifest.get("precision"))
        add("backend", manifest.get("backend"))
        add("iterator", manifest.get("iterator"))
        rng = manifest.get("rng") or {}
        add("seed", rng.get("seed") if isinstance(rng, dict) else None)
        device = manifest.get("device") or {}
        add("device", device.get("index") if isinstance(device, dict) else None)
        add("created", manifest.get("created"))
        grid = manifest.get("grid") or {}
        for value in grid.get("N") or []:
            add("N", value)
        for value in grid.get("L") or []:
            add("L", value)
        for axis in _boundary_axes(grid.get("boundary")):
            add("boundary", axis)
        for key, value in self.batch.items():
            add(key, value)
        for key, value in self.launch.items():
            add(key, value)
        add("name", self.name)
        add("path", self.path)
        add("status", self.status)
        return out

    @property
    def system(self) -> Optional[str]:
        system = self.manifest.get("system") or {}
        if isinstance(system, dict) and system.get("name"):
            return str(system["name"])
        if self.batch.get("system"):
            return str(self.batch["system"])
        values = self._config_values("--system")
        return values[0] if values else None

    @property
    def precision(self) -> Optional[str]:
        value = self.manifest.get("precision") or self.batch.get("precision")
        return str(value) if value else None

    @property
    def backend(self) -> Optional[str]:
        value = self.manifest.get("backend") or self.batch.get("backend")
        return str(value) if value else None

    @property
    def device(self) -> Optional[int]:
        device = self.manifest.get("device") or {}
        if isinstance(device, dict) and device.get("index") is not None:
            return int(device["index"])
        if self.batch.get("device") is not None:
            return int(self.batch["device"])
        return None

    @property
    def seed(self) -> Optional[int]:
        rng = self.manifest.get("rng") or {}
        if isinstance(rng, dict) and rng.get("seed") is not None:
            return int(rng["seed"])
        return None

    @property
    def created(self) -> Optional[str]:
        """ISO-8601 UTC timestamp of the last manifest write (finish time)."""
        for source in (self.manifest.get("created"), self.batch.get("finished"),
                       self.launch.get("finished"), self.launch.get("started")):
            if source:
                return str(source)
        return None

    @property
    def duration(self) -> Optional[float]:
        for source in (self.batch.get("duration_s"), self.launch.get("duration_s")):
            if source is not None:
                try:
                    return float(source)
                except (TypeError, ValueError):
                    return None
        return None

    @property
    def status(self) -> str:
        """``complete``, ``incomplete``, ``failed`` or ``unknown``.

        A finished run refreshes ``manifest.json`` with the outputs it wrote; a
        run that died before that leaves an init-only manifest (or just the
        sidecar).  A nonzero accepted return code always means ``failed``.
        """
        error = self.launch.get("error")
        returncode = self.launch.get("returncode")
        batch_status = str(self.batch.get("status") or "")
        if error:
            return "failed"
        if returncode is not None and int(returncode) != 0:
            return "failed"
        if batch_status == "failed":
            return "failed"
        if is_complete(self.path):
            return "complete"
        if self.manifest:
            return "incomplete"
        return "unknown"

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def skipped(self) -> bool:
        """True when ``skip_existing`` reused this directory instead of running."""
        if self.launch.get("skipped"):
            return True
        return str(self.batch.get("status") or "") == "skipped"

    # -- matrices --------------------------------------------------------

    def _matrix_path(self, name: str) -> Path:
        base = Path(self.path)
        raw = Path(name)
        if raw.is_absolute():
            if raw.is_file():
                return raw
            raise FileNotFoundError("matrix file not found: %s" % raw)

        candidates: list[Path] = []
        if raw.suffix.lower() in MATRIX_SUFFIXES:
            if raw.name.lower() in _TABLES:
                raise FileNotFoundError(
                    "%r is a table, not a matrix; use load_table()" % raw.name
                )
            candidates.append(base / raw)
        else:
            candidates.extend(base / (str(name) + suffix) for suffix in MATRIX_SUFFIXES)
            candidates = [path for path in candidates if path.name.lower() not in _TABLES]

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        if any(char in str(name) for char in "*?[]"):
            matches = sorted(
                path
                for path in base.glob(str(name))
                if path.suffix.lower() in MATRIX_SUFFIXES and path.name.lower() not in _TABLES
            )
        else:
            # Accept a unique ``--name`` prefix (``job-0013_psi``), but never
            # silently pick a different child such as ``psi_fft``.
            matches = sorted(
                path
                for path in self.matrices()
                if path.stem == str(name) or path.stem.endswith("_" + str(name))
            )
        if len(matches) == 1:
            return matches[0]
        if not matches:
            available = ", ".join(path.name for path in self.matrices()) or "none"
            raise FileNotFoundError(
                "no matrix matching %r in %s (available: %s)" % (name, base, available)
            )
        raise FileNotFoundError(
            "matrix name %r is ambiguous in %s: %s"
            % (name, base, ", ".join(path.name for path in matches))
        )

    def load(self, name: str) -> np.ndarray:
        """Load a matrix by name (``"psi"``, ``"psi.npy"``, or a glob)."""
        return load_matrix(self._matrix_path(name))

    def load_all(self, pattern: str = "*") -> dict[str, np.ndarray]:
        """Load every top-level matrix matching *pattern* as ``{stem: array}``."""
        return {path.stem: load_matrix(path) for path in self.matrices(pattern)}

    def load_table(self, name: str = "scalar.txt") -> dict[str, np.ndarray]:
        """Load a whitespace/comma table such as ``scalar.txt``."""
        return load_table(Path(self.path) / name)

    def load_analysis(self, name: Optional[str] = None):
        """Load one tracker CSV, or all of them from ``analysis/``."""
        directory = Path(self.path) / "analysis"
        if name is None:
            return load_analysis(directory)
        target = Path(name)
        if not target.is_absolute():
            target = directory / target
        if target.suffix == "":
            target = target.with_suffix(".csv")
        return load_analysis(target)

    # -- discovery -------------------------------------------------------

    def matrices(self, pattern: str = "*") -> list[Path]:
        """Top-level matrix files, sorted by name."""
        base = Path(self.path)
        if not base.is_dir():
            return []
        return sorted(
            path
            for path in base.glob(pattern)
            if path.is_file()
            and path.suffix.lower() in MATRIX_SUFFIXES
            and path.name.lower() not in _TABLES
        )

    def _history_dirs(self) -> list[tuple[str, Path]]:
        """``(batch, directory)`` pairs that may hold history frames.

        The current layout is ``<run>/matrices/<batch>/``; a run written without
        a batch directory is reported as the batch ``"matrices"``.  Legacy
        ``<run>/timeoutput`` and ``<run>*timeoutput`` (the old ``--outputName``
        prefix form) are still read and reported under their directory name, so
        runs written before the move keep working.  The pairs are sorted by
        batch name.
        """
        base = Path(self.path)
        found: list[tuple[str, Path]] = []
        root = base / "matrices"
        if root.is_dir():
            try:
                children = sorted(
                    (child for child in root.iterdir() if child.is_dir()),
                    key=lambda path: path.name.casefold(),
                )
            except OSError:
                children = []
            for child in children:
                if child.name.startswith(".") or child.name in _PRUNE:
                    continue
                found.append((child.name, child))
            found.append(("matrices", root))
        legacy = {base / "timeoutput"}
        legacy.update(base.glob("*timeoutput"))
        for candidate in legacy:
            if candidate.is_dir():
                found.append((candidate.name, candidate))
        found.sort(key=lambda item: item[0].casefold())
        return found

    def history_batches(self) -> list[str]:
        """Batch names that hold history frames, in sorted order.

        A batch is one invocation's ``matrices/<batch>/`` directory; a legacy run
        reports its ``timeoutput`` directory name instead.  Pass one of these to
        ``history_files(..., batch=...)`` to read a single invocation.
        """
        return [
            batch
            for batch, directory in self._history_dirs()
            if _matrix_frame_files(directory)
        ]

    def history_files(
        self, name: Optional[str] = None, batch: Optional[str] = None
    ) -> list[Path]:
        """Matrix files written by ``--output matrices``, in time order.

        Frames live in ``<run>/matrices/<batch>/`` (or the legacy
        ``<run>/timeoutput/``): batches are read in sorted order and, within a
        batch, frames in time order.  Without *batch* every batch is included, so
        a single-batch run reads exactly as before.

        Pass *name* (e.g. ``"psi"`` or ``"psi_plus"``) when more than one matrix
        was selected for output; otherwise every history matrix is returned.
        :meth:`history_batches` lists the available batch names.
        """
        def frame_time(path: Path) -> Optional[float]:
            try:
                return float(path.stem.rsplit("_", 1)[-1])
            except ValueError:
                return None

        def matches(path: Path) -> bool:
            if not path.is_file() or path.suffix.lower() not in MATRIX_SUFFIXES:
                return False
            if name is None:
                return True
            return path.stem.rsplit("_", 1)[0] == name

        out: list[Path] = []
        for batch_name, directory in self._history_dirs():
            if batch is not None and batch_name != batch:
                continue
            out.extend(
                sorted(
                    (path for path in _matrix_frame_files(directory) if matches(path)),
                    key=lambda path: (
                        frame_time(path) if frame_time(path) is not None else float("inf")
                    ),
                )
            )
        return out

    def history(
        self, name: Optional[str] = None, batch: Optional[str] = None
    ) -> list[np.ndarray]:
        """History frames as arrays (time order), optionally for one matrix/batch."""
        return [load_matrix(path) for path in self.history_files(name, batch)]

    def history_times(
        self, name: Optional[str] = None, batch: Optional[str] = None
    ) -> list[Optional[float]]:
        """Frame times parsed from the history filenames."""
        times: list[Optional[float]] = []
        for path in self.history_files(name, batch):
            try:
                times.append(float(path.stem.rsplit("_", 1)[-1]))
            except ValueError:
                times.append(None)
        return times

    # -- reporting -------------------------------------------------------

    def _sort_key(self) -> tuple:
        try:
            mtime = Path(self.path).stat().st_mtime
        except OSError:
            mtime = 0.0
        return (self.created or "", mtime)

    def summary(self) -> None:
        """Print a readable block describing this run (no matrices are loaded)."""
        print("%s" % self.name)
        print("  path       %s" % self.path)
        if self.created:
            print("  created    %s" % self.created)
        print("  status     %s" % self.status)
        system = self.manifest.get("system") or {}
        if self.system:
            digest = system.get("hash") if isinstance(system, dict) else None
            print("  system     %s%s" % (self.system, ("  (hash %s)" % digest) if digest else ""))
        grid = self.manifest.get("grid") or {}
        if grid:
            size = grid.get("N") or []
            length = grid.get("L") or []
            boundary = _boundary_axes(grid.get("boundary"))
            line = "  grid       %s" % " x ".join(str(value) for value in size)
            if length:
                line += ", L = %s" % " x ".join(_format_number(float(value)) for value in length)
            if boundary:
                line += ", %s" % ", ".join(boundary)
            print(line)
        identity = []
        if self.precision:
            identity.append(self.precision)
        if self.backend:
            identity.append(self.backend)
        if self.device is not None:
            device = self.manifest.get("device") or {}
            name = device.get("name") if isinstance(device, dict) else None
            identity.append("device %s%s" % (self.device, (" (%s)" % name) if name else ""))
        if identity:
            print("  compute    %s" % "   ".join(identity))
        if self.manifest.get("iterator"):
            print("  iterator   %s" % self.manifest["iterator"])
        if self.seed is not None:
            print("  rng        %s seed %s" % ((self.manifest.get("rng") or {}).get("engine", "?"), self.seed))
        if self.duration is not None:
            print("  duration   %.2f s" % self.duration)

        matrices = self.matrices()
        if matrices:
            print("  matrices")
            width = max(len(path.stem) for path in matrices)
            for path in matrices:
                print("    %-*s  %s  %s" % (width, path.stem, _matrix_shape(path), _human_size(path)))

        analysis = Path(self.path) / "analysis"
        if analysis.is_dir():
            files = sorted(file.name for file in analysis.glob("*.csv"))
            if files:
                print("  analysis   %s" % ", ".join(files))

        history = self.history_files()
        if history:
            names = sorted({path.stem.rsplit("_", 1)[0] for path in history})
            batches = self.history_batches()
            print(
                "  history    %d frame(s) in %s: %s"
                % (len(history), ", ".join(batches), ", ".join(names))
            )

        if self.args:
            print("  args")
            for line in textwrap.wrap(" ".join(self.args), 96):
                print("    %s" % line)

    def __repr__(self) -> str:
        return "Result(name=%r, path=%r, status=%r)" % (self.name, self.path, self.status)


def _matrix_shape(path: Path) -> str:
    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            return "%s %s" % ("x".join(str(size) for size in array.shape), array.dtype)
        array = load_matrix(path)
        return "%s %s" % ("x".join(str(size) for size in array.shape), array.dtype)
    except Exception:
        return "unreadable"


def _human_size(path: Path) -> str:
    try:
        size = float(path.stat().st_size)
    except OSError:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return ("%d%s" % (int(size), unit)) if unit == "B" else ("%.1f%s" % (size, unit))
        size /= 1024.0
    return "?"


# ---------------------------------------------------------------------------
# a collection of runs
# ---------------------------------------------------------------------------


class Results:
    """An immutable collection of :class:`Result` objects found under one root."""

    def __init__(self, root: PathLike, items: Iterable[Result]):
        self.root = str(Path(root).expanduser().resolve())
        self._items = tuple(items)

    # -- container protocol ---------------------------------------------

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __iter__(self) -> Iterator[Result]:
        return iter(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Results(self.root, self._items[index])
        item = self._items[index]
        return item

    def __repr__(self) -> str:
        latest = self._items[-1].name if self._items else "-"
        return "Results(%d run(s) in %r, latest=%r)" % (len(self._items), self.root, latest)

    @property
    def runs(self) -> tuple:
        """The matching runs, in scan order."""
        return self._items

    # -- selection -------------------------------------------------------

    def _by_regex(self, pattern) -> "Results":
        matcher = re.compile(pattern) if isinstance(pattern, str) else pattern
        root = Path(self.root)
        selected = []
        for item in self._items:
            try:
                relative = Path(item.path).relative_to(root).as_posix()
            except ValueError:
                relative = item.path
            if matcher.search(item.name) or matcher.search(relative):
                selected.append(item)
        return Results(self.root, selected)

    def get(self, query=None, **pairs):
        """Select runs.

        An integer index returns one :class:`Result`; everything else returns a
        new :class:`Results`:

        * ``get()`` - everything
        * ``get(3)`` / ``get(-1)`` - one run by position
        * ``get(slice(10, 20))`` - a positional range
        * ``get("scan_0.*")`` / compiled regex - name (or path relative to the
          root) search
        * ``get(["g_c", "1.0"])`` - runs whose configuration has ``g_c = 1.0``
        * ``get([("g_c", "1.0"), ("--N", "256")])`` - all pairs must match
        * ``get(g_c=1.0, precision="fp32")`` - keyword sugar for the above
        * ``get(lambda run: run.complete)`` - predicate
        """
        if query is None:
            base = self
        elif isinstance(query, slice):
            return Results(self.root, self._items[query])
        elif not isinstance(query, bool) and hasattr(query, "__index__"):
            return self[operator.index(query)]
        elif callable(query) and not isinstance(query, (str, bytes)):
            base = Results(self.root, (item for item in self._items if query(item)))
        elif isinstance(query, (str, bytes)) or isinstance(query, re.Pattern):
            base = self._by_regex(query)
        else:
            wanted = _normalise_pairs(query)
            base = Results(
                self.root,
                (
                    item
                    for item in self._items
                    if all(_matches(item, key, value) for key, value in wanted)
                ),
            )

        if pairs:
            return Results(
                self.root,
                (
                    item
                    for item in base._items
                    if all(_matches(item, key, value) for key, value in pairs.items())
                ),
            )
        return base

    def latest(self) -> Result:
        """The most recently finished run (by manifest timestamp, then mtime)."""
        if not self._items:
            raise LookupError("no PHOENIX runs match in %s" % self.root)
        return max(self._items, key=lambda item: item._sort_key())

    def first(self) -> Result:
        if not self._items:
            raise LookupError("no PHOENIX runs match in %s" % self.root)
        return self._items[0]

    def one(self) -> Result:
        """The only run, raising when the selection is empty or ambiguous."""
        if not self._items:
            raise LookupError("no PHOENIX runs match in %s" % self.root)
        if len(self._items) > 1:
            names = ", ".join(item.name for item in self._items[:8])
            if len(self._items) > 8:
                names += ", ..."
            raise LookupError(
                "%d runs match in %s (%s); narrow the selection or use .latest()"
                % (len(self._items), self.root, names)
            )
        return self._items[0]

    def tail(self, count: int = 5) -> "Results":
        """The last *count* runs in scan order."""
        return Results(self.root, self._items[-count:] if count > 0 else ())

    def closest(self, **pairs) -> Result:
        """The run whose numeric configuration is nearest to *pairs*.

        Only numeric keys are accepted; use :meth:`get` for exact or textual
        matches.  The distance is the largest relative difference over the keys.
        """
        if not pairs:
            raise ValueError("closest() needs at least one key=value pair")
        targets: list[tuple[str, float]] = []
        for key, value in pairs.items():
            number = _is_number(str(value))
            if number is None:
                raise TypeError(
                    "closest() only accepts numeric values; use get() for %r" % (value,)
                )
            targets.append((key, number))

        scored: list[tuple[float, tuple, Result]] = []
        for item in self._items:
            distance = 0.0
            matched = True
            for key, target in targets:
                values = [
                    _is_number(value)
                    for value in (item._config_values(key)
                                  or item.metadata.get(key.lstrip("-"), []))
                ]
                values = [value for value in values if value is not None]
                if not values:
                    matched = False
                    break
                scale = max(abs(target), 1e-300)
                distance = max(distance, min(abs(value - target) / scale for value in values))
            if matched:
                scored.append((distance, item._sort_key(), item))
        if not scored:
            raise LookupError(
                "no run in %s has all of: %s"
                % (self.root, ", ".join(str(key) for key, _ in targets))
            )
        best_distance = min(entry[0] for entry in scored)
        nearest = [entry for entry in scored if entry[0] == best_distance]
        return max(nearest, key=lambda entry: entry[1])[2]

    # -- reporting -------------------------------------------------------

    def _column(self, item: Result, key: str) -> str:
        if key == "status":
            return item.status
        if key == "name":
            return item.name
        if key == "system":
            return item.system or "-"
        if key in ("N", "L", "grid"):
            grid = item.manifest.get("grid") or {}
            values = grid.get("N" if key in ("N", "grid") else "L") or []
            return "x".join(str(value) for value in values) or "-"
        if key == "precision":
            return item.precision or "-"
        if key == "backend":
            return item.backend or "-"
        if key == "seed":
            return str(item.seed) if item.seed is not None else "-"
        if key == "created":
            return (item.created or "-").replace("T", " ").replace("Z", "")
        if key == "duration":
            return ("%.1fs" % item.duration) if item.duration is not None else "-"
        values = item._config_values(key)
        if not values:
            values = item.metadata.get(str(key).lstrip("-"), [])
        if not values:
            return "-"
        rendered = []
        for value in values:
            number = _is_number(value)
            rendered.append(_format_number(number) if number is not None else value)
        return " ".join(rendered)

    def summary(self, columns: Optional[Sequence[str]] = None, max_rows: int = 40) -> list[dict]:
        """Print a table for the selection and return its rows.

        By default the table shows identity columns plus every argument key whose
        value differs between the matching runs, so a scan is readable at a
        glance.  Pass ``columns=[...]`` to choose the varying columns yourself
        (e.g. ``columns=["g_c", "--time"]``).
        """
        if not self._items:
            print("no PHOENIX runs found in %s" % self.root)
            return []

        identity = ["name", "status", "system", "N", "precision", "created", "duration"]
        if columns is None:
            noisy = {name.lstrip("-") for name in _NOISY_KEYS}
            varying: list[str] = []
            keys: list[str] = []
            for item in self._items:
                for key in item.config:
                    if key.lstrip("-") in noisy:
                        continue
                    if key not in keys:
                        keys.append(key)
            for key in keys:
                values = [item._config_values(key) for item in self._items]
                # A scan column must be a single scalar per run: repeated flags
                # (--envelope, --output, ...) make an unreadable table.
                if any(len(value) != 1 for value in values):
                    continue
                if len({tuple(value) for value in values}) > 1:
                    varying.append(key)
            varying.sort(key=lambda key: (key.startswith("-"), key.lstrip("-").casefold()))
            chosen = identity + varying[:6]
        else:
            chosen = list(columns)

        rows = []
        for position, item in enumerate(self._items):
            row = {"#": position, "path": item.path}
            for key in chosen:
                row[key] = _clip(self._column(item, key))
            rows.append(row)

        header = ["#"] + chosen
        widths = {key: len(key) for key in header}
        for position, row in enumerate(rows):
            widths["#"] = max(widths["#"], len(str(position)))
            for key in chosen:
                widths[key] = max(widths[key], len(str(row[key])))

        def line(values) -> str:
            return "  ".join(str(value).ljust(widths[key]) for key, value in zip(header, values))

        print("PHOENIX results: %d run(s) in %s" % (len(self._items), self.root))
        print(line(header))
        print("  ".join("-" * widths[key] for key in header))
        shown = rows if max_rows is None or len(rows) <= max_rows else rows[:max_rows]
        for position, row in enumerate(shown):
            print(line([position] + [row[key] for key in chosen]))
        if len(shown) < len(rows):
            print("... %d more run(s); use .tail() or narrow the selection" % (len(rows) - len(shown)))
        return rows

    def to_dicts(self) -> list[dict]:
        """Flat dictionaries (one per run) for tables, CSV or a DataFrame."""
        out = []
        for position, item in enumerate(self._items):
            out.append(
                {
                    "index": position,
                    "name": item.name,
                    "path": item.path,
                    "status": item.status,
                    "system": item.system,
                    "precision": item.precision,
                    "backend": item.backend,
                    "device": item.device,
                    "seed": item.seed,
                    "created": item.created,
                    "duration_s": item.duration,
                    "config": dict(item.config),
                }
            )
        return out

    def to_dataframe(self):
        """A ``pandas.DataFrame`` of the scalar columns (pandas not required)."""
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "to_dataframe() needs pandas; install it or use to_dicts()"
            ) from exc
        rows = [
            {
                "index": position,
                "name": item.name,
                "path": item.path,
                "status": item.status,
                "system": item.system,
                "precision": item.precision,
                "backend": item.backend,
                "device": item.device,
                "seed": item.seed,
                "created": item.created,
                "duration_s": item.duration,
            }
            for position, item in enumerate(self._items)
        ]
        return pd.DataFrame(rows)


def _matches(item: Result, key: str, wanted) -> bool:
    values = item._config_values(key)
    if not values:
        values = item.metadata.get(str(key).lstrip("-"), [])
    return any(_value_equal(value, wanted) for value in values)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def results(path: PathLike, *, max_depth: Optional[int] = None) -> Results:
    """Scan *path* for finished PHOENIX runs.

    The scan reads manifests and file names only; no matrix data is loaded.  A
    path may be a single run directory, a ``--runs`` batch root, or a tree that
    contains several of them::

        runs = px.results("runs")
        runs.summary()
        run = runs.get(["g_c", "1.0"]).latest()
        psi = run.load("psi")
    """
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError("no such path: %s" % root)
    found = _scan(root, max_depth)

    batch_cache: dict[Path, dict[str, dict]] = {}
    spec_cache: dict[Path, dict[str, list[str]]] = {}
    items: list[Result] = []
    for run_dir in found:
        manifest = _read_json(run_dir / MANIFEST_NAME)
        launch = _read_json(run_dir / SIDECAR_NAME)
        parent = run_dir.parent
        if parent not in batch_cache:
            batch_cache[parent] = _batch_entries(parent)
            spec_cache[parent] = _spec_lines(parent)
        key = os.path.normcase(str(run_dir.resolve()))
        batch = batch_cache[parent].get(key, {})
        args = launch.get("args")
        if not args:
            args = spec_cache[parent].get(key)
        if not args and manifest.get("runstring"):
            args = _split_args(str(manifest["runstring"]))
        if not args and batch.get("runstring"):
            args = _split_args(str(batch["runstring"]))
        items.append(
            Result(
                run_dir,
                args=args if isinstance(args, list) else None,
                manifest=manifest,
                launch=launch,
                batch=batch,
            )
        )
    return Results(root, items)
