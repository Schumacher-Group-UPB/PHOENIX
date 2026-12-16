"""One finished PHOENIX run directory: :class:`Result`.

A :class:`Result` merges the run's ``manifest.json``, the ``pyphoenix.json``
launch sidecar and the argument list into a read-only view of the run, and
loads its matrices, tables and analysis files on demand.  Collections of runs
live in :mod:`pyphoenix.results`; discovery lives in :mod:`pyphoenix._scan`.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from pyphoenix._scan import _PRUNE, _TABLES, _matrix_frame_files, is_complete
from pyphoenix._spec import config_from_args, config_from_runstring
from pyphoenix.io import MATRIX_SUFFIXES, load_analysis, load_matrix, load_table

PathLike = Union[str, os.PathLike]


def _format_number(value: float) -> str:
    """Render *value* compactly (``%g``, six significant digits from 1e6 up)."""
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
                self._config = config_from_runstring(runstring, self._args)
            else:
                self._config = config_from_args(self._args)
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
        """Matrix files written by ``--process output matrices``, in time order.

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
