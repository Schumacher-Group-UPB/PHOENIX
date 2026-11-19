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

The module is the public face of three files: directory discovery is in
:mod:`pyphoenix._scan`, the spec-line and argv helpers in :mod:`pyphoenix._spec`,
and the :class:`Result` class in :mod:`pyphoenix._result`.
"""

from __future__ import annotations

import math
import operator
import os
import re
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

from pyphoenix._scan import _batch_entries, _read_json, _scan, _spec_lines, is_complete  # noqa: F401
from pyphoenix._spec import (
    MANIFEST_NAME,
    SIDECAR_NAME,
    is_number,
    split_args,
)
from pyphoenix._result import Result, _format_number

__all__ = ["results", "Result", "Results", "is_complete", "MANIFEST_NAME", "SIDECAR_NAME"]

PathLike = Union[str, os.PathLike]

#: Argument keys that say where/how a run was written rather than what it is.
_NOISY_KEYS = {
    "--name",
    "--outputFileType",
    "--outputPath",
    "--path",
    "--workspace",
    "-headless",
}


def _normalised(value) -> tuple:
    """Comparison key: numbers by value, everything else case-insensitively."""
    number = is_number(str(value))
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


def _clip(text: str, width: int = 34) -> str:
    text = str(text)
    return text if len(text) <= width else text[: width - 3] + "..."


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
            number = is_number(str(value))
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
                    is_number(value)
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
            number = is_number(value)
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
            args = split_args(str(manifest["runstring"]))
        if not args and batch.get("runstring"):
            args = split_args(str(batch["runstring"]))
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
