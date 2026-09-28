"""Parameter sweeps and parallel execution (milestone M3).

This module turns a base :class:`~pyphoenix.config.RunConfig` plus a grid of
parameter values into a set of independent PHOENIX runs, then executes them as
**separate processes** (decision D-PY-4): one process per run, pinned to a
device, sharing a JIT disk cache, resumable through the workspace manifest and
collected into a :class:`SweepResult`.

The public surface is :func:`parameter_sweep` (cartesian/grouped product over
dotted parameter paths) and :func:`run_many` (an explicit list of configs);
both return a :class:`Sweep`. ``Sweep.run()`` executes the jobs and returns a
:class:`SweepResult`. For notebook ergonomics, ``parameter_sweep`` and
``run_many`` run immediately unless ``dry_run=True`` and the returned
:class:`Sweep` proxies the result's collections.

Windows-first: the worker is a top-level, picklable function and the pool is a
``spawn`` :class:`concurrent.futures.ProcessPoolExecutor`. A script (or a
notebook cell calling ``Sweep.run()``) must therefore guard its entry point
with ``if __name__ == "__main__":``.

Usage
-----

.. code-block:: python

    # sweep.py  — run it as a script (see the __main__ guard below).
    import pyphoenix as px

    def main():
        base = px.RunConfig(
            system="gpscalar",
            params={"gamma_c": 0.15, "R": 0.01},
            N=[256, 256], L=[40, 40], tmax=200,
            envelope=[["initial_state", 0.1, "add", "width", 4.5, 4.5,
                       "type", "gauss+noDivide"]],
        )
        result = px.parameter_sweep(
            base,
            {"system.gamma_c": [0.10, 0.15, 0.20]},
            workspace="sweep_out",
            devices=[0],            # one job per device; default = discovered
            workers=3,              # default = min(jobs, cpu_count)
            binary=r"C:\\path\\to\\PHOENIX.exe",
        )
        print(result.summary())
        print(result.to_dataframe())
        ens = result.ensemble(name="psi")   # M2 aggregation

    if __name__ == "__main__":          # required on Windows (spawn)
        main()

In a Jupyter notebook the cell itself is ``__main__``; put the sweep in a
``main()`` and call it from the guarded cell, or set the notebook to import a
sweep script instead.

Scheduling notes
----------------
* **Devices**: each job gets ``--gpu <index>`` and a matching
  ``CUDA_VISIBLE_DEVICES``. ``max_parallel_per_device`` defaults to 1; asking
  for more (single-GPU time-slicing) warns loudly. Multi-GPU scheduling is
  correct but was only exercised on fictitious devices in CI — the owner's
  hardware has a single GPU.
* **JIT cache**: by default all workers share ``<workspace>/.jitcache``
  (``PHOENIX_CACHE_DIR``) so the first worker compiles and the rest hit the
  disk cache. ``shared_jit_cache=False`` uses the binary's own default cache.
* **Output**: ``lean_output=True`` writes only the requested matrices plus
  ``scalar``; the auto ``.phoenix`` archive each headless run writes is removed
  after a successful job until ``--project none`` lands (M6.3). Set
  ``cleanup_project=False`` to keep it.
* **Resume**: ``resume=True`` skips any job whose ``config_hash`` is already in
  the workspace manifest (``<workspace>/manifest.json``). Re-running a sweep
  into the same workspace is therefore cheap.
* **Threads**: each worker's ``--threads`` defaults to
  ``cpu_count // workers`` so a wide pool does not oversubscribe the CPU.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from pyphoenix.config import RunConfig, _normalize_envelope_slot
from pyphoenix.manifest import Workspace, config_hash

__all__ = [
    "Job",
    "Sweep",
    "SweepResult",
    "RunResultSummary",
    "parameter_sweep",
    "run_many",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _eval_value(value):
    """Evaluate a 0-argument callable once; pass anything else through."""
    return value() if callable(value) else value


def _as_sequence(value) -> list:
    """Normalise a grid value into a list of alternatives."""
    value = _eval_value(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    try:  # numpy arrays without a hard import at module scope
        import numpy as np
        if isinstance(value, np.ndarray):
            return list(value)
    except Exception:  # pragma: no cover - numpy is a base dependency
        pass
    return [value]


_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(text, maxlen: int = 48) -> str:
    text = _SLUG_RE.sub("-", str(text)).strip("-")
    return text[:maxlen] or "v"


def _coord_name(path: str) -> str:
    """A valid xarray/pandas identifier for a dotted grid key."""
    return str(path).replace(".", "__")


def _system_name(cfg: RunConfig) -> Optional[str]:
    value = cfg._system_raw if cfg._system_raw is not None else cfg.system
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else None
    return None if value is None else str(value)


# ---------------------------------------------------------------------------
# grid expansion and dotted-path setters
# ---------------------------------------------------------------------------

def _expand_grid(grid: Mapping[str, Any], group: bool = False) -> list[tuple[str, list]]:
    """Expand a grid mapping into ordered ``[(path, values), ...]`` axes."""
    axes: list[tuple[str, list]] = []
    for key, value in grid.items():
        values = _as_sequence(value)
        if not values:
            raise ValueError("empty value list for sweep key %r" % key)
        axes.append((str(key), values))
    if group:
        lengths = {len(values) for _, values in axes}
        if len(lengths) > 1:
            raise ValueError(
                "group=True requires every axis to have the same length "
                "(got lengths %s)" % sorted(lengths))
    return axes


def _iter_combinations(axes: Sequence[tuple[str, list]], group: bool = False):
    """Yield one ``{path: value}`` assignment dict per grid point."""
    if not axes:
        yield {}
        return
    if group:
        for i in range(len(axes[0][1])):
            yield {path: values[i] for path, values in axes}
    else:
        import itertools
        paths = [path for path, _ in axes]
        for combo in itertools.product(*(values for _, values in axes)):
            yield dict(zip(paths, combo))


def _set_nested(node: dict, parts: Sequence[str], value) -> None:
    cursor = node
    for part in parts[:-1]:
        nxt = cursor.setdefault(part, {})
        if not isinstance(nxt, dict):
            raise ValueError("cannot set %r: %r is not a mapping" % (".".join(parts), part))
        cursor = nxt
    cursor[parts[-1]] = value


def _set_config_path(cfg: RunConfig, path: str, value) -> None:
    """Set a (possibly nested) ``RunConfig`` field, keeping ``_raw`` in sync.

    ``_raw`` is keyed by the *CLI spelling* (``init`` -> ``initRandom``), so a
    typed field name is translated through ``_CLI_KEY`` before it is written;
    otherwise ``to_argv`` would emit both ``--init`` (from raw) and
    ``--initRandom`` (from the typed loop).
    """
    from pyphoenix.config import _CLI_KEY
    parts = path.split(".")
    raw = cfg._raw
    cli_key = _CLI_KEY.get(parts[0], parts[0])
    raw_key = None
    if raw is not None:
        if cli_key != parts[0]:
            raw.pop(parts[0], None)
            raw_key = cli_key
        elif parts[0] in raw:
            raw_key = parts[0]
        elif cli_key in raw:
            raw_key = cli_key

    known = hasattr(cfg, parts[0]) or raw_key is not None
    if not known:
        raise ValueError("unknown RunConfig field %r in sweep path %r" % (parts[0], path))

    if len(parts) == 1:
        if raw is not None:
            raw[raw_key or cli_key] = value
        if hasattr(cfg, parts[0]):
            setattr(cfg, parts[0], value)
        return

    if raw is not None and raw_key is not None:
        node = raw[raw_key]
        if node is None:
            node = {}
            raw[raw_key] = node
        if not isinstance(node, dict):
            raise ValueError("cannot set %r: %r is not a mapping" % (path, raw_key))
        _set_nested(node, parts[1:], value)

    if hasattr(cfg, parts[0]):
        node = getattr(cfg, parts[0])
        if node is None:
            node = {}
            setattr(cfg, parts[0], node)
        if not isinstance(node, dict):
            raise ValueError("cannot set %r: %r is not a mapping" % (path, parts[0]))
        _set_nested(node, parts[1:], value)


def _set_system_param(cfg: RunConfig, name: str, value) -> None:
    """Set an inline ``--system`` parameter on a list- or name-form config."""
    raw = cfg._system_raw if cfg._system_raw is not None else cfg.system
    if isinstance(raw, (list, tuple)):
        items = list(raw)
        for i in range(1, len(items) - 1):
            if str(items[i]) == str(name):
                items[i + 1] = value
                break
        else:
            items += [str(name), value]
        cfg._system_raw = items
        cfg.system = items
        return
    params = dict(cfg.params or {})
    params[str(name)] = value
    cfg.params = params


def _envelope_blocks(cfg: RunConfig) -> list[list]:
    value = cfg._envelope_raw if cfg._envelope_raw is not None else cfg.envelope
    if value is None:
        return []
    blocks = value
    if blocks and not isinstance(blocks[0], (list, tuple)):
        blocks = [blocks]
    return [list(block) for block in blocks]


def _set_envelope_blocks(cfg: RunConfig, blocks: list[list]) -> None:
    cfg.envelope = blocks
    cfg._envelope_raw = blocks


def _set_envelope_slot(cfg: RunConfig, slot: str, value) -> None:
    """Replace one envelope slot's block, or its amplitude if seed is scalar."""
    import numbers
    slot = _normalize_envelope_slot(slot)
    value = _eval_value(value)
    blocks = _envelope_blocks(cfg)
    index = None
    for i, block in enumerate(blocks):
        if block and _normalize_envelope_slot(block[0]) == slot:
            index = i
            break

    if isinstance(value, Mapping):
        raise ValueError("envelope sweep value for %r must be a scalar or a block" % slot)
    if isinstance(value, (list, tuple)):
        block = list(value)
        if block:
            block[0] = slot
        if index is None:
            blocks.append(block)
        else:
            blocks[index] = block
    elif isinstance(value, numbers.Number) or isinstance(value, bool):
        if index is None:
            raise ValueError(
                "cannot set amplitude of envelope slot %r: no base block declared" % slot)
        block = list(blocks[index])
        if len(block) < 2:
            raise ValueError("envelope block %r has no amplitude position" % slot)
        block[1] = value
        blocks[index] = block
    else:
        raise TypeError("unsupported envelope sweep value %r" % (value,))
    _set_envelope_blocks(cfg, blocks)


def _apply_assignment(cfg: RunConfig, path: str, value) -> None:
    """Apply one dotted-path assignment to a (private) config copy."""
    value = _eval_value(value)
    if isinstance(value, Mapping):
        for key, sub in value.items():
            child = "%s.%s" % (path, key) if path else str(key)
            _apply_assignment(cfg, child, sub)
        return
    if path in ("path", "workspace", "name"):
        raise ValueError(
            "sweep path %r is reserved: every job gets its own output location "
            "and name automatically" % path)
    if path == "system":
        raise ValueError("a system sweep needs a dotted parameter name, e.g. 'system.gamma_c'")
    if path.startswith("system."):
        _set_system_param(cfg, path[len("system."):], value)
        return
    if path == "envelope":
        raise ValueError("an envelope sweep needs a dotted slot name, e.g. 'envelope.pump'")
    if path.startswith("envelope."):
        _set_envelope_slot(cfg, path[len("envelope."):], value)
        return
    _set_config_path(cfg, path, value)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

@dataclass
class Job:
    """One fully-resolved sweep point (config + output location + device)."""

    id: str
    index: int
    name: str
    path: str
    config: RunConfig
    config_hash: str
    assignments: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    device: Optional[int] = None
    system: Optional[str] = None
    precision: Optional[str] = None
    backend: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "index": self.index,
            "name": self.name,
            "path": self.path,
            "config_hash": self.config_hash,
            "assignments": dict(self.assignments),
            "tags": dict(self.tags),
            "device": self.device,
            "system": self.system,
            "precision": self.precision,
            "backend": self.backend,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "Job(%s, name=%r, device=%s)" % (self.id, self.name, self.device)


def _job_name(user_name: Optional[str], assignments: Mapping[str, Any], job_id: str) -> str:
    if assignments:
        parts = []
        for key, value in assignments.items():
            if isinstance(value, Mapping):
                rendered = "_".join("%s-%s" % (k, _slug(v, 16)) for k, v in value.items())
            else:
                rendered = _slug(value, 24)
            parts.append("%s=%s" % (_slug(key, 24), rendered))
        prefix = "-".join(parts)
    else:
        prefix = user_name or "job"
    if user_name:
        prefix = user_name
    return ("%s-%s" % (prefix, job_id))[:120]


def _build_jobs(pairs: Sequence[tuple[RunConfig, dict]], *, workspace, name=None,
                tags=None, lean_output=True, lean_keys=("psi",),
                cleanup_project=True, per_job_tags=None) -> list[Job]:
    """Turn ``(base_config, assignments)`` pairs into concrete :class:`Job`s."""
    root = os.path.abspath(str(workspace))
    jobs: list[Job] = []
    for index, (base_cfg, assignments) in enumerate(pairs):
        job_id = "%04d" % (index + 1)
        cfg = copy.deepcopy(base_cfg)

        job_path = os.path.join(root, job_id)
        # `to_argv` treats an existing raw `path`/`workspace`/`name` key as
        # "already emitted" and then skips the runtime section, so drop them
        # before installing the per-job location.
        if cfg._raw is not None:
            for stale in ("path", "workspace", "name"):
                cfg._raw.pop(stale, None)
        cfg.workspace = job_path
        cfg.headless = True
        job_name = _job_name(name, assignments, job_id)
        cfg.name = job_name

        if lean_output:
            existing = cfg.output
            keys = list(lean_keys)
            if isinstance(existing, Mapping) and existing.get("keys"):
                keys = list(existing["keys"])
            # `not initial` suppresses the startup dump so a scan writes only the
            # requested final matrices + scalar (D-PY-10).
            _set_config_path(cfg, "output", {"keys": keys + ["scalar", "not", "initial"], "history": None, "gui": None})

        for path, value in assignments.items():
            _apply_assignment(cfg, path, value)

        job_tags = dict(tags or {})
        if per_job_tags is not None:
            job_tags.update(per_job_tags[index])
        for key, value in assignments.items():
            job_tags[key] = value

        jobs.append(Job(
            id=job_id,
            index=index,
            name=job_name,
            path=job_path,
            config=cfg,
            config_hash=config_hash(cfg),
            assignments=dict(assignments),
            tags=job_tags,
            system=_system_name(cfg),
            precision=cfg.precision,
            backend=cfg.backend,
        ))
    return jobs


# ---------------------------------------------------------------------------
# worker (top-level => spawn-safe)
# ---------------------------------------------------------------------------

def _write_log(path: str, result) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", errors="replace") as handle:
            handle.write(result.stdout or "")
            if result.stderr:
                handle.write("\n--- stderr ---\n")
                handle.write(result.stderr)
    except OSError:
        pass


def _run_job(payload: dict) -> dict:
    """Execute one job in its own process and return a primitive summary.

    Top-level and picklable so a ``spawn`` :class:`ProcessPoolExecutor` can use
    it on Windows. All output is captured to ``<job path>/phoenix.log``; nothing
    is piped back to the parent except the summary fields.
    """
    from pyphoenix.config import RunConfig
    from pyphoenix.runner import Simulation

    job_id = payload["id"]
    path = payload["path"]
    os.makedirs(path, exist_ok=True)
    log_path = os.path.join(path, "phoenix.log")
    # Copy: an inline (single-worker) run would otherwise let
    # `Simulation._build_config` mutate the parent's job config in place and
    # change its manifest hash.
    cfg = copy.deepcopy(RunConfig.from_dict(payload["config"]))
    cfg.workspace = path
    if payload.get("slangc"):
        os.environ["PHOENIX_SLANGC"] = payload["slangc"]

    physical = payload.get("device")
    # Pin the process to one physical device: ``CUDA_VISIBLE_DEVICES`` selects
    # it and the in-process ``--gpu`` ordinal is therefore 0.
    local_device = 0 if physical is not None else None
    cfg.device = local_device
    retries = int(payload.get("retries", 0) or 0)
    attempts = 0
    result = None
    error = ""
    while attempts <= retries:
        attempts += 1
        try:
            sim = Simulation(
                system=payload.get("system") or "gpscalar",
                precision=payload.get("precision") or "fp32",
                backend=payload.get("backend"),
                device=local_device,
                visible_devices=physical,
                workspace=path,
                binary=payload.get("binary"),
                jit_cache=payload.get("jit_cache"),
                cli=payload.get("cli", "off"),
                threads=payload.get("threads"),
                headless=True,
            )
            result = sim.run(cfg, check=payload.get("check", True), doprint=False,
                             tags=payload.get("tags"), record=False)
        except Exception as exc:  # noqa: BLE001 - report any launch failure as data
            error = "%s: %s" % (type(exc).__name__, exc)
            result = None
        if result is not None and result.ok:
            break

    if result is None:
        _write_log_marker(log_path, error)
        return {
            "id": job_id,
            "status": "failed",
            "returncode": -1,
            "duration_s": 0.0,
            "started": "",
            "finished": "",
            "log": log_path,
            "attempts": attempts,
            "runstring": "",
            "system": payload.get("system") or "",
            "precision": payload.get("precision") or "",
            "backend": payload.get("backend") or "",
            "device": physical,
            "error": error,
        }

    _write_log(log_path, result)
    if payload.get("cleanup_project", True) and cfg.project in (None, False):
        try:
            project = os.path.join(path, "%s.phoenix" % (cfg.name or "phoenix"))
            if os.path.isfile(project):
                os.remove(project)
        except OSError:
            pass

    return {
        "id": job_id,
        "status": "done" if result.ok else "failed",
        "returncode": result.returncode,
        "duration_s": result.duration,
        "started": result.started.isoformat() if result.started else "",
        "finished": result.finished.isoformat() if result.finished else "",
        "log": log_path,
        "attempts": attempts,
        "runstring": result.runstring,
        "system": result.system,
        "precision": result.precision,
        "backend": result.backend,
        "device": physical,
        "error": "",
    }


def _write_log_marker(path: str, text: str) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", errors="replace") as handle:
            handle.write(text + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# result summary
# ---------------------------------------------------------------------------

@dataclass
class RunResultSummary:
    """A lightweight :class:`~pyphoenix.runner.RunResult` stand-in.

    Carries everything the manifest, the tables and
    :class:`~pyphoenix.analysis.Ensemble` need without returning stdout/stderr
    across process boundaries.
    """

    id: str
    index: int
    name: str
    path: str
    config_hash: str
    status: str = "done"
    returncode: int = 0
    duration_s: float = 0.0
    device: Any = None
    tags: dict = field(default_factory=dict)
    assignments: dict = field(default_factory=dict)
    config: Any = None
    runstring: str = ""
    started: Any = ""
    finished: Any = ""
    log: str = ""
    attempts: int = 1
    system: str = ""
    precision: str = ""
    backend: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "done"

    @property
    def duration(self) -> float:
        """Alias used by :meth:`Workspace.record`."""
        return self.duration_s

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "index": self.index,
            "name": self.name,
            "path": self.path,
            "config_hash": self.config_hash,
            "status": self.status,
            "returncode": self.returncode,
            "duration_s": self.duration_s,
            "device": self.device,
            "tags": dict(self.tags),
            "assignments": dict(self.assignments),
            "runstring": self.runstring,
            "started": str(self.started),
            "finished": str(self.finished),
            "log": self.log,
            "attempts": self.attempts,
            "system": self.system,
            "precision": self.precision,
            "backend": self.backend,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RunResultSummary":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    # --- reading --------------------------------------------------------

    def load(self, query=None, exact: bool = False):
        from pyphoenix import results as _results
        return _results.load(self.path, query=query, exact=exact)

    def field(self, name: str, exact: bool = False):
        from pyphoenix.analysis.field import Field
        return Field.from_run(self, name, exact=exact)

    @property
    def analysis(self):
        """The ``analysis/`` CSV view (``cut``/``point``/``stats``/``read``)."""
        from pyphoenix.runner import _AnalysisView
        return _AnalysisView(self.path)

    def raise_for_status(self) -> None:
        if self.ok:
            return
        raise RuntimeError("sweep job %s failed (rc=%s): %s"
                           % (self.id, self.returncode, self.error or self.log))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "RunResultSummary(%s, status=%s, device=%s)" % (self.id, self.status, self.device)


# ---------------------------------------------------------------------------
# result collection
# ---------------------------------------------------------------------------

class SweepResult:
    """The collected outcome of a completed :class:`Sweep`."""

    def __init__(self, runs: Sequence[RunResultSummary], *, workspace: str,
                 grid_axes: Optional[dict] = None, cancelled: bool = False,
                 started: Any = None, finished: Any = None, meta: Optional[dict] = None):
        self.runs: list[RunResultSummary] = sorted(runs, key=lambda r: r.id)
        self.workspace = workspace
        self.grid_axes = grid_axes or {}
        self.cancelled = cancelled
        self.started = started
        self.finished = finished
        self.meta = dict(meta or {})

    # --- selection ------------------------------------------------------

    @property
    def ok(self) -> list[RunResultSummary]:
        return [r for r in self.runs if r.status == "done"]

    @property
    def failed(self) -> list[RunResultSummary]:
        return [r for r in self.runs if r.status == "failed"]

    @property
    def failures(self) -> list[RunResultSummary]:
        """Alias for :attr:`failed` (matches the plan's wording)."""
        return self.failed

    @property
    def cancelled_jobs(self) -> list[RunResultSummary]:
        return [r for r in self.runs if r.status == "cancelled"]

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self):
        return iter(self.runs)

    def __getitem__(self, item):
        if isinstance(item, int):
            return self.runs[item]
        for run in self.runs:
            if run.id == item or run.name == item:
                return run
        raise KeyError(item)

    def summary(self) -> str:
        return "%d run(s): %d ok, %d failed" % (
            len(self.runs), len(self.ok), len(self.failed))

    # --- tabular --------------------------------------------------------

    def to_dataframe(self):
        """One row per job (pandas when available, else a list of dicts)."""
        rows = []
        for run in self.runs:
            row = run.to_dict()
            row.pop("tags", None)
            for key, value in run.assignments.items():
                row[_coord_name(key)] = value
            rows.append(row)
        try:
            import pandas as pd
            return pd.DataFrame(rows)
        except ImportError:  # pragma: no cover - pandas is a base dependency
            return rows

    @property
    def tags_frame(self):
        """Job metadata plus the swept coordinates, as a DataFrame."""
        rows = []
        for run in self.runs:
            row = {"id": run.id, "status": run.status, "config_hash": run.config_hash}
            row.update(run.tags)
            for key, value in run.assignments.items():
                row[_coord_name(key)] = value
            rows.append(row)
        try:
            import pandas as pd
            return pd.DataFrame(rows)
        except ImportError:  # pragma: no cover
            return rows

    # --- coordinate-aware dataset --------------------------------------

    @property
    def ds(self):
        """An :class:`xarray.Dataset` with one ``job`` dim and swept coords.

        Swept parameters become coordinates (dotted keys are flattened to
        ``a__b``); per-job metadata (path/hash/status/duration) become variables.
        Raises ``ImportError`` when xarray is not installed.
        """
        import xarray as xr
        import numpy as np
        jobs = [r.id for r in self.runs]
        data_vars = {
            "path": ("job", [r.path for r in self.runs]),
            "config_hash": ("job", [r.config_hash for r in self.runs]),
            "status": ("job", [r.status for r in self.runs]),
            "returncode": ("job", np.asarray([r.returncode for r in self.runs])),
            "duration_s": ("job", np.asarray([r.duration_s for r in self.runs])),
        }
        coords = {"job": jobs}
        for key in self.grid_axes:
            name = _coord_name(key)
            coords[name] = ("job", [_grid_value(r, key) for r in self.runs])
        ds = xr.Dataset(data_vars, coords=coords,
                        attrs={"workspace": self.workspace})
        ds.attrs["grid_keys"] = json.dumps(list(self.grid_axes.keys()))
        return ds

    # --- analysis -------------------------------------------------------

    def ensemble(self, name: str = "psi", component: Optional[str] = None,
                 exact: bool = False):
        """Aggregate the successful runs into a M2 :class:`Ensemble`."""
        from pyphoenix.analysis.ensemble import Ensemble
        runs = list(self.ok)
        if not runs:
            raise ValueError("no successful runs to build an ensemble from")
        ens = Ensemble(runs, names=[name])
        ens.grid = dict(self.grid_axes)
        try:
            ens.tags = [dict(run.tags) for run in runs]
        except Exception:  # pragma: no cover - defensive
            pass
        return ens

    def load(self, run, query=None, exact: bool = False):
        """Load a result file from one job (by id/name/index)."""
        return self[run].load(query=query, exact=exact)

    def scalar(self):
        """Stack every run's ``scalar``/``times`` series over a ``job`` dim."""
        import numpy as np
        frames = []
        for run in self.ok:
            for filename in ("scalar.txt", "times.txt"):
                candidate = os.path.join(run.path, filename)
                if os.path.isfile(candidate):
                    from pyphoenix.io import read_table
                    frames.append((run.id, read_table(candidate)))
                    break
        if not frames:
            return {}
        columns: dict[str, np.ndarray] = {}
        common = set(frames[0][1])
        for _job_id, table in frames[1:]:
            common &= set(table)
        length = min(len(table[col]) for _job_id, table in frames for col in common) if common else 0
        for col in sorted(common):
            columns[col] = np.stack([table[col][:length] for _job_id, table in frames])
        try:
            import xarray as xr
            # `index` is the row coordinate, not a data variable.
            data_vars = {k: (("job", "index"), v) for k, v in columns.items()
                         if k != "index"}
            return xr.Dataset(data_vars,
                              coords={"job": [job_id for job_id, _ in frames],
                                      "index": np.arange(length)})
        except ImportError:
            return columns

    def retry_failed(self, **kwargs) -> "SweepResult":
        """Re-run only the failed jobs (same ids/paths), returning a new result."""
        failed_ids = {r.id for r in self.failed}
        if not failed_ids:
            return self
        sweep = self._sweep
        if sweep is None:
            raise RuntimeError("this SweepResult has no source Sweep to retry")
        retry = Sweep([j for j in sweep.jobs if j.id in failed_ids], workspace=self.workspace,
                      grid_axes=self.grid_axes, resume=False, **sweep.execution_options())
        retry.run(**kwargs)
        return retry.result

    # --- persistence ----------------------------------------------------

    def save(self, path: str) -> str:
        """Write the run table + coordinates (JSON, plus netCDF when possible)."""
        path = str(path)
        if not path.endswith(".json"):
            base = path
            path = path + ".json"
        else:
            base = path[:-5]
        payload = {
            "schema": 1,
            "workspace": self.workspace,
            "grid_axes": {k: _jsonable(v) for k, v in self.grid_axes.items()},
            "cancelled": self.cancelled,
            "started": str(self.started or ""),
            "finished": str(self.finished or ""),
            "runs": [r.to_dict() for r in self.runs],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        try:
            self.ds.to_netcdf(base + ".nc")
        except Exception:
            pass
        return path

    @classmethod
    def open(cls, path: str) -> "SweepResult":
        """Reload a result written by :meth:`save` (JSON sidecar)."""
        path = str(path)
        if path.endswith(".nc"):
            path = path[:-3] + ".json"
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        runs = [RunResultSummary.from_dict(d) for d in payload.get("runs", [])]
        return cls(runs, workspace=payload.get("workspace", ""),
                   grid_axes=payload.get("grid_axes", {}),
                   cancelled=payload.get("cancelled", False),
                   started=payload.get("started"), finished=payload.get("finished"))

    # Backwards-compatible alias for callers that expect a ``load`` classmethod.
    load_json = open

    # source sweep (attached by :meth:`Sweep.run`)
    _sweep = None


def _grid_value(run: RunResultSummary, key: str):
    value = run.assignments.get(key)
    if isinstance(value, Mapping):
        return json.dumps(_jsonable(value), sort_keys=True)
    return value


def _jsonable(value):
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except Exception:  # pragma: no cover
        pass
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------

class Sweep:
    """A set of planned runs plus the scheduling policy used to execute them."""

    def __init__(self, jobs: Sequence[Job], *, workspace: str,
                 grid_axes: Optional[dict] = None, name: Optional[str] = None,
                 devices: Optional[Sequence[int]] = None, workers: Optional[int] = None,
                 max_parallel_per_device: int = 1,
                 backend: Optional[str] = None, precision: Optional[str] = None,
                 shared_jit_cache: bool = True, jit_cache: Optional[str] = None,
                 resume: bool = False, retries: int = 0,
                 max_failures: Optional[int] = None, progress: bool = True,
                 tags: Optional[dict] = None, threads_per_run: Optional[int] = None,
                 binary: Any = None, cli: str = "off", raise_on_error: bool = False,
                 check: bool = True, cleanup_project: bool = True):
        self.jobs = list(jobs)
        self.workspace = os.path.abspath(str(workspace))
        self.grid_axes = dict(grid_axes or {})
        self.name = name
        self.devices = list(devices) if devices is not None else None
        self.workers = workers
        self.max_parallel_per_device = max(1, int(max_parallel_per_device))
        self.backend = backend
        self.precision = precision
        self.shared_jit_cache = shared_jit_cache
        self.jit_cache = jit_cache
        self.resume = resume
        self.retries = int(retries or 0)
        self.max_failures = max_failures
        self.progress = progress
        self.tags = dict(tags or {})
        self.threads_per_run = threads_per_run
        self.binary = binary
        self.cli = cli
        self.raise_on_error = raise_on_error
        self.check = check
        self.cleanup_project = cleanup_project
        self.result: Optional[SweepResult] = None
        self._resolved_devices: Optional[list] = None
        self._devices_assigned = False
        self._threads_for_run: Optional[int] = None

    # --- introspection --------------------------------------------------

    def __len__(self) -> int:
        return len(self.jobs)

    def __iter__(self):
        return iter(self.jobs)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "Sweep(%d jobs, workspace=%r)" % (len(self.jobs), self.workspace)

    def preview(self):
        """Print a table of the planned jobs and return the jobs."""
        rows = []
        for job in self.jobs:
            row = {"id": job.id, "name": job.name, "device": job.device}
            for key, value in job.assignments.items():
                row[_coord_name(key)] = value
            rows.append(row)
        if not rows:
            print("(no jobs)")
            return self.jobs
        try:
            import pandas as pd
            frame = pd.DataFrame(rows).set_index("id")
            print(frame.to_string())
        except ImportError:  # pragma: no cover
            for row in rows:
                print(row)
        return self.jobs

    def execution_options(self) -> dict:
        """Scheduling kwargs, so a retry/failed subset can reuse the policy."""
        return {
            "name": self.name,
            "devices": self.devices,
            "workers": self.workers,
            "max_parallel_per_device": self.max_parallel_per_device,
            "backend": self.backend,
            "precision": self.precision,
            "shared_jit_cache": self.shared_jit_cache,
            "jit_cache": self.jit_cache,
            "retries": self.retries,
            "max_failures": self.max_failures,
            "progress": self.progress,
            "tags": self.tags,
            "threads_per_run": self.threads_per_run,
            "binary": self.binary,
            "cli": self.cli,
            "raise_on_error": self.raise_on_error,
            "check": self.check,
            "cleanup_project": self.cleanup_project,
        }

    # --- scheduling -----------------------------------------------------

    def _resolve_devices(self) -> list:
        if self.devices is not None:
            return [None if d is None else int(d) for d in self.devices] or [None]
        try:
            from pyphoenix.devices import devices as _discover
            found = _discover(backend=self.backend, binary=self.binary)
            indices = [int(d.index) for d in found]
            if indices:
                return indices
        except Exception:
            pass
        return [None]

    def _assign_devices(self) -> None:
        if self._devices_assigned:
            return
        self._resolved_devices = self._resolve_devices()
        pool = self._resolved_devices
        pin = any(d is not None for d in pool)
        for i, job in enumerate(self.jobs):
            job.device = pool[i % len(pool)] if pin else None
        self._devices_assigned = True

    def _resolve_binary(self) -> tuple[Optional[str], Optional[str]]:
        binary = self.binary
        if binary is not None and not isinstance(binary, str):
            path = getattr(binary, "path", None)
            slangc = getattr(binary, "slangc", None)
            return (str(path) if path else None, slangc)
        if isinstance(binary, str):
            if os.path.isfile(binary):
                from pyphoenix import binary as _binary
                return os.path.abspath(binary), _binary._slangc_beside(binary)
            return binary, None
        try:
            from pyphoenix.binary import find_binary
            info = find_binary()
            return info.path, info.slangc
        except Exception:
            return None, None

    def _jid_cache_path(self) -> Optional[str]:
        if not self.shared_jit_cache:
            return None
        if self.jit_cache:
            return os.path.abspath(str(self.jit_cache))
        return os.path.join(self.workspace, ".jitcache")

    def _payload(self, job: Job, binary_path, slangc) -> dict:
        return {
            "id": job.id,
            "index": job.index,
            "name": job.name,
            "path": job.path,
            "config": job.config,
            "config_hash": job.config_hash,
            "device": job.device,
            "tags": job.tags,
            "assignments": job.assignments,
            "binary": binary_path,
            "slangc": slangc,
            "jit_cache": self._jid_cache_path(),
            "threads": self._threads_for_run,
            "retries": self.retries,
            "cli": self.cli,
            "check": self.check,
            "cleanup_project": self.cleanup_project,
            "system": job.system,
            "precision": job.precision,
            "backend": job.backend,
        }

    # --- execution ------------------------------------------------------

    def run(self, *, progress: Optional[bool] = None, workers: Optional[int] = None) -> SweepResult:
        """Execute the planned jobs and collect a :class:`SweepResult`."""
        use_progress = self.progress if progress is None else progress
        os.makedirs(self.workspace, exist_ok=True)
        self._assign_devices()
        workspace = Workspace(self.workspace)

        completed = workspace.completed() if self.resume else set()
        summaries: dict[str, RunResultSummary] = {}
        pending: list[Job] = []
        for job in self.jobs:
            if self.resume and job.config_hash in completed:
                record = workspace.find(job.config)
                summaries[job.id] = self._summary_from_record(job, record)
            else:
                pending.append(job)

        real_devices = [d for d in (self._resolved_devices or []) if d is not None]
        cpu = os.cpu_count() or 1
        default_workers = min(max(1, len(pending)), cpu)
        if real_devices:
            default_workers = min(default_workers, len(real_devices) * self.max_parallel_per_device)
        resolved_workers = int(workers or self.workers or default_workers)
        resolved_workers = max(1, min(resolved_workers, max(1, len(pending))))
        if real_devices and resolved_workers > len(real_devices) * self.max_parallel_per_device:
            warnings.warn(
                "scheduling %d workers over %d device(s) at up to %d job(s) per device "
                "oversubscribes the GPU(s)" % (
                    resolved_workers, len(real_devices), self.max_parallel_per_device),
                RuntimeWarning, stacklevel=2)
        if self.max_parallel_per_device > 1:
            warnings.warn(
                "max_parallel_per_device=%d: time-slicing %s"
                % (self.max_parallel_per_device,
                   "device(s)" if real_devices else "no device"),
                RuntimeWarning, stacklevel=2)
        self._threads_for_run = (
            self.threads_per_run if self.threads_per_run is not None
            else max(1, cpu // max(1, resolved_workers)))

        binary_path, slangc = self._resolve_binary()
        started = time.time()
        cancelled = False
        failures = 0

        def _consume(job: Job, data: dict) -> None:
            nonlocal failures
            summary = self._summary_from_data(job, data)
            summaries[job.id] = summary
            try:
                workspace.record(summary)
            except Exception:
                pass
            if not summary.ok:
                failures += 1

        def _failed_data(job: Job, exc: Exception) -> dict:
            return {"id": job.id, "status": "failed", "returncode": -1,
                    "error": "%s: %s" % (type(exc).__name__, exc), "device": job.device}

        if resolved_workers == 1:
            bar = _make_bar(len(pending), use_progress)
            try:
                for job in pending:
                    data = _run_job(self._payload(job, binary_path, slangc))
                    _consume(job, data)
                    if bar is not None:
                        bar.update(1)
                    if self.max_failures is not None and failures >= self.max_failures:
                        cancelled = True
                        break
            finally:
                if bar is not None:
                    bar.close()
        else:
            import concurrent.futures as _cf
            import multiprocessing
            from multiprocessing import get_context
            # A missing target-specific context falls back to the platform default;
            # "spawn" is Windows-first and safe everywhere.
            try:
                ctx = get_context("spawn")
            except ValueError:  # pragma: no cover - exotic platforms
                ctx = multiprocessing.get_context()
            executor = ProcessPoolExecutor(max_workers=resolved_workers, mp_context=ctx)
            pending_iter = iter(pending)
            in_flight: dict = {}

            def _submit_one() -> bool:
                try:
                    job = next(pending_iter)
                except StopIteration:
                    return False
                in_flight[executor.submit(
                    _run_job, self._payload(job, binary_path, slangc))] = job
                return True

            for _ in range(resolved_workers):
                if not _submit_one():
                    break
            bar = _make_bar(len(pending), use_progress)
            try:
                while in_flight:
                    done, _ = _cf.wait(list(in_flight), return_when=_cf.FIRST_COMPLETED)
                    for future in done:
                        job = in_flight.pop(future)
                        try:
                            data = future.result()
                        except Exception as exc:  # noqa: BLE001
                            data = _failed_data(job, exc)
                        _consume(job, data)
                        if bar is not None:
                            bar.update(1)
                        if self.max_failures is not None and failures >= self.max_failures:
                            cancelled = True
                            break
                    if cancelled:
                        # Drain the jobs already running so they are recorded as
                        # done/failed rather than mislabelled "cancelled".
                        for future in list(in_flight):
                            job = in_flight.pop(future)
                            try:
                                data = future.result()
                            except Exception as exc:  # noqa: BLE001
                                data = _failed_data(job, exc)
                            _consume(job, data)
                            if bar is not None:
                                bar.update(1)
                        break
                    while len(in_flight) < resolved_workers:
                        if not _submit_one():
                            break
            finally:
                if bar is not None:
                    bar.close()
                executor.shutdown(wait=True, cancel_futures=True)

        for job in pending:
            if job.id not in summaries:
                summaries[job.id] = self._summary_from_data(
                    job, {"id": job.id, "status": "cancelled", "returncode": -1,
                          "device": job.device})

        result = SweepResult(
            list(summaries.values()),
            workspace=self.workspace,
            grid_axes=self.grid_axes,
            cancelled=cancelled,
            started=started,
            finished=time.time(),
            meta={"workers": resolved_workers, "devices": self._resolved_devices,
                  "threads_per_run": self._threads_for_run},
        )
        result._sweep = self
        self.result = result
        if self.raise_on_error and result.failed:
            raise RuntimeError(
                "sweep failed for %d/%d job(s)" % (len(result.failed), len(result.runs)))
        return result

    # --- summary construction ------------------------------------------

    def _summary_from_data(self, job: Job, data: Mapping[str, Any]) -> RunResultSummary:
        return RunResultSummary(
            id=job.id,
            index=job.index,
            name=job.name,
            path=job.path,
            config_hash=job.config_hash,
            status=str(data.get("status", "failed")),
            returncode=int(data.get("returncode", -1) or 0),
            duration_s=float(data.get("duration_s", 0.0) or 0.0),
            device=data.get("device", job.device),
            tags=dict(job.tags),
            assignments=dict(job.assignments),
            config=job.config,
            runstring=str(data.get("runstring", "")),
            started=data.get("started", ""),
            finished=data.get("finished", ""),
            log=str(data.get("log", os.path.join(job.path, "phoenix.log"))),
            attempts=int(data.get("attempts", 1) or 1),
            system=str(data.get("system", job.system or "")),
            precision=str(data.get("precision", job.precision or "")),
            backend=str(data.get("backend", job.backend or "")),
            error=str(data.get("error", "") or ""),
        )

    def _summary_from_record(self, job: Job, record) -> RunResultSummary:
        if record is None:
            return self._summary_from_data(job, {"id": job.id, "status": "done",
                                                 "returncode": 0, "device": job.device})
        return RunResultSummary(
            id=job.id,
            index=job.index,
            name=job.name,
            path=job.path,
            config_hash=job.config_hash,
            status="done",
            returncode=record.returncode,
            duration_s=record.duration_s,
            device=job.device,
            tags=dict(job.tags),
            assignments=dict(job.assignments),
            config=job.config,
            runstring=record.runstring,
            started=record.started,
            finished=record.finished,
            log=os.path.join(job.path, "phoenix.log"),
            system=record.system,
            precision=record.precision,
            backend=record.backend,
        )

    # --- convenience proxies to the result ------------------------------

    def _require_result(self) -> SweepResult:
        if self.result is None:
            raise RuntimeError("sweep has not been run yet; call .run() first")
        return self.result

    @property
    def runs(self):
        return self._require_result().runs

    @property
    def ok(self):
        return self._require_result().ok

    @property
    def failed(self):
        return self._require_result().failed

    @property
    def tags_frame(self):
        return self._require_result().tags_frame

    @property
    def ds(self):
        return self._require_result().ds

    def to_dataframe(self):
        return self._require_result().to_dataframe()

    def ensemble(self, *args, **kwargs):
        return self._require_result().ensemble(*args, **kwargs)

    def load(self, *args, **kwargs):
        return self._require_result().load(*args, **kwargs)

    def scalar(self):
        return self._require_result().scalar()

    def save(self, path):
        return self._require_result().save(path)

    def retry_failed(self, **kwargs):
        return self._require_result().retry_failed(**kwargs)


# ---------------------------------------------------------------------------
# progress
# ---------------------------------------------------------------------------

def _make_bar(total: int, enabled: bool, desc: str = "sweep"):
    """A tqdm progress bar (updated manually) or ``None`` when disabled/absent."""
    if not enabled:
        return None
    try:
        from tqdm.auto import tqdm
        return tqdm(total=total, desc=desc, unit="job")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# public constructors
# ---------------------------------------------------------------------------

def parameter_sweep(
    base: Union[RunConfig, Mapping[str, Any]],
    grid: Mapping[str, Any],
    *,
    workspace: Union[str, os.PathLike],
    name: Optional[str] = None,
    devices: Optional[Sequence[int]] = None,
    workers: Optional[int] = None,
    max_parallel_per_device: int = 1,
    backend: Optional[str] = None,
    precision: Optional[str] = None,
    shared_jit_cache: bool = True,
    jit_cache: Optional[str] = None,
    lean_output: bool = True,
    lean_keys: Sequence[str] = ("psi",),
    resume: bool = False,
    retries: int = 0,
    max_failures: Optional[int] = None,
    progress: bool = True,
    dry_run: bool = False,
    tags: Optional[dict] = None,
    group: bool = False,
    threads_per_run: Optional[int] = None,
    binary: Any = None,
    cli: str = "off",
    raise_on_error: bool = False,
    check: bool = True,
    cleanup_project: bool = True,
) -> Sweep:
    """Build and (unless ``dry_run``) execute a cartesian parameter sweep.

    Grid keys are dotted paths:

    * ``system.<param>`` — an inline ``--system`` parameter;
    * ``envelope.<slot>`` — replace (or set the amplitude of) an envelope block;
    * anything else — a (possibly nested) :class:`RunConfig` field such as
      ``tmax`` or ``output.every``.

    Values may be lists/tuples/arrays, 0-argument callables (evaluated once) or
    dicts of sub-parameters applied together. ``group=True`` zips equal-length
    axes in lockstep instead of taking their product.

    Each job gets a deterministic ``0001…`` id, a per-job ``--path
    <workspace>/<id>`` and a ``--name`` derived from its swept values; tags
    record the swept values. With ``lean_output`` only the requested matrices +
    ``scalar`` are written.
    """
    base_cfg = RunConfig.from_dict(base)
    axes = _expand_grid(grid, group=group)
    pairs = [(base_cfg, combo) for combo in _iter_combinations(axes, group=group)]
    jobs = _build_jobs(pairs, workspace=workspace, name=name, tags=tags,
                       lean_output=lean_output, lean_keys=lean_keys,
                       cleanup_project=cleanup_project)
    sweep = Sweep(
        jobs, workspace=workspace,
        grid_axes={key: values for key, values in axes},
        name=name, devices=devices, workers=workers,
        max_parallel_per_device=max_parallel_per_device,
        backend=backend, precision=precision,
        shared_jit_cache=shared_jit_cache, jit_cache=jit_cache,
        resume=resume, retries=retries, max_failures=max_failures,
        progress=progress, tags=tags, threads_per_run=threads_per_run,
        binary=binary, cli=cli, raise_on_error=raise_on_error,
        check=check, cleanup_project=cleanup_project,
    )
    if dry_run:
        sweep._assign_devices()
        sweep.preview()
        return sweep
    sweep.run()
    return sweep


def run_many(
    configs: Iterable[Union[RunConfig, Mapping[str, Any]]],
    *,
    workspace: Union[str, os.PathLike],
    name: Optional[str] = None,
    tags: Optional[Sequence[dict]] = None,
    devices: Optional[Sequence[int]] = None,
    workers: Optional[int] = None,
    max_parallel_per_device: int = 1,
    backend: Optional[str] = None,
    precision: Optional[str] = None,
    shared_jit_cache: bool = True,
    jit_cache: Optional[str] = None,
    lean_output: bool = True,
    lean_keys: Sequence[str] = ("psi",),
    resume: bool = False,
    retries: int = 0,
    max_failures: Optional[int] = None,
    progress: bool = True,
    dry_run: bool = False,
    threads_per_run: Optional[int] = None,
    binary: Any = None,
    cli: str = "off",
    raise_on_error: bool = False,
    check: bool = True,
    cleanup_project: bool = True,
) -> Sweep:
    """Execute an explicit list of configs (Monte-Carlo seeds, optimizers, …).

    Same scheduling policy as :func:`parameter_sweep`; ``tags`` may be a list
    aligned with *configs*.
    """
    config_list = list(configs)
    per_job_tags = list(tags) if tags is not None else None
    if per_job_tags is not None and len(per_job_tags) != len(config_list):
        raise ValueError("tags length %d != config count %d"
                         % (len(per_job_tags), len(config_list)))
    pairs = [(RunConfig.from_dict(cfg), {}) for cfg in config_list]
    jobs = _build_jobs(pairs, workspace=workspace, name=name, tags=None,
                       lean_output=lean_output, lean_keys=lean_keys,
                       cleanup_project=cleanup_project, per_job_tags=per_job_tags)
    sweep = Sweep(
        jobs, workspace=workspace, name=name, devices=devices, workers=workers,
        max_parallel_per_device=max_parallel_per_device,
        backend=backend, precision=precision,
        shared_jit_cache=shared_jit_cache, jit_cache=jit_cache,
        resume=resume, retries=retries, max_failures=max_failures,
        progress=progress, tags={}, threads_per_run=threads_per_run,
        binary=binary, cli=cli, raise_on_error=raise_on_error,
        check=check, cleanup_project=cleanup_project,
    )
    if dry_run:
        sweep._assign_devices()
        sweep.preview()
        return sweep
    sweep.run()
    return sweep
