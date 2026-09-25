"""Run PHOENIX: :class:`Simulation`, :class:`RunHandle`, :class:`RunResult`.

``Simulation`` owns the machine-level defaults (system, precision, backend,
device, workspace, JIT cache) and builds/launches runs. A run can be blocking
(:meth:`Simulation.run`) or non-blocking (:meth:`Simulation.start` returning a
:class:`RunHandle` with progress/cancel). Both produce a :class:`RunResult`.

IPython is optional (decision D-PY-1): the module imports and runs without it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Union

from pyphoenix import binary as _binary
from pyphoenix import results as _results
from pyphoenix.binary import BinaryInfo
from pyphoenix.config import RunConfig
from pyphoenix.manifest import Workspace

__all__ = ["Simulation", "RunHandle", "RunResult"]

_VALID_CLI = ("auto", "off", "plain", "json", "rich", "live", "milestones",
              "verbose", "debug", "less", "mute")

_PROGRESS_PATTERNS = (
    re.compile(r"\bT\s*=\s*([0-9eE.+-]+)"),
    re.compile(r"Progress[:=]\s*([0-9eE.+-]+)"),
)


def _have_ipython() -> bool:
    try:  # pragma: no cover - depends on the environment
        import IPython.display  # noqa: F401
        return True
    except Exception:
        return False


def _console(text: str) -> None:
    """Write to stdout without raising on a non-UTF-8 terminal."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(enc, "replace").decode(enc))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_progress_line(line: str) -> Optional[dict]:
    """Best-effort parse of one console progress line into a sample dict."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                return payload
        except ValueError:
            return None
    sample: dict[str, Any] = {}
    for pattern in _PROGRESS_PATTERNS:
        match = pattern.search(stripped)
        if match:
            try:
                sample["t"] = float(match.group(1))
            except ValueError:
                pass
    match = re.search(r"(?:Time per ps|Runtime)[:=\s]+([0-9eE.+-]+)", stripped)
    if match:
        sample["wall_s"] = float(match.group(1))
    if stripped.startswith(("key=", "progress=")) or "=" in stripped and " " not in stripped:
        for key, value in re.findall(r"([A-Za-z_]+)=([^\s]+)", stripped):
            sample.setdefault(key, value)
    return sample or None


@dataclass
class RunResult:
    """The outcome of one PHOENIX run."""

    path: str
    workspace: str
    config: RunConfig
    runstring: str
    returncode: int
    stdout: str
    stderr: str
    started: Optional[datetime]
    finished: Optional[datetime]
    duration: float
    binary: Optional[BinaryInfo]
    device: Any
    tags: dict = field(default_factory=dict)
    system: str = ""
    precision: str = ""
    backend: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def raise_for_status(self) -> None:
        if self.ok:
            return
        tail = (self.stderr or self.stdout or "").strip().splitlines()[-15:]
        raise RuntimeError(
            "PHOENIX run failed (rc=%d).\n%s" % (self.returncode, "\n".join(tail)))

    # --- reading --------------------------------------------------------

    def load(self, query=None, exact: bool = False):
        return _results.load(self.path, query=query, exact=exact)

    def load_all(self, query, exact: bool = False):
        return _results.load_all(self.path, query=query, exact=exact)

    def scalar(self):
        """The ``scalar``/``times`` time series (xarray Dataset or a dict)."""
        for name in ("scalar.txt", "times.txt"):
            candidate = os.path.join(self.path, name)
            if os.path.isfile(candidate):
                from pyphoenix.io import read_table
                columns = read_table(candidate)
                try:
                    import xarray as xr
                except ImportError:
                    return columns
                return xr.Dataset({k: ("index", v) for k, v in columns.items()})
        raise FileNotFoundError("no scalar.txt/times.txt in %s" % self.path)

    def _timeoutput_dir(self) -> str:
        """Locate the history-frame directory of this run.

        A headless run writes ``<path>/timeoutput/``; a run with ``--name X``
        writes ``<path>/X_timeoutput/``. Prefer whichever one actually holds
        frames.
        """
        default = os.path.join(self.path, "timeoutput")
        if os.path.isdir(default) and os.listdir(default):
            return default
        if os.path.isdir(self.path):
            for name in sorted(os.listdir(self.path)):
                candidate = os.path.join(self.path, name)
                if (name.endswith("timeoutput") and os.path.isdir(candidate)
                        and os.listdir(candidate)):
                    return candidate
        return default

    def history(self, matrix: Optional[str] = None, **kwargs):
        """Chunked access to ``timeoutput/`` (see :class:`pyphoenix.analysis.History`)."""
        from pyphoenix.analysis.history import History
        return History(self._timeoutput_dir(), matrix=matrix, **kwargs)

    @property
    def analysis(self):
        return _AnalysisView(self.path)

    def field(self, name: str, exact: bool = False):
        """Load matrix *name* as a :class:`pyphoenix.analysis.Field`."""
        from pyphoenix.analysis.field import Field
        return Field.from_run(self, name, exact=exact)

    @property
    def project(self):
        from pyphoenix.project import load_phoenix
        stem = self.config.name or "phoenix"
        for base in (self.workspace, self.path):
            candidate = os.path.join(base, stem + ".phoenix")
            if os.path.isfile(candidate):
                return load_phoenix(candidate)
        raise FileNotFoundError("no .phoenix project in %s" % self.workspace)


class _AnalysisView:
    """Read the ``analysis/`` CSVs written by ``--trackPoint``/``--trackCut``/``--matrixStats``.

    ``read(name)``/attribute access return the parsed columns; ``all()`` scans
    the directory into ``{stem: parsed}``. The physics layer for matrices lives
    on :meth:`RunResult.field` and :meth:`RunResult.history`.
    """

    def __init__(self, path: str):
        self._dir = os.path.join(path, "analysis")

    def read(self, name: str):
        from pyphoenix.io import read_analysis
        return read_analysis(os.path.join(self._dir, name))

    def keys(self) -> list[str]:
        if not os.path.isdir(self._dir):
            return []
        return sorted(n[:-4] for n in os.listdir(self._dir) if n.endswith(".csv"))

    def all(self) -> dict:
        from pyphoenix.io import read_analysis
        return read_analysis(self._dir)

    def _read_many(self, stem: str, suffixes) -> dict:
        from pyphoenix.io import read_analysis
        out: dict = {}
        for suffix, key in suffixes:
            path = os.path.join(self._dir, stem + suffix)
            if os.path.isfile(path):
                out[key] = read_analysis(path)
        return out

    def cut(self, matrix: str, tag: str = "cut") -> dict:
        """The ``--trackCut`` products for *matrix*/*tag*.

        Returns ``{"kymograph": …, "kfft": …, "tfft": …}``, omitting whichever
        of the three CSVs the run did not request (``sfft``/``tfft``).
        """
        return self._read_many("%s_%s" % (matrix, tag), (
            ("_kymograph.csv", "kymograph"),
            ("_kfft.csv", "kfft"),
            ("_tfft.csv", "tfft"),
        ))

    def point(self, matrix: str, tag: str = "point") -> dict:
        """The ``--trackPoint`` products (``series``/``spectrum``/``peaks``)."""
        return self._read_many("%s_%s" % (matrix, tag), (
            ("_series.csv", "series"),
            ("_spectrum.csv", "spectrum"),
            ("_peaks.csv", "peaks"),
        ))

    def stats(self, matrix: str, tag: str = "stats") -> dict:
        """The ``--matrixStats`` product for *matrix*/*tag*."""
        return self._read_many("%s_%s" % (matrix, tag), (("_stats.csv", "stats"),))

    def __getattr__(self, name):
        return self.read(name + ".csv")

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "AnalysisView(%s)" % self._dir


class RunHandle:
    """A non-blocking handle around a PHOENIX subprocess."""

    def __init__(self, process, config: RunConfig, argv, workspace, binary,
                 device=None, progress: Optional[Callable] = None,
                 cli: str = "auto", doprint: bool = True, tags=None,
                 record: bool = True):
        self._process = process
        self.config = config
        self.argv = list(argv)
        self.workspace = workspace
        self.binary = binary
        self.device = device
        self.cli = cli
        self.doprint = doprint
        self.tags = dict(tags or {})
        self.returncode: Optional[int] = None
        self.started = _now()
        self.finished: Optional[datetime] = None
        self._progress_cb = progress
        self._progress: Optional[dict] = None
        self._record = record
        self._lock = threading.Lock()
        self._out: list[str] = []
        self._err: list[str] = []
        self._done = threading.Event()
        self._live = (cli == "live") and _have_ipython()
        self._live_buf: list[str] = []
        self._ipython = None
        if self._live:
            try:  # pragma: no cover - only inside a notebook
                from IPython.display import clear_output
                self._ipython = clear_output
            except Exception:
                self._live = False
        self._threads = [
            threading.Thread(target=self._pump_stdout, daemon=True),
            threading.Thread(target=self._pump_stderr, daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    # --- pumping --------------------------------------------------------

    def _pump_stdout(self) -> None:
        for line in self._process.stdout:
            with self._lock:
                self._out.append(line)
            sample = _parse_progress_line(line)
            if sample is not None:
                merged = dict(self._progress or {})
                merged.update(sample)
                self._progress = merged
                if self._progress_cb is not None:
                    try:
                        self._progress_cb(merged)
                    except Exception:
                        pass
            if self._live:
                self._render_live(line)
            elif self.doprint:
                _console(line)

    def _pump_stderr(self) -> None:
        for line in self._process.stderr:
            with self._lock:
                self._err.append(line)
            if self.doprint and not self._live:
                _console(line)

    def _render_live(self, line: str) -> None:  # pragma: no cover - notebook only
        if any(marker in line for marker in ("T =", "Progress:", "Runtime:", "Time per ps:")):
            self._live_buf.append(line)
        if "Time per ps:" in line and self._ipython is not None:
            self._ipython(wait=True)
            for buffered in self._live_buf:
                _console(buffered)
            self._live_buf = []

    # --- lifecycle ------------------------------------------------------

    def poll(self) -> Optional[int]:
        code = self._process.poll()
        if code is not None:
            self.returncode = code
        return code

    @property
    def progress(self) -> Optional[dict]:
        return self._progress

    @property
    def stdout(self) -> str:
        with self._lock:
            return "".join(self._out)

    @property
    def stderr(self) -> str:
        with self._lock:
            return "".join(self._err)

    def cancel(self, grace: float = 5.0) -> int:
        """Terminate the run, escalating to kill after *grace* seconds."""
        if self.poll() is None:
            try:
                self._process.terminate()
            except Exception:
                pass
            try:
                self._process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    self._process.kill()
                except Exception:
                    pass
        self._join()
        return self.returncode if self.returncode is not None else -1

    def wait(self, timeout: Optional[float] = None) -> RunResult:
        try:
            code = self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TimeoutError("PHOENIX run did not finish within %s s" % timeout)
        self.returncode = code
        self._join()
        self.finished = _now()
        result = self._build_result()
        if self._record:
            try:
                Workspace(self.workspace).record(result)
            except Exception:
                pass
        return result

    def result(self) -> RunResult:
        if self._done.is_set():
            return self._build_result()
        return self.wait()

    def _join(self) -> None:
        for thread in self._threads:
            thread.join(timeout=10)
        self._done.set()

    def _build_result(self) -> RunResult:
        system = self.config.system
        if isinstance(system, (list, tuple)) and system:
            system = system[0]
        finished = self.finished or _now()
        return RunResult(
            path=self._effective_path(),
            workspace=self.workspace,
            config=self.config,
            runstring=" ".join(self.argv),
            returncode=self.returncode if self.returncode is not None else -1,
            stdout=self.stdout,
            stderr=self.stderr,
            started=self.started,
            finished=finished,
            duration=(finished - self.started).total_seconds(),
            binary=self.binary,
            device=self.device,
            tags=self.tags,
            system=str(system or ""),
            precision=str(self.config.precision or ""),
            backend=str(self.config.backend or ""),
        )

    def _effective_path(self) -> str:
        return _results.latest_dir(self.workspace)


class Simulation:
    """Machine-level defaults for launching PHOENIX runs."""

    def __init__(self, system: str = "gpscalar", precision: str = "fp32",
                 backend: Optional[str] = None, device: Optional[int] = None,
                 workspace: Optional[str] = None, name: Optional[str] = None,
                 binary: Union[None, str, BinaryInfo] = None,
                 hint_path: Optional[str] = None, jit_cache: str = "shared",
                 default_project: Any = None, cli: str = "auto",
                 threads: Optional[int] = None, headless: bool = True,
                 debug: bool = False, visible_devices: Optional[Any] = None):
        if cli not in _VALID_CLI and " " not in str(cli):
            raise ValueError(
                "cli must be one of %s, or a raw `--cli` body such as "
                "'loglevel trace' (got %r)" % (_VALID_CLI, cli))
        self.system = system
        self.precision = precision
        self.backend = backend
        self.device = device
        # When set, pin the process to this physical device via
        # ``CUDA_VISIBLE_DEVICES`` (the in-process ``--gpu`` index is then 0).
        self.visible_devices = visible_devices
        self.workspace = os.path.abspath(workspace) if workspace else None
        self.name = name
        self._binary = binary
        self._hint_path = hint_path
        self.jit_cache = jit_cache
        self.default_project = default_project
        self.cli = cli
        self.threads = threads
        self.headless = headless
        self.debug = debug

    # --- binary ---------------------------------------------------------

    def binary(self) -> BinaryInfo:
        if isinstance(self._binary, BinaryInfo):
            return self._binary
        if isinstance(self._binary, str) and os.path.isfile(self._binary):
            return BinaryInfo(path=os.path.abspath(self._binary),
                              slangc=_binary._slangc_beside(self._binary)
                              or _binary._slangc_from_env_or_path())
        return _binary.find_binary(hint_path=self._hint_path, explicit=self._binary)

    # --- config / argv --------------------------------------------------

    def _default_workspace(self) -> str:
        os.makedirs("phoenix_tmp", exist_ok=True)
        index = 0
        while os.path.isdir(os.path.join("phoenix_tmp", str(index))):
            index += 1
        return os.path.abspath(os.path.join("phoenix_tmp", str(index)))

    def _build_config(self, config, save_project=None) -> RunConfig:
        cfg = RunConfig.from_dict(config)
        if cfg.system is None and cfg._system_raw is None:
            cfg.system = self.system
        if cfg.precision is None:
            cfg.precision = self.precision
        if cfg.backend is None:
            cfg.backend = self.backend
        if cfg.device is None:
            cfg.device = self.device
        if cfg.threads is None:
            cfg.threads = self.threads
        if cfg.workspace is None:
            cfg.workspace = self.workspace or self._default_workspace()
        if cfg.name is None and self.name is not None:
            cfg.name = self.name
        cfg.headless = self.headless
        # RunConfig normalizes the shorthand onto the binary's `--cli` grammar.
        if self.cli != "auto":
            cfg.cli = self.cli
        if save_project is not None:
            cfg.project = save_project
        elif cfg.project is None and self.default_project is not None:
            cfg.project = self.default_project
        return cfg

    def _environment(self, binary: BinaryInfo, cfg: RunConfig) -> dict:
        env = os.environ.copy()
        if binary.slangc:
            env["PHOENIX_SLANGC"] = binary.slangc
        if self.visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.visible_devices)
        elif cfg.device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cfg.device)
        cache = self._jit_cache_dir(cfg.workspace)
        if cache:
            env["PHOENIX_CACHE_DIR"] = cache
        return env

    def _jit_cache_dir(self, workspace: str) -> Optional[str]:
        if self.jit_cache is None or self.jit_cache is False:
            return None
        if isinstance(self.jit_cache, str):
            if self.jit_cache == "shared":
                return os.path.expanduser(os.path.join("~", ".cache", "phoenix"))
            if self.jit_cache == "local":
                return os.path.join(workspace, ".phoenix_cache")
            if self.jit_cache:
                return os.path.abspath(self.jit_cache)
        return None

    # --- launching ------------------------------------------------------

    def start(self, config, *, save_project=None, check: bool = True,
              progress: Optional[Callable] = None, doprint: bool = True,
              tags: Optional[dict] = None, record: bool = True) -> RunHandle:
        binary = self.binary()
        cfg = self._build_config(config, save_project)
        if check:
            cfg.validate(binary)
        os.makedirs(cfg.workspace, exist_ok=True)
        argv = cfg.to_argv(binary, default_project_none=(cfg.project is None))
        if self.debug:
            print(" ".join(argv))
        env = self._environment(binary, cfg)
        process = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            text=True, encoding="utf-8", errors="replace")
        return RunHandle(process, cfg, argv, cfg.workspace, binary,
                         device=cfg.device, progress=progress, cli=self.cli,
                         doprint=doprint, tags=tags, record=record)

    def run(self, config, *, save_project=None, check: bool = True,
            doprint: bool = True, tags: Optional[dict] = None,
            record: bool = True) -> RunResult:
        handle = self.start(config, save_project=save_project, check=check,
                            doprint=doprint, tags=tags, record=record)
        return handle.wait()
