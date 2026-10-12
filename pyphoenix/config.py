"""Typed run configuration and PHOENIX argv serialisation.

``RunConfig`` mirrors the PHOENIX parameter registry. It is the single place
that turns a (typed or legacy-dict) configuration into a command line, so the
emission grammar — output/FFT cadence, envelope blocks, inline system
parameters, analysis specs, project policy — exists exactly once.

A plain ``dict`` is still accepted wherever a ``RunConfig`` is expected (decision
D-PY-2); :meth:`RunConfig.from_dict` normalises it, preserving the original key
order so an existing notebook's runstring is reproduced byte-for-byte.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

from pyphoenix import binary as _binary
from pyphoenix.binary import BinaryInfo
from pyphoenix.project import PROFILES

__all__ = ["RunConfig"]

# Independent output/measurement channels accepted by `--output <channel> every`.
_OUTPUT_CHANNELS = ("gui", "points", "cuts", "stats", "history")

_ANALYSIS_KEYS = {
    "points": "--trackPoint",
    "cuts": "--trackCut",
    "stats": "--matrixStats",
}

# Maps a typed field/legacy key to the CLI spelling used on the wire.
_CLI_KEY = {
    "N": "N",
    "L": "L",
    "boundary": "boundary",
    "tmax": "tmax",
    "tstep": "tstep",
    "output": "output",
    "fft": "fft",
    "init": "initRandom",
    "seed": "seed",
    "rng_engine": "rngEngine",
    "jit": "jit",
    "cli": "cli",
    "benchmark": "benchmark",
    "autotune": "autotune",
    "device": "gpu",
}

_KNOWN_FIELDS = {
    "system", "params", "envelope", "N", "L", "boundary", "tmax", "tstep",
    "output", "fft", "history", "points", "cuts", "stats", "init", "seed",
    "rng_engine", "precision", "backend", "device", "threads", "workspace",
    "name", "project", "import_project", "resume", "jit", "cli", "benchmark",
    "autotune", "headless", "extra",
}


def _cadence_tokens(v):
    """Render one cadence value as the ``every <X> [unit] [exactly]`` clause tokens."""
    if v is None or v is True:
        return []
    if isinstance(v, dict):
        if v.get("every") is None:
            return []
        toks = ["every", str(v["every"])]
        if v.get("unit") is not None:
            toks.append(str(v["unit"]))
        if v.get("exact"):
            toks.append("exactly")
        return toks
    if isinstance(v, (list, tuple)):
        return [str(e) for e in v]
    return ["every", str(v)]


def _normalize_envelope_slot(name):
    """Fold legacy camelCase spellings onto the declared snake_case slot.

    A C1 envelope slot is named after its ``& envelope`` matrix, so the
    ``_plus``/``_minus`` suffix is significant for twin systems (gptetm's
    ``pump_plus``/``pulse_plus``/``fft_mask_plus``) and is preserved; only
    camelCase is folded (``fftMask`` -> ``fft_mask``). Composite ``a+b`` specs
    pass through unchanged.
    """
    return re.sub(r"(?<!^)(?=[A-Z])", "_", str(name)).lower()


def _normalize_cli(value):
    """Fold shorthand ``cli=`` values onto the binary's ``--cli`` grammar.

    The binary accepts ``--cli verbose|less|mute`` and explicit
    ``loglevel <...>`` / ``progress <...>`` pairs. A bare ``off``/``json``/
    ``plain``/``live``/``milestones`` is a *progress* value, ``rich`` is the
    toolkit's live alias and ``debug``/``verbose`` mean debug logging. Anything
    else (e.g. ``"loglevel trace logs 5"``) passes through as a raw body.
    Returns ``None`` for ``auto`` (emit nothing; use the binary default).
    """
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).strip()
    if text == "auto" or not text:
        return None
    if text in ("off", "json", "plain", "live", "milestones"):
        return ["progress", text]
    if text == "rich":
        return ["progress", "live"]
    if text in ("verbose", "debug"):
        return ["loglevel", "debug"]
    if text in ("less", "mute"):
        return [text]
    return text.split()


def _flatten(v) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [str(e) for e in v]
    return [str(v)]


@dataclass
class RunConfig:
    """A typed PHOENIX run configuration."""

    system: Any = None
    params: Mapping[str, Any] = field(default_factory=dict)
    envelope: Any = None
    N: Any = None
    L: Any = None
    boundary: Any = None
    tmax: Any = None
    tstep: Any = None
    output: Any = None
    fft: Any = None
    history: Any = None
    points: Any = field(default_factory=list)
    cuts: Any = field(default_factory=list)
    stats: Any = field(default_factory=list)
    init: Any = None
    seed: Any = None
    rng_engine: Any = None
    precision: Optional[str] = None
    backend: Optional[str] = None
    device: Optional[Any] = None
    threads: Optional[Any] = None
    workspace: Optional[str] = None
    name: Optional[str] = None
    project: Any = None
    import_project: Any = None
    resume: Optional[bool] = None
    jit: Any = None
    cli: Any = None
    benchmark: Any = None
    autotune: Any = None
    headless: bool = True
    extra: Sequence[str] = field(default_factory=list)

    # Ordered legacy emission (set by from_dict). When present, `to_argv`
    # reproduces the original key order exactly.
    _raw: Optional[OrderedDict] = field(default=None, repr=False, compare=False)
    _system_raw: Any = field(default=None, repr=False, compare=False)
    _envelope_raw: Any = field(default=None, repr=False, compare=False)

    # --- construction ---------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RunConfig":
        """Build a config from a legacy dict (accepting a RunConfig unchanged)."""
        if isinstance(d, RunConfig):
            return d
        if not isinstance(d, Mapping):
            raise TypeError("RunConfig.from_dict expects a mapping, got %r" % type(d))
        raw: OrderedDict = OrderedDict()
        for key, value in d.items():
            if key in ("system", "envelope"):
                continue
            raw[key] = value
        cfg = cls()
        cfg._system_raw = d.get("system")
        cfg._envelope_raw = d.get("envelope")
        cfg._raw = raw
        # Mirror the well-known keys into typed fields for introspection.
        cfg.N = raw.get("N")
        cfg.L = raw.get("L")
        cfg.boundary = raw.get("boundary")
        cfg.tmax = raw.get("tmax")
        cfg.tstep = raw.get("tstep")
        cfg.output = raw.get("output")
        cfg.fft = raw.get("fft")
        cfg.history = raw.get("historyMatrix", raw.get("history"))
        cfg.init = raw.get("initRandom", raw.get("init"))
        cfg.seed = raw.get("seed")
        cfg.rng_engine = raw.get("rngEngine", raw.get("rng_engine"))
        cfg.threads = raw.get("threads")
        cfg.precision = raw.get("precision")
        cfg.backend = raw.get("backend")
        cfg.device = raw.get("gpu", raw.get("device"))
        cfg.system = cfg._system_raw
        cfg.envelope = cfg._envelope_raw
        if "path" in raw:
            cfg.workspace = raw["path"]
        if "workspace" in raw:
            cfg.workspace = raw["workspace"]
        if "name" in raw:
            cfg.name = raw["name"]
        return cfg

    @classmethod
    def lean(cls, keys=("psi",), **kwargs) -> "RunConfig":
        """The lean sweep preset: only the requested final matrices + scalar, no initial dump."""
        cfg = cls(**kwargs)
        cfg.output = {"keys": list(keys) + ["scalar", "not", "initial"], "history": None, "gui": None}
        return cfg

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in _KNOWN_FIELDS if k != "extra"}
        out["extra"] = list(self.extra or [])
        return out

    # --- argv emission --------------------------------------------------

    def _system_tokens(self) -> list[str]:
        value = self._system_raw if self._system_raw is not None else self.system
        if value is None and not self.params:
            return []
        if isinstance(value, (list, tuple)):
            return ["--system"] + [str(e) for e in value]
        tokens = ["--system", str(value)]
        for key, val in (self.params or {}).items():
            tokens.append(str(key))
            tokens += _flatten(val)
        return tokens

    def _envelope_tokens(self) -> list[str]:
        value = self._envelope_raw if self._envelope_raw is not None else self.envelope
        if value is None:
            return []
        blocks = value
        if blocks and not isinstance(blocks[0], (list, tuple)):
            blocks = [blocks]
        tokens: list[str] = []
        for block in blocks:
            block = list(block)
            if block:
                block[0] = _normalize_envelope_slot(block[0])
            tokens.append("--envelope")
            tokens += [str(e) for e in block]
        return tokens

    def _output_tokens(self, value) -> list[str]:
        if isinstance(value, list) and value and all(isinstance(b, dict) for b in value):
            blocks = value
        else:
            blocks = [value]
        tokens: list[str] = []
        for block in blocks:
            tokens.append("--output")
            if isinstance(block, dict):
                if block.get("every") is not None:
                    tokens += ["every", str(block["every"])]
                    if block.get("unit") is not None:
                        tokens.append(str(block["unit"]))
                    if block.get("exact"):
                        tokens.append("exactly")
                keys = block.get("keys")
                if keys is not None:
                    tokens += [str(e) for e in (keys if isinstance(keys, (list, tuple)) else [keys])]
                for ch in _OUTPUT_CHANNELS:
                    ctoks = _cadence_tokens(block.get(ch))
                    if ctoks:
                        tokens += [ch] + ctoks
            elif isinstance(block, (list, tuple)):
                tokens += [str(e) for e in block]
            else:
                tokens.append(str(block))
        return tokens

    def _fft_tokens(self, value) -> list[str]:
        tokens = ["--fft"]
        if isinstance(value, dict):
            if value.get("every") is not None:
                tokens += ["every", str(value["every"])]
                if value.get("unit") is not None:
                    tokens.append(str(value["unit"]))
        elif isinstance(value, (list, tuple)):
            tokens += [str(e) for e in value]
        elif value is not None and value is not True:
            tokens.append(str(value))
        return tokens

    def _analysis_tokens(self, key: str, value) -> list[str]:
        flag = _ANALYSIS_KEYS[key]
        if not value:
            return []
        blocks = value if isinstance(value, list) and value and isinstance(value[0], (list, tuple, dict)) else [value]
        tokens: list[str] = []
        for block in blocks:
            tokens.append(flag)
            if isinstance(block, dict):
                tokens += [str(e) for e in _spec_tokens(block)]
            else:
                tokens += [str(e) for e in block]
        return tokens

    def _emit_generic(self, tokens: list[str], key: str, value) -> None:
        if value is None:
            return
        if key == "output":
            tokens += self._output_tokens(value)
            return
        if key == "fft":
            tokens += self._fft_tokens(value)
            return
        if key in ("history", "historyMatrix"):
            tokens.append("--historyMatrix")
            tokens += _flatten(value)
            return
        if key in _ANALYSIS_KEYS:
            tokens += self._analysis_tokens(key, value)
            return
        if key in ("path", "workspace", "name"):
            return  # handled by the runtime section
        if key in ("system", "envelope"):
            return
        if key == "cli":
            value = _normalize_cli(value)
            if value is None:
                return
        tokens.append("--" + str(key))
        if value is True:
            return
        tokens += _flatten(value)

    def _runtime_tokens(self, emitted: set[str]) -> list[str]:
        tokens: list[str] = []
        if self.backend is not None and "backend" not in emitted:
            tokens += ["--backend", str(self.backend)]
        if self.device is not None and "gpu" not in emitted and "device" not in emitted:
            tokens += ["--gpu", str(self.device)]
        if self.precision is not None and "precision" not in emitted:
            tokens += ["--precision", str(self.precision)]
        if self.threads is not None and "threads" not in emitted:
            tokens += ["--threads", str(self.threads)]
        return tokens

    def _project_tokens(self) -> list[str]:
        value = self.project
        tokens = ["--project", "export"]
        if value is True:
            return tokens
        if isinstance(value, (tuple, list)) and len(value) == 2:
            path, prof = value
            if path:
                tokens.append(str(path))
            if prof in PROFILES:
                tokens += ["profile", str(prof)]
            return tokens
        value = str(value)
        if value in PROFILES:
            tokens += ["profile", value]
        else:
            tokens.append(value)
        return tokens

    def _supports_project_none(self, binary) -> bool:
        try:
            return bool(_binary.capabilities(binary).supports_project_none)
        except Exception:
            return False

    def to_argv(self, binary: Union[None, str, BinaryInfo] = None, *,
                default_project_none: bool = False) -> list[str]:
        """Serialise this config to a PHOENIX argv list (pure; no I/O)."""
        if isinstance(binary, BinaryInfo):
            tokens = [binary.path]
        elif binary is None:
            tokens = ["PHOENIX"]
        else:
            tokens = [str(binary)]

        tokens += self._system_tokens()

        emitted: set[str] = set()
        if self._raw is not None:
            for key, value in self._raw.items():
                self._emit_generic(tokens, key, value)
                emitted.add(key)
        for name in ("N", "L", "boundary", "tmax", "tstep", "output", "fft",
                     "history", "init", "seed", "rng_engine", "jit", "cli",
                     "benchmark", "autotune"):
            key = _CLI_KEY.get(name, name)
            # A legacy dict may already have emitted `historyMatrix`/`initRandom`;
            # do not emit the typed field a second time.
            if key in emitted or (name == "history" and "historyMatrix" in emitted):
                continue
            value = getattr(self, name)
            if value is None:
                continue
            self._emit_generic(tokens, key, value)
            emitted.add(key)
        for name in ("points", "cuts", "stats"):
            if name in emitted or not getattr(self, name):
                continue
            tokens += self._analysis_tokens(name, getattr(self, name))
            emitted.add(name)
        for tok in self.extra or []:
            tokens.append(str(tok))

        tokens += self._envelope_tokens()

        if self.workspace is not None and "path" not in emitted and "workspace" not in emitted:
            tokens += ["--path", str(self.workspace)]
        if self.name is not None and "name" not in emitted:
            tokens += ["--name", str(self.name)]

        tokens += self._runtime_tokens(emitted)

        if self.headless:
            tokens.append("-headless")

        if self.import_project is not None:
            tokens += ["--project", "import", str(self.import_project)]
            if self.resume is True:
                tokens.append("resume")
            elif self.resume is False:
                tokens.append("replay")
        elif self.project is None:
            if default_project_none and self._supports_project_none(binary):
                tokens += ["--project", "none"]
        elif self.project is False or (isinstance(self.project, str) and self.project == "none"):
            if self._supports_project_none(binary):
                tokens += ["--project", "none"]
            else:
                raise ValueError(
                    "this PHOENIX binary does not support `--project none`; "
                    "omit project= to accept the binary default, or upgrade "
                    "PHOENIX (M6.3).")
        else:
            tokens += self._project_tokens()

        return tokens

    def runstring(self, binary: Union[None, str, BinaryInfo] = None) -> str:
        return " ".join(self.to_argv(binary))

    # --- validation -----------------------------------------------------

    def validate(self, binary: Union[None, str, BinaryInfo] = None) -> None:
        """Check the config against the binary's advertised capabilities."""
        caps = _binary.capabilities(binary)
        if self.precision is not None and self.precision not in caps.precisions:
            raise ValueError("precision %r not supported by this binary (have %s)"
                             % (self.precision, ", ".join(caps.precisions)))
        if self.backend is not None and self.backend not in caps.backends:
            raise ValueError("backend %r not supported by this binary (have %s)"
                             % (self.backend, ", ".join(caps.backends)))
        if self.device is not None:
            try:
                if int(self.device) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError("device must be a non-negative integer, got %r" % (self.device,))


def _spec_tokens(spec: Mapping[str, Any]) -> list[str]:
    """Serialise one analysis spec dict into its keyword tokens.

    Recognised keys: ``matrix``, ``col``, ``row``, ``axis``, ``index``, ``tag``
    (or ``tagname``), ``label`` plus the option keywords ``fft``, ``sfft``,
    ``tfft``, ``window``, ``comp``, ``peak``, ``maxtracks``, ``tol``, ``gap``,
    ``every``, ``track``, ``out``. Unknown keys are ignored.
    """
    tokens: list[str] = []
    if spec.get("matrix") is not None:
        tokens.append(str(spec["matrix"]))
    if spec.get("col") is not None:
        tokens.append(str(spec["col"]))
    if spec.get("row") is not None:
        tokens.append(str(spec["row"]))
    if spec.get("axis") is not None:
        tokens.append(str(spec["axis"]))
    if spec.get("index") is not None:
        tokens.append(str(spec["index"]))
    tag = spec.get("tag", spec.get("tagname"))
    if tag is not None:
        tokens += ["tagname", str(tag)]
    if spec.get("label") is not None:
        tokens.append(str(spec["label"]))
    for flag in ("fft", "sfft", "tfft", "track"):
        if spec.get(flag) is True:
            tokens.append(flag)
    for kw in ("window", "comp", "peak", "maxtracks", "tol", "gap", "every", "out"):
        if spec.get(kw) is not None:
            tokens += [kw, str(spec[kw])]
    return tokens
