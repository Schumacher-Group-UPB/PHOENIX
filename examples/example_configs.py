"""Canonical PHOENIX run configurations for the example notebooks.

Every example's runstring lives here once, as a typed
:class:`pyphoenix.RunConfig`: the notebooks import these builders (so the
physics setup reads the same everywhere) and
``pyphoenix/tests/test_examples_runstrings.py`` asserts the serialised argv, so
a refactor of the emitter cannot silently drop a native feature.

This module is deliberately **config only** — no plotting (that is
:mod:`examples.utils`) and no PHOENIX I/O. The notebooks call
:func:`pyphoenix.save_matrix` themselves for the matrices they generate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pyphoenix as px

__all__ = [
    "EXAMPLE1", "example_1_config",
    "EXAMPLE2", "example_2_config", "example_2_scan_configs",
    "EXAMPLE3", "example_3_config", "EXAMPLE3_SETTINGS",
    "EXAMPLE4", "example_4_config", "EXAMPLE4_PUMP_AMPS", "EXAMPLE4_MC_RUNS",
    "EXAMPLE5", "example_5_config",
]

PYTHON_POTENTIAL_MARKER = "PHOENIX_PYTHON_MATRIX"


# ---------------------------------------------------------------------------
# example 1 — corner states (gpscalar)
# ---------------------------------------------------------------------------

EXAMPLE1 = {
    "grid_size": 600,
    "x_max": 60.0,
    "effective_mass": 5.684e-4,
    "gamma_c": 0.005,
    "gamma_r": 0.0,
    "R": 0.0,
    "g_c": 2e-6,
    "g_r": 0.0,
    "t_step": 0.006,
    "tmax": 2000.0,
    "pump_amplitude": 5.6856e-6,
    "pump_frequency": -5.68828730684262,
    "hbar": 6.582119569e-4,
}
EXAMPLE1["dx"] = EXAMPLE1["x_max"] / EXAMPLE1["grid_size"]


def example_1_config(base, corner_col: int, corner_row: int, *,
                     radius: int = 20, history_every_ps: float = 10.0) -> px.RunConfig:
    """Corner-state run with native ``--matrixStats``/``--trackPoint``/``--fft``/history.

    *corner_col*/*corner_row* are the grid indices of the tracked corner pillar;
    the history zone is a ``2*radius`` square around it.
    """
    c = EXAMPLE1
    base = Path(base)
    system = [
        "gpscalar",
        "gamma_c", c["gamma_c"], "gamma_r", c["gamma_r"],
        "g_c", c["g_c"], "g_r", c["g_r"], "R", c["R"],
        "m_eff", c["effective_mass"], "h_bar_s", c["hbar"],
    ]
    envelope = [
        # Resonant pump started at t=0 as a complex oscillator (legacy form).
        ["pulse", c["pump_amplitude"], "add", 1e12, 1e12, 0, 0, "plus", 1, 0,
         "gauss+noDivide", "time", "iexp", 0, 1e12, c["pump_frequency"]],
        ["potential", "load", str(base / "potential.txt"), 1, "add", "plus"],
        # A mask for the solver's own k-space output (--fft below).
        ["fft_mask", 1.0, "add", 0.2, 0.2, 0, 0, "both", 1, "none",
         "gauss+noDivide+local"],
    ]
    return px.RunConfig(
        system=system,
        N=[c["grid_size"], c["grid_size"]],
        L=[c["x_max"], c["x_max"]],
        tmax=c["tmax"],
        tstep=c["t_step"],
        init=[0.1, "random"],
        output={"keys": ["psi", "psi_fft", "scalar"],
                "history": {"every": history_every_ps, "unit": "ps"}},
        fft={"every": 1, "unit": "it"},
        stats=[{"matrix": "psi", "tag": "norm", "every": 1}],
        points=[{"matrix": "psi", "col": corner_col, "row": corner_row,
                 "tag": "corner", "fft": True, "window": 2048, "comp": "abs"}],
        history=["zone", corner_col - radius, corner_col + radius,
                 corner_row - radius, corner_row + radius, "interval", 1],
        envelope=envelope,
        project="config+state",
        workspace=str(base / "results"),
    )


# ---------------------------------------------------------------------------
# example 2 — exceptional points (gpscalar)
# ---------------------------------------------------------------------------

EXAMPLE2 = {
    "grid_size": 200,
    "x_max": 20.0,
    "effective_mass": 0.5 * 5.864e-4,
    "gamma_c": 0.16,
    "gamma_r": 1.5 * 0.16,
    "R": 0.01,
    "g_c": 6e-6,
    "g_r": 2 * 6e-6,
    "t_end": 3000.0,
    "t_step": 0.02,
    "sample_after": 1999.99,
    "window_percent": 0.5,
    "sampling_rate": 0.5,
    "history_step": 5.0,
    "cut_window": 4096,
    "hbar": 6.582119569e-4,
    "spacing": 4.0,
    "pump1_w": 1.0,
    "pump2_amp": 12.0,
    "pump2_w": 1.0,
}
_c2 = EXAMPLE2
_c2["dx"] = _c2["x_max"] / _c2["grid_size"]
_c2["cut_row"] = _c2["grid_size"] // 2
_c2["window_start"] = int(_c2["grid_size"] / 2 - _c2["grid_size"] / 2 * _c2["window_percent"])
_c2["window_width"] = int(_c2["grid_size"] * _c2["window_percent"])


def example_2_pump_map(pump1_amp: float) -> tuple[np.ndarray, np.ndarray]:
    """The two-well pump (first well amplitude *pump1_amp*) and the potential."""
    c = EXAMPLE2
    x = np.linspace(-c["x_max"] / 2, c["x_max"] / 2, c["grid_size"], endpoint=False)
    y = x
    X, Y = np.meshgrid(x, y)
    spacing = c["spacing"]
    pump = (pump1_amp * np.exp(-np.sqrt((X + spacing / 2) ** 2 + Y ** 2) / c["pump1_w"] ** 2)
            + c["pump2_amp"] * np.exp(-np.sqrt((X - spacing / 2) ** 2 + Y ** 2) / c["pump2_w"] ** 2))
    potential = (-2e-3 * np.exp(-(((X + spacing / 2) ** 2 + Y ** 2) / 1.5 ** 2) ** 2)
                 - 2.2e-3 * np.exp(-(((X - spacing / 2) ** 2 + Y ** 2) / 1.5 ** 2) ** 2))
    return pump, potential


def example_2_config(base, *, pump_file=None, history: bool = False,
                     tmax: float | None = None, project: str | None = "config-only") -> px.RunConfig:
    """The EP reference run: native ``--trackCut ... tfft`` + ``--historyMatrix``."""
    c = EXAMPLE2
    base = Path(base)
    if pump_file is None:
        pump_file = base / "pump_plus.txt"
    system = [
        "gpscalar",
        "gamma_c", c["gamma_c"], "gamma_r", c["gamma_r"],
        "g_c", c["g_c"], "g_r", c["g_r"], "R", c["R"],
        "m_eff", c["effective_mass"], "h_bar_s", c["hbar"],
    ]
    envelope = [
        ["pump", "load", str(pump_file), 1, "add", "both"],
        ["initial_state", "load", str(pump_file), 1, "add", "both"],
        ["initial_reservoir", "load", str(pump_file), 1, "add", "both"],
        ["potential", "load", str(base / "potential_plus.txt"), 1, "add", "both"],
        ["fft_mask", 1.0, "add", 0.2, 0.2, 0, 0, "both", 10, "none",
         "gauss+local+noDivide"],
    ]
    output = {"keys": ["psi", "scalar"],
              "every": c["sampling_rate"], "unit": "ps",
              "cuts": {"every": c["sampling_rate"], "unit": "ps"},
              "history": {"every": c["history_step"], "unit": "ps"}}
    cfg = px.RunConfig(
        system=system,
        N=[c["grid_size"], c["grid_size"]],
        L=[c["x_max"], c["x_max"]],
        tmax=c["t_end"] if tmax is None else tmax,
        tstep=c["t_step"],
        boundary=["periodic", "periodic"],
        output=output,
        fft={"every": 1, "unit": "it"},
        init=[1e-7, "random"],
        # Native temporal FFT of one cut (replaces the old np.fft code path).
        cuts=[{"matrix": "psi", "axis": "y", "index": c["cut_row"],
               "tag": "wave", "tfft": True, "window": c["cut_window"],
               "comp": "re"}],
        envelope=envelope,
        workspace=str(base / "results"),
        project=project,
    )
    if history:
        # History frames (animation / cost) start once the EP settles.
        cfg.history = ["zone", c["window_start"], c["window_start"] + c["window_width"],
                       c["window_start"], c["window_start"] + c["window_width"],
                       "interval", 1, "time", c["sample_after"]]
    return cfg


def example_2_scan_configs(base, pump_amps, *, history: bool = False):
    """One config per first-well amplitude, each loading its own pump map.

    Returns ``(configs, tags)`` ready for :func:`pyphoenix.run_many`. The pump
    files (``pump_<i>.txt``) must be written by the caller; this keeps the scan
    resumable (the load path is part of the config hash).
    """
    base = Path(base)
    configs, tags = [], []
    for amp in np.asarray(pump_amps, dtype=float):
        pump_file = base / ("pump_%.4f.txt" % amp)
        configs.append(example_2_config(base, pump_file=pump_file, history=history))
        tags.append({"pump_amp": float(amp)})
    return configs, tags


# ---------------------------------------------------------------------------
# example 3 — localized vortices (gptetm)
# ---------------------------------------------------------------------------

EXAMPLE3 = {
    "grid_size": 500,
    "x_max": 200.0,
    "effective_mass": 5.6856e-4,
    "gamma_c": 0.15,
    "gamma_r": 1.5 * 0.15,
    "R": 0.01,
    "g_c": 3e-6,
    "g_r": 2 * 3e-6,
    "delta_LT": 0.000025,
    "g_pm": 0.2 * 3e-6,
    "pump_amp": 100.0,
    "tmax": 500.0,
    "hbar": 6.582119569e-4,
}
_c3 = EXAMPLE3
_c3["dx"] = _c3["x_max"] / _c3["grid_size"]

# (m_plus, m_minus, pump_sigma) of the published charge lattice.
EXAMPLE3_SETTINGS = [
    (-4, 0, 12), (-3, 1, 10), (-2, 2, 8), (-1, 3, 10), (0, 4, 12),
    (-3, 0, 10), (-2, 1, 8), (-1, 2, 8), (0, 3, 10),
    (-3, -1, 10), (-2, 0, 8), (-1, 1, 4.5), (0, 2, 8), (1, 3, 10),
    (-2, -1, 8), (-1, 0, 4.5), (0, 1, 4.5), (1, 2, 8),
    (-2, -2, 8), (-1, -1, 4.5), (0, 0, 4.5), (1, 1, 4.5), (2, 2, 8),
    (-1, -2, 8), (0, -1, 4.5), (1, 0, 4.5), (2, 1, 8),
    (-1, -3, 10), (0, -2, 8), (1, -1, 4.5), (2, 0, 8), (3, 1, 10),
    (0, -3, 10), (1, -2, 8), (2, -1, 8), (3, 0, 10),
    (0, -4, 12), (1, -3, 10), (2, -2, 8), (3, -1, 10), (4, 0, 12),
]


def example_3_config(base, m_plus: int, m_minus: int, pump_sigma: float,
                     *, tmax: float | None = None, project: str | None = "config-only") -> px.RunConfig:
    """One twin-component vortex run with native ``--fft``/``--matrixStats``/``--trackPoint``."""
    c = EXAMPLE3
    if tmax is None:
        tmax = c["tmax"]
    system = [
        "gptetm",
        "gamma_c", c["gamma_c"], "gamma_r", c["gamma_r"],
        "g_c", c["g_c"], "g_r", c["g_r"], "R", c["R"],
        "delta_LT", c["delta_LT"], "g_pm", c["g_pm"],
        "m_eff", c["effective_mass"], "h_bar_s", c["hbar"],
    ]
    envelope = [
        ["initial_state", 1, "add", pump_sigma, pump_sigma, 0, 0, "plus", 1,
         int(m_plus), "gauss+noDivide+ring"],
        ["initial_state", 1, "add", pump_sigma, pump_sigma, 0, 0, "minus", 1,
         int(m_minus), "gauss+noDivide+ring"],
        ["pump_plus+pump_minus", c["pump_amp"], "add", pump_sigma, pump_sigma, 0, 0, "both", 1,
         "none", "gauss+noDivide+ring"],
    ]
    return px.RunConfig(
        system=system,
        N=[c["grid_size"], c["grid_size"]],
        L=[c["x_max"], c["x_max"]],
        tmax=tmax,
        boundary=["zero", "zero"],
        # Coarse cadences: only the final state / k-space is needed.
        output={"keys": ["psi_plus", "psi_minus", "psi_plus_fft", "psi_minus_fft"],
                "every": 50, "unit": "ps"},
        fft={"every": 5, "unit": "ps"},
        init=[1e-7, "random"],
        stats=[{"matrix": "psi_plus", "tag": "mode", "every": 1}],
        points=[{"matrix": "psi_plus", "col": c["grid_size"] // 2,
                 "row": c["grid_size"] // 2, "tag": "core", "comp": "abs2"}],
        envelope=envelope,
        workspace=str(base / "results"),
        project=project,
        threads=2,
    )


def example_3_configs(base, settings=None, *, tmax=None):
    """``(configs, tags)`` for the full symmetry grid, one run per setting."""
    settings = EXAMPLE3_SETTINGS if settings is None else settings
    base = Path(base)
    configs, tags = [], []
    for m_plus, m_minus, pump_sigma in settings:
        configs.append(example_3_config(base, m_plus, m_minus,
                                        pump_sigma / np.sqrt(2.0), tmax=tmax))
        tags.append({"m_plus": int(m_plus), "m_minus": int(m_minus),
                     "pump_sigma": float(pump_sigma)})
    return configs, tags


# ---------------------------------------------------------------------------
# example 4 — quantum Monte Carlo / TWA (gpscalar)
# ---------------------------------------------------------------------------

EXAMPLE4 = {
    "grid_size": 256,
    "x_max": 230.4,
    "effective_mass": 5.6856e-4,
    "gamma_c": 0.2,
    "gamma_r": 1.5 * 0.2,
    "R": 0.015,
    "g_c": 6e-6,
    "g_r": 2 * 6e-6,
    "t_step": 0.04,
    "tmax": 2000.0,
    "pump_power": 2,
    "stochastic_amplitude": 1.0,
    "hbar": 6.582119569e-4,
}
_c4 = EXAMPLE4
_c4["pump_amp_factor"] = _c4["gamma_c"] * _c4["gamma_r"] / _c4["R"]
_c4["pump_sigma"] = 65.0 * np.sqrt(0.5)
_c4["dx"] = _c4["x_max"] / _c4["grid_size"]

EXAMPLE4_PUMP_AMPS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
                     6.5, 7.0, 7.5, 8.0]
EXAMPLE4_MC_RUNS = 5


def example_4_config(base, pump_amp: float, seed: int, *,
                     tmax: float | None = None) -> px.RunConfig:
    """One stochastic gpscalar sample with native ``--fft`` + ``--matrixStats``."""
    c = EXAMPLE4
    if tmax is None:
        tmax = c["tmax"]
    system = [
        "gpscalar",
        "gamma_c", c["gamma_c"], "gamma_r", c["gamma_r"],
        "g_c", c["g_c"], "g_r", c["g_r"], "R", c["R"],
        "m_eff", c["effective_mass"], "h_bar_s", c["hbar"],
        "stochastic_amplitude", c["stochastic_amplitude"],
    ]
    return px.RunConfig(
        system=system,
        N=[c["grid_size"], c["grid_size"]],
        L=[c["x_max"], c["x_max"]],
        tmax=tmax,
        tstep=c["t_step"],
        boundary=["periodic", "periodic"],
        # Lean output: the final matrices only, no history track (D-PY-10).
        output={"keys": ["psi", "psi_fft"], "history": None, "gui": None},
        fft={"every": 5, "unit": "ps"},
        init=[1e-7, "random"],
        seed=int(seed),
        rng_engine="philox",
        stats=[{"matrix": "psi", "tag": "excitation", "every": 2}],
        envelope=[
            ["pump", pump_amp * c["pump_amp_factor"], "add",
             c["pump_sigma"], c["pump_sigma"], 0, 0, "plus", c["pump_power"],
             "none", "gauss+noDivide"],
        ],
        workspace=str(base / "results"),
        threads=2,
    )


def example_4_grid(base, pump_amps=None, mc_runs: int = EXAMPLE4_MC_RUNS, *,
                   tmax=None):
    """``(configs, tags)`` for the full ``pump_amp × Monte-Carlo`` campaign."""
    pump_amps = EXAMPLE4_PUMP_AMPS if pump_amps is None else pump_amps
    base = Path(base)
    configs, tags = [], []
    for amp in pump_amps:
        for mc in range(mc_runs):
            configs.append(example_4_config(base, float(amp), seed=mc, tmax=tmax))
            tags.append({"pump_amp": float(amp), "mc_seed": int(mc)})
    return configs, tags


# ---------------------------------------------------------------------------
# example 5 — linear response (gptetm)
# ---------------------------------------------------------------------------

EXAMPLE5 = {
    "N": 200,
    "dxy": 0.1,
    "tmax": 250.1,
    "dt": 0.001,
    "hbar": 6.582119569e-1,        # meV·ps
    "meff": 5.684e-1,              # meV·ps²/µm²
    "R": 0.01,
    "delta_LT": 0.1,
    "omega": 0.025132741228718,
    "E0": 5e-6,
    "p_xw": 1.0,
    "p_tw": 0.5,
    "t0": 50.0,
}
_c5 = EXAMPLE5
_c5["L"] = _c5["N"] * _c5["dxy"]
_c5["gamma_c"] = 0.4 / _c5["hbar"]
_c5["gamma_r"] = 1.5 * _c5["gamma_c"]
_c5["gamma_plus_target"] = -0.2 / _c5["hbar"]
_c5["p0"] = _c5["gamma_r"] * (_c5["gamma_c"] + _c5["gamma_plus_target"]) / _c5["R"]
_c5["fft_sample_rate"] = _c5["dt"] * 100.0


def example_5_config(base, polarization: str, *, matrix_output: str = "npy") -> px.RunConfig:
    """One probe run of the linear-response notebook (``polarization`` plus/minus).

    CW pump on the plus component establishes the loss asymmetry; a weak
    Gaussian+iexp probe pulse of the chosen circular polarization is the drive.
    """
    c = EXAMPLE5
    base = Path(base)
    pol = str(polarization)
    # The plus probe is driven with an imaginary amplitude (a 90° phase), as in
    # the reference MATLAB script. The DSL spells that as the `complex` +
    # `add` behaviour flags rather than a literal "…i" amplitude.
    probe_behavior = "add+complex" if pol == "plus" else "add"
    system = [
        "gptetm",
        "gamma_c", c["gamma_c"], "gamma_r", c["gamma_r"], "R", c["R"],
        "g_c", 0.0, "g_r", 0.0,
        "m_eff", c["meff"], "h_bar_s", c["hbar"],
        "delta_LT", c["delta_LT"], "g_pm", 0.0,
    ]
    envelope = [
        ["pump_plus", c["p0"], "add", 1e12, 1e12, 0, 0, "plus", 1, "none",
         "gauss+noDivide"],
        ["pulse_" + pol, c["E0"], probe_behavior, c["p_xw"], c["p_xw"], 0, 0, pol, 1, 0,
         "gauss+noDivide", "time", "iexp", c["t0"], c["p_tw"], c["omega"]],
        ["fft_mask_plus+fft_mask_minus", 1.0, "add", 0.2, 0.2, 0, 0, "both", 6, "none",
         "gauss+noDivide+local"],
    ]
    return px.RunConfig(
        system=system,
        N=[c["N"], c["N"]],
        L=[c["L"], c["L"]],
        boundary=["periodic", "periodic"],
        tmax=c["tmax"],
        tstep=c["dt"],
        # The `fft_mask` envelope is a spectral filter applied to the state every
        # `--fft` cadence (not just an output toggle): `applyFFTFilter` runs at
        # this rate. The MATLAB reference used `--fftEvery dt` (once per step);
        # without `--fft` the mask is disabled and the physics differ.
        fft={"every": c["dt"], "unit": "ps"},
        # gptetm has no `pulse` matrix: the drive lives on `pulse_plus`/`pulse_minus`
        # (selected by exact matrix name; the notebook reads the matching one).
        output={"keys": ["psi_plus", "psi_minus", "pulse_" + pol, "scalar"],
                "history": {"every": c["fft_sample_rate"], "unit": "ps"}},
        init=[0, 1],
        # Native instrumentation: the time-resolved cut + the pump statistics.
        cuts=[{"matrix": "psi_plus", "axis": "y", "index": c["N"] // 2,
               "tag": "probe", "sfft": True, "tfft": True, "window": 256,
               "comp": "abs"}],
        stats=[{"matrix": "psi_plus", "tag": "left", "every": 2}],
        history=["zone", 0, c["N"], c["N"] // 2, c["N"] // 2 + 1, "interval", 1],
        envelope=envelope,
        extra=["--outputFileType", matrix_output],
        # Keep a small config-only archive instead of the implicit full dump.
        project="config-only",
        workspace=str(base / ("results_" + pol)),
    )
