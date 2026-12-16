"""B3: vortices from pulse envelopes with refinement zones against uniform base and uniform fine runs.

Scenarios (gpscalar, periodic base 128 x 128, L = 40 um, RK4 fused, homogeneous pumped condensate started from its exact
fixed point, constant pulse envelopes with a phase winding):
  S1  one vortex (charge +1) at the origin
  S2  two vortices (+1 at x = -8 um, -1 at x = +8 um), so `--zone auto` builds two zone stacks
  S1c as S1 with an under-resolved 64 x 64 base (dx0 = 0.63 um, about a third of the healing length)
Configurations per scenario: `base` (no zones), `x2` / `x4` / `x8` (`--zone auto x<f>`), `fine2` / `fine4` / `fine8` (uniform grid
with the node spacing dx0 / f and dt0 / f^2).  The fine grids are node-aligned with the zone level cells: for a periodic base with
dx0 = L / (N - 1) a uniform grid of N f nodes with the same period needs L_f = dx0 (N f - 1) / f, and then fine cell g sits at
the same position as level-l cell g of a zone (see okf/architecture/refinement-zones.md, "Coordinates").

Commands (all runs are headless; raw output goes to --work, small results to results/):
  python b3.py acc     [--precision fp64]   accuracy runs: dumps of psi at the snapshot times (uniform runs: one run with `at` dumps,
                                            zone runs: one run per time so the final dump contains the level atlases)
  python b3.py timing  [--precision fp64|fp32] [--rounds 3]   interleaved timing runs without output, medians written to results/
  python b3.py analyze                      metrics, tables (results/*.json, results/tables.md) and figures (figs/*.png)
"""
import argparse
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EXE = str(HERE.parents[2] / "bin" / "PHOENIX_GUI.exe")
SCRATCH = pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_b3"
RESULTS = HERE / "results"

L0 = 40.0
N0 = 128
DX0 = L0 / (N0 - 1)
PERIOD = N0 * DX0
BASE_N = {"S1": 128, "S2": 128, "S1c": 64}


def use_scenario(scenario):
    """Set the module-level base grid constants N0, DX0 and PERIOD for @p scenario (S1c uses a coarser 64 x 64 base)."""
    global N0, DX0, PERIOD
    N0 = BASE_N[scenario]
    DX0 = L0 / (N0 - 1)
    PERIOD = N0 * DX0

DT0 = 0.04
T_MAX = 20.0
TIMES = [2.0, 4.0, 8.0, 12.0, 16.0, 20.0]
TRAJ_TIMES = [float(t) for t in range(1, 21)]
FACTORS = [2, 4, 8]
PUMP = 10.0
N_RES = 0.15 / 0.01 * 1.0
PSI0 = math.sqrt(PUMP / 0.15 - 0.225 / 0.01)
PULSE_AMP = 0.004
SCENARIOS = {"S1": [(0.0, 0.0, 1)], "S2": [(-8.0, 0.0, 1), (8.0, 0.0, -1)], "S1c": [(0.0, 0.0, 1)]}
SOLVER_EXTRA = []
SYSTEM = ["--system", "gpscalar", "gamma_c", "0.15", "gamma_r", "0.225", "g_c", "3e-06", "g_r", "6e-06", "R", "0.01",
          "m_eff", "0.00056856", "h_bar_s", "0.00065821195", "stochastic_amplitude", "0"]


def flat(slot, amp):
    """A practically homogeneous Gaussian envelope (width 1e5 um) for @p slot."""
    return ["--envelope", slot, repr(amp), "add", "width", "100000", "100000"]


def config_args(scenario, config, boundary="periodic"):
    """Runstring pieces (grid, system, envelopes, step, zones) of one configuration; @p config is base, x<f>, fine<f>, or x<f>_m<cells> (`auto` with `min <cells>`: finest zone at least that many base cells wide).

    Returns (args, n, dt) with the grid size n and the fixed step dt.
    """
    tok = config.split("_")[0]
    f = int(re.sub(r"\D", "", tok) or 1)
    use_scenario(scenario)
    n = N0 * (f if config.startswith("fine") else 1)
    dt = DT0 / (f * f if config.startswith("fine") else 1)
    length = L0 if n == N0 else DX0 * (n - 1) / f
    env = flat("pump", PUMP) + flat("initial_state", PSI0) + flat("initial_reservoir", N_RES)
    for x, y, charge in SCENARIOS[scenario]:
        env += ["--envelope", "pulse", repr(PULSE_AMP), "add", "width", "2", "2", "pos", repr(x), repr(y), "charge", str(charge),
                "exponent", "2", "type", "gauss", "momenta", "0", "0", "time", "constant", "t0", "0", "sigma", "1", "freq", "0"]
    args = ["--N", str(n), str(n), "--L", repr(length), repr(length), "--boundary", boundary] + SYSTEM + env
    if config.startswith("x"):
        args += ["--zone", "auto", tok] + (["min", config.split("_m")[1]] if "_m" in config else [])
    return args, n, dt


def run(scenario, config, precision, tmax, out, dumps="final", boundary="periodic", extra=()):
    """One headless run; returns dict(wall, runtime, mus_it, t_end, dir).

    @p dumps is `final` (psi and level atlases at the end), `none`, or a list of times written with `at` (psi only).
    The solver ends on the first step whose time reaches the requested time and the accumulated time of a fixed step can fall just short of
    a multiple of dt, which costs one extra step (a whole base step = 0.04 ps = 1 % of the phase rotation of the condensate).  The end time
    is therefore requested half a step early and each `at` time a fifth of a step early, so every run lands exactly on the nominal times.
    """
    args, _, dt = config_args(scenario, config, boundary)
    out = pathlib.Path(out)
    if out.exists():
        for p in out.iterdir():
            p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [EXE, "-headless", "--jit", "cache", str(SCRATCH / "jit"), "--path", str(out), "--time", repr(tmax - dt / 2), "step", repr(dt),
           "--solver", "RK4", "fused"] + SOLVER_EXTRA + ["--backend", "cuda", "--precision", precision, "--cli", "mute", "-bake",
           "--process", "output", "not", "*"]
    if dumps == "final":
        cmd += ["--process", "output", "final", "psi", "type", "npy"]
    elif dumps != "none":
        cmd += ["--process", "output", "at"] + [f"{t - dt / 5:.9f}ps" for t in dumps] + ["psi", "type", "npy"]
    cmd += args + list(extra)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.perf_counter() - t0
    text = r.stdout + r.stderr
    m = re.search(r"Total Runtime: ([\d.e+-]+) s --> ([\d.e+-]+) ms/ps --> ([\d.e+-]+) ps/s --> ([\d.e+-]+) mus/it", text)
    if not m:
        raise RuntimeError(f"{scenario} {config}: no runtime line\n" + text[-1500:])
    t_end = float(re.search(r"Calculated until t = ([\d.e+-]+)", text).group(1))
    return dict(wall=wall, runtime=float(m.group(1)), mus_it=float(m.group(4)), t_end=t_end, dt=dt, dir=str(out),
                zones=[l.strip(" |") for l in text.splitlines() if "Level" in l and "zone" in l.lower()][:6])


def snapshot_files(d):
    """Dict time -> path of the `psi_at_<t>.npy` dumps of a run directory."""
    out = {}
    for p in pathlib.Path(d).glob("psi_at_*.npy"):
        out[float(p.stem.split("_at_")[1])] = p
    return out


def acc_runs(precision, scenarios, configs):
    """Accuracy runs; results (run metadata) are written to results/acc_<precision>.json."""
    path = RESULTS / f"acc_{precision}.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for sc in scenarios:
        for cfg in configs:
            key = f"{sc}_{cfg}"
            if cfg.startswith("x"):
                meta[key] = {}
                for t in TIMES:
                    meta[key][f"final_{t:g}"] = run(sc, cfg, precision, t, SCRATCH / "acc" / precision / f"{key}_T{t:g}", "final")
                meta[key]["traj"] = run(sc, cfg, precision, T_MAX, SCRATCH / "acc" / precision / f"{key}_traj", TRAJ_TIMES)
            else:
                meta[key] = run(sc, cfg, precision, T_MAX, SCRATCH / "acc" / precision / key, TRAJ_TIMES)
            print(key, "done", flush=True)
            RESULTS.mkdir(exist_ok=True)
            (RESULTS / f"acc_{precision}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def timing_runs(precision, scenarios, configs, rounds, boundary="periodic", tag="", warmup=True):
    """Interleaved timing: an optional warm-up round of 2 ps (fills the JIT cache), then @p rounds rounds to t_max over all
    configurations without file output."""
    if warmup:
        for sc in scenarios:
            for cfg in configs:
                run(sc, cfg, precision, 2.0, SCRATCH / "timing" / f"{sc}_{cfg}", "none", boundary)
    keys = [(sc, cfg) for sc in scenarios for cfg in configs]
    samples = {k: [] for k in keys}
    for rnd in range(rounds):
        for sc, cfg in keys:
            r = run(sc, cfg, precision, T_MAX, SCRATCH / "timing" / f"{sc}_{cfg}", "none", boundary)
            samples[(sc, cfg)].append(r)
            print(rnd, sc, cfg, f"{r['runtime']:.2f}s", f"{r['mus_it']:.0f} mus/it", f"wall {r['wall']:.1f}", flush=True)
    res = {}
    for (sc, cfg), v in samples.items():
        steps = round(T_MAX / v[0]["dt"])
        res[f"{sc}{'z' if boundary == 'zero' else ''}{'n' if SOLVER_EXTRA else ''}_{cfg}"] = dict(runtime_all=[x["runtime"] for x in v], wall_all=[x["wall"] for x in v], t_end=[x["t_end"] for x in v],
                                  runtime_median=statistics.median(x["runtime"] for x in v), wall_median=statistics.median(x["wall"] for x in v),
                                  base_steps=round(T_MAX / DT0), solver_steps=steps, dt=v[0]["dt"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"timing_{precision}{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    global SCRATCH, EXE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["acc", "timing", "analyze"])
    ap.add_argument("--precision", default="fp64")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--scenarios", nargs="+", default=["S1", "S2"])
    ap.add_argument("--configs", nargs="+", default=["base", "x2", "x4", "x8", "fine2", "fine4", "fine8"])
    ap.add_argument("--boundary", default="periodic")
    ap.add_argument("--tag", default="")
    ap.add_argument("--work", default=str(SCRATCH), help="scratch directory for the raw run output and the JIT cache")
    ap.add_argument("--exe", default=EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--solver-extra", nargs="*", default=[], help="words appended to --solver (e.g. nobatch)")
    a = ap.parse_args()
    SCRATCH, EXE = pathlib.Path(a.work), a.exe
    (SCRATCH / "jit").mkdir(parents=True, exist_ok=True)
    SOLVER_EXTRA[:] = a.solver_extra
    if a.cmd == "acc":
        acc_runs(a.precision, a.scenarios, a.configs)
    elif a.cmd == "timing":
        timing_runs(a.precision, a.scenarios, a.configs, a.rounds, a.boundary, a.tag, not a.no_warmup)
    else:
        import b3_analysis
        b3_analysis.analyze()


if __name__ == "__main__":
    main()
