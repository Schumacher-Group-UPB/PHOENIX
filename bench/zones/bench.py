"""Wall-time benchmark of the refinement-zone superstep (B1).

Runs PHOENIX headless with argument lists (no shell globbing), parses the solver's
"Total Runtime" line and reports the median of several repetitions after one discarded
warm-up run per configuration (the warm-up fills the JIT cache).

Usage: python bench.py --exe bin/PHOENIX_GUI.exe --work <scratch dir> [--reps 3] [--cases a_zones a_none ...] [--list]
Output: one JSON line per configuration on stdout and a table on stderr.
"""
import argparse
import json
import pathlib
import re
import statistics
import subprocess
import sys

SYSTEM = ["--system", "gpscalar", "gamma_c", "0.15", "gamma_r", "0.225", "g_c", "3e-06", "g_r", "6e-06", "R", "0.01",
          "m_eff", "0.00056856", "h_bar_s", "0.00065821195", "stochastic_amplitude", "0"]
PUMP = ["--envelope", "pump", "30", "add", "width", "30", "30", "pos", "0", "0", "exponent", "4", "type", "lattice",
        "time", "constant", "t0", "0", "sigma", "1", "freq", "0",
        "--envelope", "pump", "1", "multiply", "width", "50", "50", "pos", "0", "0", "exponent", "8", "type", "sech",
        "time", "constant", "t0", "0", "sigma", "1", "freq", "0"]
PULSE = ["--envelope", "pulse", "0.01", "add", "width", "5", "5", "pos", "0", "0", "charge", "1", "exponent", "2",
         "type", "gauss", "momenta", "0", "0", "time", "iexp", "500", "1e5", "0.1"]
RANDOM = ["--seed", "176515283", "--initRandom", "1", "176515283"]
ZONES_A = ["--zone", "x2", "pos", "0", "0", "width", "40", "40", "--zone", "x4", "pos", "0", "0", "width", "10", "10"]
VORTEX = ["--envelope", "pulse", "0.02", "add", "width", "2", "2", "pos", "0", "0", "charge", "1", "exponent", "2",
          "type", "gauss", "momenta", "0", "0", "time", "constant", "t0", "0", "sigma", "1", "freq", "0"]
VORTEX_T = VORTEX[:-8] + ["time", "iexp", "500", "1e5", "0.1"]


def grid(n, length="100"):
    return ["--N", str(n), str(n), "--L", length, length, "--boundary", "zero"]


def case_args(name):
    """Return the runstring tail (without exe, -headless, --time, --path) of a named case."""
    base = grid(400) + SYSTEM + RANDOM
    table = {
        "a_zones": base + PUMP + ZONES_A,
        "a_none": base + PUMP,
        "a_uniform": grid(1600) + SYSTEM + RANDOM + PUMP,
        "b_zones": base + PUMP + PULSE + ZONES_A,
        "b_none": base + PUMP + PULSE,
        "b_uniform": grid(1600) + SYSTEM + RANDOM + PUMP + PULSE,
        "c_zones": grid(128, "40") + SYSTEM + RANDOM + VORTEX + ["--zone", "auto", "x8"],
        "c_none": grid(128, "40") + SYSTEM + RANDOM + VORTEX,
        "c_uniform": grid(1024, "40") + SYSTEM + RANDOM + VORTEX,
        "ct_zones": grid(128, "40") + SYSTEM + RANDOM + VORTEX_T + ["--zone", "auto", "x8"],
    }
    return table[name]


def run_once(exe, work, args, extra, solver, time_ps):
    """One headless run; returns (mus_per_iteration, steps, dt) parsed from the solver output."""
    out = pathlib.Path(work) / "run"
    cmd = [str(exe), "-headless", "--jit", "cache", str(pathlib.Path(work) / "jit"), "--path", str(out),
           "--time", f"{time_ps}ps", "--cli", "mute", "--process", "output", "not", "*"]
    cmd += args + ["--solver"] + solver + extra
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = r.stdout + r.stderr
    m = re.search(r"Total Runtime: ([\d.e+-]+) s --> ([\d.e+-]+) ms/ps --> ([\d.e+-]+) ps/s --> ([\d.e+-]+) mus/it", text)
    if not m:
        raise RuntimeError("no runtime line; tail:\n" + text[-1500:])
    t_end = float(re.search(r"Calculated until t = ([\d.e+-]+)", text).group(1))
    dt = float(re.search(r"Fixed timestep used: ([\d.e+-]+)", text).group(1))
    b1 = re.search(r"B1 per iter us: (.*)", text)
    run_once.b1 = b1.group(1) if b1 else None
    run_once.uploads = [l for l in text.splitlines() if l.startswith("B1 upload")]
    return float(m.group(4)), float(m.group(2)), round(t_end / dt), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--time", type=float, default=30.0, help="simulated ps per run")
    ap.add_argument("--cases", nargs="+", default=["a_zones"])
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--solver", default="RK4 fused", help="scheme and mode, e.g. 'RK4 sequential'")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--threads", default="8")
    ap.add_argument("--nobake", action="store_true")
    ap.add_argument("--solver-extra", default="", help="words appended to --solver, e.g. 'nobatch'")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pathlib.Path(a.work, "jit").mkdir(parents=True, exist_ok=True)
    solver = a.solver.split() + a.solver_extra.split()
    extra = ["--backend", a.backend, "--precision", a.precision, "--threads", a.threads] + ([] if a.nobake else ["-bake"])
    for case in a.cases:
        vals = []
        for i in range(a.reps + 1):
            mus, ms_ps, steps, dt = run_once(a.exe, a.work, case_args(case), extra, solver, a.time)
            if i > 0:
                vals.append(mus)
        res = dict(case=case, tag=a.tag, backend=a.backend, solver=a.solver + " " + a.solver_extra, precision=a.precision,
                   bake=not a.nobake, threads=a.threads, dt=dt, steps=steps, mus_it_median=statistics.median(vals),
                   host_timing=run_once.b1, mus_it_all=vals, ms_per_ps=statistics.median(vals) * 1e-3 / dt)
        print(json.dumps(res), flush=True)
        print(f"{case:10s} {a.backend:6s} {a.solver:16s} {a.precision} {a.tag:10s} {res['mus_it_median']:9.1f} mus/it  "
              f"{res['ms_per_ps']:8.2f} ms/ps  dt={dt:.5f} steps={steps}", file=sys.stderr)


if __name__ == "__main__":
    main()
