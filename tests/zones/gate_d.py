"""Gate D of refinement phase 3a: accuracy of a vortex with nested zones against a uniform run at the finest resolution.

Run:  python gate_d.py [--exe <PHOENIX exe>] [--backend cuda] [--levels 1 2]

nlse2d, g = 1, periodic base N0 = 64, dx0 = 0.5, T = 2, RK4 fp64. The vortex (x + i y) exp(-r^2/4) around (0.37, -0.21) is an `initial_state` formula envelope that
PHOENIX evaluates on the base nodes only; the zone cores are interpolated from it. The uniform reference has
N0 * 2^l cells with dx = dx0 / 2^l and the length (N - 1) dx, so its nodes sit on the child cell centres, and
runs dt0 / 4^l with 4^l times the steps. Errors are relative L2 norms (as exp_d.py) against the reference
restricted (fourth order) to the level of the compared array.
"""
import argparse
import pathlib
import subprocess
import tempfile

import numpy as np

import coupling  # noqa: E402

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
N0, DX0, DT0, STEPS = 64, 0.5, 0.125, 16
GAUSS = "exp(-((x-0.37)^2+(y+0.21)^2)/4)"
ENV = ["--envelope", "initial_state", "1", "add", "expr", f"(x-0.37)*{GAUSS}",
       "--envelope", "initial_state", "1", "add+complex", "expr", f"(y+0.21)*{GAUSS}"]
ZONES = {1: [(1, 16, 16, 48, 48)], 2: [(1, 16, 16, 48, 48), (2, 24, 24, 40, 40)],
         3: [(1, 16, 16, 48, 48), (2, 24, 24, 40, 40), (3, 28, 28, 36, 36)]}


def run(exe, backend, n, dt, steps, zones, outdir):
    """One PHOENIX run on an n x n periodic grid with the node spacing dx0 * N0 / n; returns the outdir."""
    dx = DX0 * N0 / n
    length = dx * (n - 1)
    cmd = [str(exe), "-headless", "--system", "nlse2d", "g", "1", "--N", str(n), str(n), "--L", str(length), str(length),
           "--boundary", "periodic"] + ENV + ["--time", repr(steps * dt), "step", repr(dt), "--solver", "rk4", "fused",
           "--precision", "fp64", "--backend", backend, "--cli", "mute", "--process", "output", "not", "*",
           "--process", "output", "final", "psi", "type", "npy", "--path", str(outdir)]
    for l, x0, y0, x1, y1 in zones:
        cmd += ["--zone", f"x{2 ** l}", "cells", str(x0), str(y0), str(x1), str(y1)]
    outdir.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stdout[-2000:] + p.stderr[-2000:])
    return outdir


def restrict(f, levels):
    for _ in range(levels):
        f = coupling.restrict(f, "o4")
    return f


def rel(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.linalg.norm(a[m] - b[m]) / np.linalg.norm(b[m]))


def composite(outdir, l, zones):
    """Level-l core cells on the level lattice ([x, y], NaN elsewhere), from the atlas dump."""
    ring = 4 * 4 + 2
    n = N0 * 2 ** l
    out = np.full((n, n), np.nan, complex)
    atlas = np.load(outdir / f"level{l}_psi.npy")
    oy = 0
    for z in [z for z in zones if z[0] == l]:
        w, h = (z[3] - z[1]) * 2 ** l, (z[4] - z[2]) * 2 ** l
        core = atlas[oy + ring: oy + ring + h, ring: ring + w].T
        gx0, gy0 = z[1] * 2 ** l, z[2] * 2 ** l
        cur = out[gx0: gx0 + w, gy0: gy0 + h]
        out[gx0: gx0 + w, gy0: gy0 + h] = np.where(np.isnan(cur), core, cur)
        oy += h + 2 * ring
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--levels", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_gate_d"))
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    exe = pathlib.Path(args.exe)
    base0 = np.load(run(exe, args.backend, N0, DT0, STEPS, [], work / "nozone") / "psi.npy").T
    for nl in args.levels:
        nf = N0 * 2 ** nl
        ref = np.load(run(exe, args.backend, nf, DT0 / 4 ** nl, STEPS * 4 ** nl, [], work / f"uniform{nl}") / "psi.npy").T
        zones = ZONES[nl]
        d = run(exe, args.backend, N0, DT0, STEPS, zones, work / f"zones{nl}")
        base = np.load(d / "psi.npy").T
        print(f"x{2 ** nl}: no zones base err {rel(base0, restrict(ref, nl)):.2e} | zones: base composite {rel(base, restrict(ref, nl)):.2e}", end="")
        for l in range(1, nl + 1):
            print(f" | level{l} core {rel(composite(d, l, zones), restrict(ref, nl - l)):.2e}", end="")
        print()


if __name__ == "__main__":
    main()
