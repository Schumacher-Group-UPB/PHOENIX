"""Gate A of refinement phase 3a: PHOENIX zones against the NumPy reference (`multilevel.Hierarchy`).

Run:  python gate_a.py [--exe <PHOENIX exe>] [--backend cuda|vulkan] [--mode fused|sequential] [--case NAME ...]

nlse2d (dpsi/dt = i/(2m) lap psi - i g |psi|^2 psi, m = g = 1), periodic N x N base, fp64, RK4, 5cell. The base is
node-centred with dx0 = L/(N-1) and period N cells, so the reference runs on length N*dx0. The initial state is what
PHOENIX writes with `--process output initial psi`; arrays are transposed because the reference's first axis is x
(column) and PHOENIX's is the row. After K base steps the base composite and the core of every atlas block are
compared; the error is relative to the largest modulus of the reference array.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
from multilevel import Hierarchy, Phys, Zone  # noqa: E402

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
N = 96
DX0 = 0.5
LENGTH = (N - 1) * DX0
DT = 0.02
K = 20
G = 1.0

CASES = {
    "single_x2": [Zone(1, 30, 30, 60, 60)],
    "stack_x248": [Zone(1, 24, 24, 72, 72), Zone(2, 36, 36, 60, 60), Zone(3, 44, 44, 52, 52)],
    "overlap_x2_x4": [Zone(1, 10, 10, 60, 40), Zone(1, 40, 10, 90, 40), Zone(2, 38, 18, 62, 32)],
    "wrap_x2": [Zone(1, -12, 40, 20, 70)],
}


def runstring(zones):
    out = []
    for z in zones:
        out += ["--zone", f"x{2 ** z.level}", "cells", str(z.x0), str(z.y0), str(z.x1), str(z.y1)]
    return out


def phoenix_args(exe, zones, backend, mode, outdir, precision="fp64", name="psi"):
    """Command line of one run; the initial and the final state are written into @p outdir."""
    return [
        str(exe), "-headless", "--system", "nlse2d", "g", str(G), "--N", str(N), str(N), "--L", str(LENGTH), str(LENGTH),
        "--boundary", "periodic", "--initRandom", "1", "42", "--seed", "42",
        "--envelope", "initial_state", "1", "add", "width", "8", "8", "pos", "3", "-2",
        "--time", str(K * DT), "step", str(DT), "--solver", "rk4", mode, "--precision", precision, "--backend", backend,
        "--cli", "mute", "--process", "output", "not", "*", "--process", "output", "initial", name, "type", "npy",
        "--process", "output", "final", name, "type", "npy", "--path", str(outdir),
    ] + runstring(zones)


def run_phoenix(exe, zones, backend, mode, outdir, precision="fp64"):
    """Runs PHOENIX; returns the process output."""
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = phoenix_args(exe, zones, backend, mode, outdir, precision)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("PHOENIX failed:\n" + " ".join(cmd) + "\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
    return proc.stdout


def find_state(outdir, which):
    """The npy of the initial (`initial_psi.npy`) or final (`psi.npy`) state."""
    return outdir / ("initial_psi.npy" if which == "initial" else "psi.npy")


def read_blocks(outdir, level):
    """Atlas size, ring and blocks (zone, ox, oy, w, h) of a level from the debug dump."""
    meta, blocks = {}, []
    for line in (outdir / f"level{level}_blocks.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if parts[0].isalpha() or "_" in parts[0]:
            meta[parts[0]] = float(parts[1])
        else:
            blocks.append(tuple(int(v) for v in parts[:5]))
    return meta, blocks


def reference(zones, base, steps=K, restrict="o4"):
    """The NumPy hierarchy after @p steps base steps from @p base (array [x, y])."""
    h = Hierarchy(N, N * DX0, DT, zones, phys=Phys(g=G), restrict=restrict)
    h.set_base(base)
    h.run(steps)
    return h


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def compare(h, outdir):
    """Relative errors: base composite and every block core (PHOENIX atlas arrays are [row, column])."""
    final = np.load(find_state(outdir, "final"))
    errs = {"base": rel_err(final.T, h.levels[0].psi)}
    for l in range(1, len(h.levels)):
        meta, blocks = read_blocks(outdir, l)
        atlas = np.load(outdir / f"level{l}_psi.npy")
        ring = int(meta["ring"])
        worst = 0.0
        for k, (_, ox, oy, w, hh) in enumerate(blocks):
            cx, cy = h.core(l, k)
            ref = h.levels[l].psi[cx, cy]
            got = atlas[oy + ring: oy + ring + hh, ox + ring: ox + ring + w].T
            worst = max(worst, rel_err(got, ref))
        errs[f"level{l}"] = worst
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--mode", default="fused")
    ap.add_argument("--case", nargs="*", default=list(CASES))
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_gate_a"))
    args = ap.parse_args()
    exe = pathlib.Path(args.exe)
    worst = 0.0
    for name in args.case:
        zones = CASES[name]
        outdir = pathlib.Path(args.work) / f"{name}_{args.backend}_{args.mode}"
        run_phoenix(exe, zones, args.backend, args.mode, outdir)
        base0 = np.load(find_state(outdir, "initial")).T
        h = reference(zones, base0)
        errs = compare(h, outdir)
        worst = max(worst, max(errs.values()))
        print(f"{name:14s} {args.backend:6s} {args.mode:10s} " + "  ".join(f"{k} {v:.2e}" for k, v in errs.items()))
    print(f"worst relative error {worst:.2e}")
    return 0 if worst < 1e-10 else 1


if __name__ == "__main__":
    sys.exit(main())
