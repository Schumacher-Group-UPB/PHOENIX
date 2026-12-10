"""Gate B of refinement phase 3a: fused == sequential bit for bit, CUDA against Vulkan (size of the difference).

Run:  python gate_b.py [--exe <PHOENIX exe>]
Uses the cases and run line of gate_a.py (fp32 and fp64); compares the final base state and every level atlas.
"""
import argparse
import pathlib
import sys
import tempfile

import numpy as np

import gate_a as a


def load(outdir):
    out = {"base": np.load(a.find_state(outdir, "final"))}
    for f in sorted(outdir.glob("level*_psi.npy")):
        out[f.stem] = np.load(f)
    return out


def diff(x, y):
    worst = max(float(np.max(np.abs(x[k] - y[k]))) for k in x)
    return np.all([np.array_equal(x[k], y[k]) for k in x]), worst / max(float(np.max(np.abs(x["base"]))), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=a.DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_gate_b"))
    args = ap.parse_args()
    res = {}
    for name, zones in a.CASES.items():
        for prec in ("fp32", "fp64"):
            for be in ("cuda", "vulkan"):
                for mode in ("fused", "sequential"):
                    d = pathlib.Path(args.work) / f"{name}_{prec}_{be}_{mode}"
                    a.run_phoenix(pathlib.Path(args.exe), zones, be, mode, d, prec)
                    res[(name, prec, be, mode)] = load(d)
            for be in ("cuda", "vulkan"):
                eq, rel = diff(res[(name, prec, be, "fused")], res[(name, prec, be, "sequential")])
                print(f"{name:14s} {prec} {be:6s} fused vs sequential: {'BIT-IDENTICAL' if eq else 'differ rel %.2e' % rel}")
            for mode in ("fused", "sequential"):
                eq, rel = diff(res[(name, prec, "cuda", mode)], res[(name, prec, "vulkan", mode)])
                print(f"{name:14s} {prec} {mode:10s} cuda vs vulkan: {'BIT-IDENTICAL' if eq else 'differ rel %.2e' % rel}")


if __name__ == "__main__":
    sys.exit(main())
