"""Writes the fixtures of PHOENIX_zone_runtime_test: PHOENIX's initial state of a tiny zone run and the NumPy reference
(`multilevel.Hierarchy`) result after 4 base steps.

Run:  python export_runtime_fixture.py [--exe <PHOENIX exe>]
The command line of the tiny case (N = 40, one x2 zone [10, 28)^2, dt 0.02) must match tests/solver/zone_runtime_test.cpp.
"""
import argparse
import pathlib
import tempfile

import numpy as np

import gate_a as a

ROOT = a.HERE.parent.parent
TARGET = ROOT / "tests" / "solver" / "zone_runtime_fixtures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=a.DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    args = ap.parse_args()
    a.N, a.LENGTH, a.K = 40, 39 * a.DX0, 4
    zones = [a.Zone(1, 10, 10, 28, 28)]
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp)
        a.run_phoenix(pathlib.Path(args.exe), zones, "cuda", "fused", out)
        initial = np.load(a.find_state(out, "initial"))
    h = a.reference(zones, initial.T, steps=a.K)
    cx, cy = h.core(1, 0)
    TARGET.mkdir(parents=True, exist_ok=True)
    np.save(TARGET / "initial.npy", initial)
    np.save(TARGET / "base_final.npy", np.ascontiguousarray(h.levels[0].psi.T))
    np.save(TARGET / "level1_core.npy", np.ascontiguousarray(h.levels[1].psi[cx, cy].T))
    print("wrote", TARGET)


if __name__ == "__main__":
    main()
