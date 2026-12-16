"""Gate for envelopes on a base grid split into several subgrids: every layout equals the single-subgrid run.

Run:  python gate_env_layout.py [--exe <PHOENIX exe>] [--backends cuda vulkan] [--precisions fp64 fp32] [--work <dir>]

gpscalar on a periodic 128 x 128 grid with an `initial_state` envelope and either a pulse (static and time-dependent) or a pump placed
off-centre, so a subgrid that reads the envelope at the wrong origin (columns and rows swapped, or the neighbour's block) changes the
result. Each envelope runs `compute cached` and `compute device`, fused and sequential, on the layouts 2x1, 1x2, 2x2 and 4x4, and the
final `psi` is compared with the 1x1 run of the same case.
Tolerance: 1e-12 (fp64) and 1e-5 (fp32) of the largest modulus.
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
LAYOUTS = ["2 1", "1 2", "2 2", "4 4"]
ENVELOPES = {
    "pulse": ["--envelope", "pulse", "2e-3", "add", "width", "3", "3", "pos", "6", "-4", "compute", "COMP"],
    "pulse_time": ["--envelope", "pulse", "2e-3", "add", "width", "3", "3", "pos", "-15", "0.3", "compute", "COMP", "time", "iexp", "0.5", "0.3", "0.2"],
    "pump": ["--envelope", "pump", "2", "add", "width", "3", "3", "pos", "6", "-4", "compute", "COMP"],
}


def run(exe, backend, mode, precision, layout, envelope, compute, outdir):
    """One 0.04 ps gpscalar run on @p layout with @p envelope computed as @p compute (`cached` or `device`); returns the final psi."""
    cmd = [str(exe), "-headless", "--cli", "mute", "--system", "gpscalar", "--N", "128", "128", "--L", "40", "40", "--boundary", "periodic", "periodic",
           "--envelope", "initial_state", "1", "add", "width", "8", "8", "pos", "3", "-2"] + [compute if a == "COMP" else a for a in envelope] + [
        "--time", "0.04", "step", "0.02", "--solver", "rk4", mode, "subgrid"] + layout.split() + ["--precision", precision, "--backend", backend,
        "--process", "output", "not", "*", "--process", "output", "final", "psi", "type", "npy", "--path", str(outdir) + "/"]
    outdir.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stdout[-2000:] + p.stderr[-2000:])
    return np.load(outdir / "psi.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--backends", nargs="*", default=["cuda", "vulkan"])
    ap.add_argument("--precisions", nargs="*", default=["fp64", "fp32"])
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_gate_env_layout"))
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    bad = n = 0
    for name, envelope in ENVELOPES.items():
        for backend in args.backends:
            for mode in ("fused", "sequential"):
                for prec in args.precisions:
                    for compute in ("cached", "device"):
                        tag = f"{name}_{backend}_{mode}_{prec}_{compute}"
                        ref = run(args.exe, backend, mode, prec, "1 1", envelope, compute, work / (tag + "_1x1"))
                        tol = 1e-12 if prec == "fp64" else 1e-5
                        for layout in LAYOUTS:
                            out = run(args.exe, backend, mode, prec, layout, envelope, compute, work / (tag + "_" + layout.replace(" ", "x")))
                            diff = float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))
                            n += 1
                            bad += diff >= tol
                            print(f"{tag} {layout}: vs 1x1 rel {diff:.2e} {'ok' if diff < tol else 'FAILED'}")
    print(f"GATE ENV LAYOUT: {n} cases, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
