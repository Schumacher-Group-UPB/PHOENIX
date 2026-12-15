"""Gate for device-computed (inline) envelopes at a periodic seam: `compute device` equals `compute cached` to round-off.

Run:  python gate_env_seam.py [--exe <PHOENIX exe>] [--backends cuda vulkan] [--precisions fp64 fp32] [--work <dir>]

gpscalar on a periodic 128 x 128 grid with a time-dependent pulse whose Gaussian tail crosses the domain edge, so the halo cells of a fused
tile or of the stage buffers next to the seam must read the pulse at the wrapped node, as the cached matrix holds it. Each case runs once
with `compute cached` and once with `compute device`, fused and sequential, and compares the final `psi`:
  - both axes periodic;
  - x periodic, y zero wall (only the periodic axis wraps).
Tolerance: 1e-12 (fp64) and 1e-5 (fp32) of the largest modulus.
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
CASES = {
    "periodic": ["periodic", "periodic"],
    "periodic_x_wall_y": ["periodic", "zero"],
}


def run(exe, backend, mode, precision, boundary, compute, outdir):
    """One 1 ps gpscalar run with the pulse computed as @p compute (`cached` or `device`); returns the final psi."""
    cmd = [str(exe), "-headless", "--cli", "mute", "--system", "gpscalar", "--N", "128", "128", "--L", "40", "40", "--boundary"] + boundary + [
        "--envelope", "initial_state", "1", "add", "width", "8", "8", "pos", "3", "-2",
        "--envelope", "pulse", "2e-3", "add", "width", "3", "3", "pos", "-15", "0.3", "compute", compute, "time", "iexp", "0.5", "0.3", "0.2",
        "--time", "1", "step", "0.02", "--solver", "rk4", mode, "--precision", precision, "--backend", backend,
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
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_gate_env_seam"))
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    bad = n = 0
    for name, boundary in CASES.items():
        for backend in args.backends:
            for mode in ("fused", "sequential"):
                for prec in args.precisions:
                    tag = f"{name}_{backend}_{mode}_{prec}"
                    cached = run(args.exe, backend, mode, prec, boundary, "cached", work / (tag + "_cached"))
                    device = run(args.exe, backend, mode, prec, boundary, "device", work / (tag + "_device"))
                    diff = float(np.max(np.abs(cached - device)) / np.max(np.abs(cached)))
                    tol = 1e-12 if prec == "fp64" else 1e-5
                    n += 1
                    bad += diff >= tol
                    print(f"{tag}: device vs cached rel {diff:.2e} {'ok' if diff < tol else 'FAILED'}")
    print(f"GATE ENV SEAM: {n} cases, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
