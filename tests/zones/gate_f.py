"""Gate F of refinement phase 3b: envelopes on refined levels (gpscalar with reservoir, pump, pulse, potential, a vortex).

Run:  python gate_f.py [--exe <PHOENIX exe>] [--backends cuda vulkan] [--precisions fp64 fp32]

gpscalar, periodic base N0 x N0, dx0 = 0.5, RK4. The vortex (x + i y) exp(-r^2/4) is the `initial_state` (the second component is
`add+complex`; `add+imag` would give no vortex). A Gaussian pump feeds the reservoir, a Gaussian potential and a pulse with a Gaussian
time profile act on the condensate. Zones come from `--zone auto x2|x4` around the envelopes. Checks:
  1. fused == sequential bit for bit (base and every atlas), per backend and precision (CUDA: only with --no-potential, see there);
  2. accuracy (fp64): relative L2 error of the base composite against a uniform run at the finest resolution (restricted to the base
     with the fourth-order kernel), compared with the error of the base grid without zones;
  3. CUDA against Vulkan (size of the difference).
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

import coupling  # noqa: E402

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
N0, DX0, DT0, T = 64, 0.5, 0.02, 1.0
GAUSS = "exp(-((x-0.37)^2+(y+0.21)^2)/4)"
ENV = ["--envelope", "initial_state", "1", "add", "expr", f"(x-0.37)*{GAUSS}",
       "--envelope", "initial_state", "1", "add+complex", "expr", f"(y+0.21)*{GAUSS}",
       "--envelope", "pump", "3", "add", "width", "3", "3", "pos", "0.4", "-0.2",
       "--envelope", "potential", "2e-4", "add", "width", "4", "4", "pos", "-1", "0.5",
       "--envelope", "pulse", "2e-5", "add+complex", "width", "3", "3", "pos", "0.5", "0", "charge", "1",
       "time", "iexp", "0.5", "0.3", "0.2"]


def run(exe, backend, mode, precision, n, steps, dt, zone, outdir):
    """One PHOENIX run on an n x n periodic grid with the node spacing dx0 * N0 / n; zone is a `--zone` token list."""
    dx = DX0 * N0 / n
    length = dx * (n - 1)
    cmd = [str(exe), "-headless", "--system", "gpscalar", "--N", str(n), str(n), "--L", str(length), str(length), "--boundary", "periodic"] + ENV + [
        "--time", repr(steps * dt), "step", repr(dt), "--solver", "rk4", mode, "--precision", precision, "--backend", backend, "--cli", "mute",
        "--process", "output", "not", "*", "--process", "output", "final", "psi", "type", "npy", "--process", "output", "final", "n", "type", "npy",
        "--path", str(outdir)] + zone
    outdir.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stdout[-2000:] + p.stderr[-2000:])
    return outdir


def load(d):
    """Base psi and n plus every level atlas of a run directory."""
    out = {"psi": np.load(d / "psi.npy"), "n": np.load(d / "n.npy")}
    for f in sorted(d.glob("level*_*.npy")):
        out[f.stem] = np.load(f)
    return out


def same(a, b):
    """Whether two loaded runs agree bit for bit, and their largest relative difference."""
    scale = max(float(np.max(np.abs(a["psi"]))), 1e-300)
    worst = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    return all(np.array_equal(a[k], b[k]) for k in a), worst / scale


def restrict(f, levels):
    for _ in range(levels):
        f = coupling.restrict(f, "o4")
    return f


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--backends", nargs="*", default=["cuda", "vulkan"])
    ap.add_argument("--precisions", nargs="*", default=["fp64", "fp32"])
    ap.add_argument("--levels", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_gate_f"))
    ap.add_argument("--no-potential", action="store_true",
                    help="drop the potential: on CUDA a potential makes fused differ from sequential in the last bits even without zones")
    args = ap.parse_args()
    if args.no_potential:
        i = ENV.index("potential") - 1
        del ENV[i:i + 10]
    exe, work = pathlib.Path(args.exe), pathlib.Path(args.work)
    steps = int(round(T / DT0))
    ok = True
    for nl in args.levels:
        zone = ["--zone", f"auto", f"x{2 ** nl}"]
        res = {}
        for prec in args.precisions:
            for be in args.backends:
                for mode in ("fused", "sequential"):
                    res[(prec, be, mode)] = load(run(exe, be, mode, prec, N0, steps, DT0, zone, work / f"x{2 ** nl}_{prec}_{be}_{mode}"))
                eq, rel_diff = same(res[(prec, be, "fused")], res[(prec, be, "sequential")])
                ok &= eq or (be == "cuda" and not args.no_potential and rel_diff < (1e-5 if prec == "fp32" else 1e-12))
                print(f"x{2 ** nl} {prec} {be:6s} fused vs sequential: {'BIT-IDENTICAL' if eq else 'DIFFER rel %.2e' % rel_diff}")
            if len(args.backends) == 2:
                eq, rel_diff = same(res[(prec, "cuda", "fused")], res[(prec, "vulkan", "fused")])
                print(f"x{2 ** nl} {prec} cuda vs vulkan: {'BIT-IDENTICAL' if eq else 'differ rel %.2e' % rel_diff}")
        be = args.backends[0]
        nf = N0 * 2 ** nl
        ref = np.load(run(exe, be, "fused", "fp64", nf, steps * 4 ** nl, DT0 / 4 ** nl, [], work / f"uniform{nl}") / "psi.npy")
        coarse = np.load(run(exe, be, "fused", "fp64", N0, steps, DT0, [], work / f"coarse{nl}") / "psi.npy")
        zoned = res[("fp64", be, "fused")]["psi"] if ("fp64", be, "fused") in res else None
        if zoned is not None:
            r = restrict(ref.T, nl).T
            e0, e1 = rel(coarse, r), rel(zoned, r)
            print(f"x{2 ** nl} base error vs uniform finest: no zones {e0:.2e}, zones {e1:.2e}, ratio {e1 / e0:.2f}")
            ok &= e1 < 0.5 * e0
    print("GATE F", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
