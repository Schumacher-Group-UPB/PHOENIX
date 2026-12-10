"""Gate of refinement phase 4: every system x every fixed-step RK scheme x zones (x2, x2/x4/x8 stacks, overlapping and separated zones).

Run:  python gate_p4.py [--exe <PHOENIX exe>] --work <dir> [--systems ...] [--schemes ...] [--backends cuda vulkan] [--workers 3]
                        [--part schemes|stack|geometry|all]

Base: periodic, N0 x N0 nodes with dx0 = 0.5, a short run of STEPS steps of DT0 (one fp64 run per configuration; fp32 is covered by
`bitcmp.py` and `gate_f.py`).  Systems: gpscalar (vortex, pump into the reservoir, potential, pulse with a time profile), nlse2d (vortex),
gptetm (four state components, per-polarization pump / potential / pulse), multicomp (a test system with six state components, so that every level
transfer takes two launches; tests/solver/zone_runtime_fixtures/multicomp.system).  Checks per (system, scheme):
  1. fused == sequential per backend: bit for bit, or within FUSED_TOLERANCE when the same pair also differs without zones (the compiled
     kernels of the two paths round differently in the last bit on some schemes / CUDA);
  2. CUDA == Vulkan within BACKEND_TOLERANCE (relative to the largest modulus; different math libraries);
  3. accuracy: relative L2 error of the base composite against a uniform run at the finest resolution (restricted to the base with the fourth-order
     kernel, node-aligned grid L_f = dx0 (N f - 1) / f, dt / f^2) is below the error of the base grid without zones.
Part `stencil` (not in `all`): RK4 with the `hamilton` stencils 5cell, 9cell and 9cell4th (stencil radius 1 and 2). Part `geometry`: two overlapping x2 zones against the equivalent single zone (errors against the uniform fine run agree), two widely separated zones in
both list orders (bit-identical results regardless of atlas position).
"""
import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
MULTICOMP = HERE.parent / "solver" / "zone_runtime_fixtures" / "multicomp.system"

N0, DX0, DT0, STEPS = 96, 0.5, 0.02, 20
FUSED_TOLERANCE = 1e-12
BACKEND_TOLERANCE = 1e-9
SCHEMES = ["rk4", "rk3", "ssprk3", "heun2", "heun3", "mp", "ralston", "ralston3", "ralston4", "rule38", "bosha", "cashkarp", "dp45", "dp85", "fehlberg2",
           "fehlberg5", "hw", "newton", "nystroem", "nsrk78"]
SCHEME_DT = {"newton": 0.01}

GAUSS = "exp(-((x-0.37)^2+(y+0.21)^2)/4)"
VORTEX = [f"(x-0.37)*{GAUSS}", f"(y+0.21)*{GAUSS}"]


FEATURE_AMP = {"gpscalar": "0.5", "nlse2d": "0.5", "gptetm": "5", "multicomp": "0.5"}
FEATURE_SLOT = {"gpscalar": "initial_state", "nlse2d": "initial_state", "gptetm": "initial_state_plus", "multicomp": "initial_state_a"}


def envelopes(system, far_features=False):
    """The `--envelope` clauses of @p system; with @p far_features two more Gaussians far from the vortex (and from each other) are added to its first initial state."""
    if far_features:
        slot = FEATURE_SLOT[system]
        return envelopes(system) + [t for pos in (("-10", "8"), ("10", "-8")) for t in ["--envelope", slot, FEATURE_AMP[system], "add", "width", "3", "3", "pos", *pos]]
    vortex = lambda slot, amp: ["--envelope", slot, str(amp), "add", "expr", VORTEX[0], "--envelope", slot, str(amp), "add+complex", "expr", VORTEX[1]]
    if system == "gpscalar":
        return vortex("initial_state", 1) + [
            "--envelope", "pump", "3", "add", "width", "3", "3", "pos", "0.4", "-0.2",
            "--envelope", "potential", "2e-4", "add", "width", "4", "4", "pos", "-1", "0.5",
            "--envelope", "pulse", "2e-5", "add+complex", "width", "3", "3", "pos", "0.5", "0", "charge", "1", "time", "gauss", "0.2", "0.1", "0"]
    if system == "nlse2d":
        return vortex("initial_state", 1)
    if system == "gptetm":
        return vortex("initial_state_plus", 10) + [
            "--envelope", "initial_state_minus", "6", "add", "width", "4", "4", "pos", "0.5", "-0.3",
            "--envelope", "pump_plus", "3", "add", "width", "3", "3", "pos", "0.4", "-0.2",
            "--envelope", "pump_minus", "2", "add", "width", "3", "3", "pos", "-0.4", "0.2",
            "--envelope", "potential_plus", "2e-4", "add", "width", "4", "4", "pos", "-1", "0.5",
            "--envelope", "pulse_minus", "1e-3", "add+complex", "width", "3", "3", "pos", "0.5", "0", "charge", "1", "time", "gauss", "0.2", "0.1", "0"]
    if system == "multicomp":
        return vortex("initial_state_a", 1) + [
            "--envelope", "initial_state_b", "0.6", "add", "width", "4", "4", "pos", "0.5", "-0.3",
            "--envelope", "initial_state_c", "0.4", "add", "width", "5", "5", "pos", "-1", "1",
            "--envelope", "pump", "3", "add", "width", "3", "3", "pos", "0.4", "-0.2"]
    raise ValueError(system)


OUTPUTS = {"gpscalar": ["psi", "n"], "nlse2d": ["psi"], "gptetm": ["psi_plus", "psi_minus", "n_plus", "n_minus"],
           "multicomp": ["psi_a", "psi_b", "psi_c", "n_a", "n_b", "n_c"]}


def system_clause(system):
    """The `--system` clause words."""
    return ["--system", str(MULTICOMP)] if system == "multicomp" else ["--system", system] + (["g", "1"] if system == "nlse2d" else [])


def run(exe, system, scheme, mode, backend, n, steps, dt, zones, out, jit, boundary="periodic", precision="fp64", extra=(), far_features=False):
    """Runs one PHOENIX job on an n x n grid with the node spacing DX0 * N0 / n; @p zones is a `--zone` token list. Returns the loaded outputs."""
    dx = DX0 * N0 / n
    length = repr(dx * (n - 1))
    cmd = [str(exe), "-headless", "--jit", "cache", str(jit), "--cli", "mute"] + system_clause(system) + ["--N", str(n), str(n), "--L", length, length,
          "--boundary", boundary] + envelopes(system, far_features) + ["--time", repr(steps * dt), "step", repr(dt), "--solver", scheme, mode] + list(extra) + [
          "--precision", precision, "--backend", backend, "--process", "output", "not", "*"]
    for name in OUTPUTS[system]:
        cmd += ["--process", "output", "final", name, "type", "npy"]
    cmd += ["--path", str(out)] + list(zones)
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + (p.stdout + p.stderr)[-1500:])
    return {f.stem: np.load(f) for f in sorted(out.glob("*.npy"))}


def restrict_o4(f, levels):
    """Fourth-order restriction (-1, 9, 9, -1) / 16 per axis of a periodic field, @p levels times (the zones' restriction)."""
    w = {-1: -1 / 16, 0: 9 / 16, 1: 9 / 16, 2: -1 / 16}
    for _ in range(levels):
        for ax in (0, 1):
            g = sum(c * np.roll(f, -k, ax) for k, c in w.items())
            f = g[::2] if ax == 0 else g[:, ::2]
    return f


def relative_error(zoned, reference, levels, names, cells=None):
    """Relative L2 error over every component in @p names of the base composite @p zoned against the restricted uniform run @p reference.
    @p cells, a list of (x0, y0, x1, y1) base-cell rectangles, restricts the error to those rectangles (default the whole domain)."""
    num = den = 0.0
    for k in names:
        r = restrict_o4(reference[k], levels)
        for x0, y0, x1, y1 in cells or [(0, 0, r.shape[1], r.shape[0])]:
            num += float(np.sum(np.abs(zoned[k][y0:y1, x0:x1] - r[y0:y1, x0:x1]) ** 2))
            den += float(np.sum(np.abs(r[y0:y1, x0:x1]) ** 2))
    return (num / den) ** 0.5


def compare(a, b):
    """(bit identical, largest difference relative to the largest modulus) of two output dictionaries."""
    scale = max(float(np.max(np.abs(v))) for v in a.values()) or 1.0
    return all(np.array_equal(a[k], b[k]) for k in a), max(float(np.max(np.abs(a[k] - b[k]))) for k in a) / scale


def zone_tokens(spec):
    """`--zone` tokens of a list of (factor, x0, y0, x1, y1) base-cell zones."""
    return [t for f, *c in spec for t in ["--zone", f"x{f}", "cells"] + [str(v) for v in c]]


X2 = [(2, 28, 28, 68, 68)]
STACK = [(2, 16, 16, 80, 80), (4, 28, 28, 68, 68), (8, 40, 40, 56, 56)]


def scheme_case(ctx, system, scheme, tag, zones, levels, extra=()):
    """The checks of one (system, scheme, zone configuration) with extra `--solver` words @p extra; returns the result row."""
    exe, work, backends, jit, cuda_ref = ctx
    dt = SCHEME_DT.get(scheme, DT0)
    names = OUTPUTS[system]
    base = work / f"{system}_{scheme}_{tag}"
    res = {}
    for be in backends:
        for mode in ("fused", "sequential"):
            res[(be, mode)] = run(exe, system, scheme, mode, be, N0, STEPS, dt, zones, base / f"{be}_{mode}", jit, extra=extra)
    row = {"system": system, "scheme": scheme, "zones": tag, "problems": []}
    plain = {}
    for be in backends:
        eq, diff = compare(res[(be, "fused")], res[(be, "sequential")])
        row[f"{be}_f_vs_s"] = 0.0 if eq else diff
        if not eq:
            plain[be] = [run(exe, system, scheme, m, be, N0, STEPS, dt, [], base / f"{be}_{m}_nozone", jit, extra=extra) for m in ("fused", "sequential")]
            eq0, diff0 = compare(*plain[be])
            row[f"{be}_f_vs_s_nozone"] = 0.0 if eq0 else diff0
            if diff > FUSED_TOLERANCE or (eq0 and diff > 0):
                row["problems"].append(f"{be} fused vs sequential differ by {diff:.2e} (without zones {diff0:.2e})")
    cuda_fused = res.get(("cuda", "fused"))
    if cuda_fused is None and cuda_ref and (cuda_ref / f"{system}_{scheme}_{tag}" / "cuda_fused").is_dir():
        cuda_fused = {f.stem: np.load(f) for f in sorted((cuda_ref / f"{system}_{scheme}_{tag}" / "cuda_fused").glob("*.npy"))}
    if cuda_fused is not None and ("vulkan", "fused") in res:
        _, diff = compare(cuda_fused, res[("vulkan", "fused")])
        row["cuda_vs_vulkan"] = diff
        if diff > BACKEND_TOLERANCE:
            row["problems"].append(f"cuda vs vulkan differ by {diff:.2e}")
    be = backends[0]
    f = 2 ** levels
    coarse = run(exe, system, scheme, "fused", be, N0, STEPS, dt, [], base / "coarse", jit, extra=extra)
    fine = run(exe, system, scheme, "fused", be, N0 * f, STEPS * f * f, dt / (f * f), [], base / "fine", jit, extra=extra)
    scale = max(float(np.max(np.abs(restrict_o4(fine[k], levels)))) for k in names)
    if not np.isfinite(scale) or scale > 1e6:
        row["problems"].append("uniform fine reference is unstable at this step")
        return row
    row["error_coarse"] = relative_error(coarse, fine, levels, names)
    row["error_zoned"] = relative_error(res[(be, "fused")], fine, levels, names)
    row["ratio"] = row["error_zoned"] / row["error_coarse"]
    if not row["error_zoned"] < row["error_coarse"]:
        row["problems"].append(f"zoned error {row['error_zoned']:.2e} not below the base error {row['error_coarse']:.2e}")
    return row


def geometry(ctx, system):
    """Overlapping zones against one equivalent zone, separated zones in both orders (errors measured inside the two cores); returns result rows."""
    exe, work, backends, jit, _ = ctx
    be = backends[0]
    names = OUTPUTS[system]
    rows = []
    dt = DT0
    fine = run(exe, system, "rk4", "fused", be, 2 * N0, 4 * STEPS, dt / 4, [], work / f"geo_{system}_fine", jit)
    coarse = run(exe, system, "rk4", "fused", be, N0, STEPS, dt, [], work / f"geo_{system}_coarse", jit)
    e_base = relative_error(coarse, fine, 1, names)
    single = [(2, 20, 28, 76, 68)]
    overlap = [(2, 20, 28, 52, 68), (2, 44, 28, 76, 68)]
    errs = {}
    for tag, spec in (("single", single), ("overlap", overlap)):
        errs[tag] = relative_error(run(exe, system, "rk4", "fused", be, N0, STEPS, dt, zone_tokens(spec), work / f"geo_{system}_{tag}", jit), fine, 1, names)
    problems = []
    if abs(errs["overlap"] - errs["single"]) > 0.25 * errs["single"]:
        problems.append("overlapping zones deviate from the single zone")
    rows.append({"system": system, "scheme": "rk4", "zones": "overlap-vs-single", "error_coarse": e_base, "error_single": errs["single"],
                 "error_overlap": errs["overlap"], "problems": problems})
    far = [(2, 18, 54, 38, 74), (2, 58, 22, 78, 42)]
    fine2 = run(exe, system, "rk4", "fused", be, 2 * N0, 4 * STEPS, dt / 4, [], work / f"geo_{system}_fine_far", jit, far_features=True)
    coarse2 = run(exe, system, "rk4", "fused", be, N0, STEPS, dt, [], work / f"geo_{system}_coarse_far", jit, far_features=True)
    outs = [run(exe, system, "rk4", "fused", be, N0, STEPS, dt, zone_tokens(spec), work / f"geo_{system}_far{k}", jit, far_features=True)
            for k, spec in enumerate((far, far[::-1]))]
    problems = []
    if not all(np.array_equal(outs[0][k], outs[1][k]) for k in names):
        problems.append("separated zones: base composite depends on the zone order")
    cores = [c[1:] for c in far]
    e_coarse, e_far = relative_error(coarse2, fine2, 1, names, cores), relative_error(outs[0], fine2, 1, names, cores)
    if not e_far < 0.6 * e_coarse:
        problems.append("separated zones do not improve the base inside the zone cores")
    rows.append({"system": system, "scheme": "rk4", "zones": "separated-order", "error_coarse": e_coarse, "error_zoned": e_far, "problems": problems})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--systems", nargs="*", default=["gpscalar", "nlse2d", "gptetm", "multicomp"])
    ap.add_argument("--schemes", nargs="*", default=SCHEMES)
    ap.add_argument("--backends", nargs="*", default=["cuda", "vulkan"])
    ap.add_argument("--part", default="all", choices=["all", "schemes", "stack", "stencil", "geometry"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--cuda-ref", default=None, help="work directory of an earlier CUDA run; its fused outputs are compared with the Vulkan ones")
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for i, system in enumerate(args.systems):
            jit = work / f"jit_{i}"
            jit.mkdir(parents=True, exist_ok=True)
            ctx = (args.exe, work, args.backends, jit, pathlib.Path(args.cuda_ref) if args.cuda_ref else None)
            if args.part in ("all", "schemes"):
                for scheme in args.schemes:
                    jobs.append(pool.submit(scheme_case, ctx, system, scheme, "x2", zone_tokens(X2), 1))
            if args.part == "stencil":
                for stencil in ("5cell", "9cell", "9cell4th"):
                    jobs.append(pool.submit(scheme_case, ctx, system, "rk4", f"x2-{stencil}", zone_tokens(X2), 1, ("hamilton", stencil)))
            if args.part in ("all", "stack"):
                jobs.append(pool.submit(scheme_case, ctx, system, "rk4", "stack248", zone_tokens(STACK), 3))
            if args.part in ("all", "geometry"):
                jobs.append(pool.submit(geometry, ctx, system))
        rows, bad = [], 0
        for job in concurrent.futures.as_completed(jobs):
            try:
                result = job.result()
            except Exception as exc:
                print("RUN FAILED", str(exc)[-1200:])
                bad += 1
                continue
            for row in (result if isinstance(result, list) else [result]):
                rows.append(row)
                bad += bool(row["problems"])
                print(json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(rows, indent=1))
    print(f"GATE P4: {len(rows)} configurations, {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
