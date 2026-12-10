"""Gate of the FFT mask filter with refinement zones (`--fft [every X] [once]` with `& fft mask`, applied to the base composite, the change carried into the levels).

Run:  python gate_fft.py [--exe <PHOENIX exe>] --work <dir> [--backends cuda vulkan] [--part identity|accuracy|consistency|batching|all] [--workers 3]

How the filter works with zones (see okf/architecture/refinement-zones-runtime.md): the mask multiplies the FFT of the periodic base composite exactly as without zones;
with `delta_0` the filtered minus the unfiltered base, level `l` then receives `delta_l = I(delta_{l-1})` on its core and ring cells (`I` the interpolation of the level fill), so a
mode below the base Nyquist frequency is filtered inside the zones as well; modes above it stay unfiltered there. The base is not restricted again; the next superstep's restriction
restores base == restrict(levels) in the footprints.

All runs are gpscalar (a vortex, a pump into the reservoir, a potential and a pulse with a time profile, as in gate_p4.py; `psi` carries the mask), RK4, fp64, periodic base N0 x N0 nodes with dx0 = 0.5, DT0 = 0.02, a short run of STEPS steps. The mask is the real
envelope `exp(-(x^2 + y^2) / s^2)` of the formula grammar (`x`, `y` are the node coordinates of the mask grid, i.e. a mode index `m` is `x = dx (m + 1/2)`), a low pass of width `s`.
A uniform run at the zone resolution `f` (N f nodes, dt / f^2, same period) uses `exp(-((f x)^2 + (f y)^2) / s^2)`, which is the same function of the mode index `m`, i.e. the same
physical wavenumber cut; its cadence is counted in fine iterations (`every 10 f^2 it`), so the filter acts at the same physical time.

Parts and expected results:
  identity     an all-ones mask (`expr "1"`) with zones (x2 and the x2/x4 stack), on every backend and both execution modes: the result equals the same zone run without `--fft`
               to round-off (base and atlases, relative to the largest modulus, <= IDENTITY_TOLERANCE; the FFT round trip is not bit exact);
  accuracy     a wide mask (`s = 36`, the content of the vortex is kept) and a narrow one (`s = 10`, cuts well inside the base band): the relative L2 error of the zoned base composite
               against the restricted uniform fine run with the same filter must be below half the error of the base grid without zones with the filter, over the whole domain and
               inside the zone footprint, and below half the error of the zoned run that has no filter at all; the filter must visibly change the zone core (narrow mask), so a zone that ignored the filter cannot pass. Tested for an x2 zone and an x2/x4 stack;
  consistency  `--fft every 10 once`, `every 10` and `every 0.2ps` with x2 and the stack: fused == sequential bit for bit (within FUSED_TOLERANCE where the same pair also differs in the last bits without the filter: gpscalar on
               CUDA), CUDA == Vulkan within BACKEND_TOLERANCE (the two backends use different FFT libraries);
  batching     a `zero` boundary (a periodic axis disables batching) and a cadence in iterations that ends batches (`every 3`, `every 7 once`, `every 4`; a cadence in ps lands on the step where a float comparison first holds, which differs between batched and unbatched runs
               without zones as well, so it is not asserted here): with `batch 4`, `batch 3` and the default
               the base and the atlases are byte for byte those of `nobatch`, and the debug log shows that the batched runs batched.
Exit status 1 on any failed check.
"""
import argparse
import concurrent.futures
import pathlib
import re
import subprocess
import sys

import numpy as np

import gate_p4 as g

HERE = pathlib.Path(__file__).resolve().parent
IDENTITY_TOLERANCE = 1e-12
BACKEND_TOLERANCE = 1e-12
FUSED_TOLERANCE = 1e-12
ACCURACY_RATIO = 0.5
FOOTPRINT = [(32, 32, 64, 64)]
STACK2 = g.STACK[:2]
ONES = "1"
WIDE, NARROW = 36.0, 10.0
CUT_VISIBLE = 1e-3


def mask_formula(width, factor=1):
    """The mask `exp(-(x^2 + y^2) / width^2)` of a run whose grid is @p factor times finer than the base (the same function of the mode index)."""
    if width is None:
        return ONES
    scale = f"{factor}*" if factor > 1 else ""
    return f"exp(-(({scale}x)^2+({scale}y)^2)/{width * width})"


def fft_words(formula, cadence):
    """The `--envelope fft_mask` and `--fft` words of a mask @p formula and a cadence word list; @p cadence None means no filter."""
    return [] if cadence is None else ["--envelope", "fft_mask", "1", "add", "expr", formula, "--fft"] + cadence


def job(exe, work, name, jit, *, backend="cuda", mode="fused", n=g.N0, steps=g.STEPS, dt=g.DT0, zones=(), boundary="periodic", fft=(), solver=(), debug=False):
    """Runs one gpscalar job and returns (outputs, log text). @p fft are the `--envelope fft_mask` / `--fft` words, @p solver extra words after the scheme and the mode."""
    out = work / name
    dx = g.DX0 * g.N0 / n
    length = repr(dx * (n - 1))
    cmd = [str(exe), "-headless", "--jit", "cache", str(jit), "--cli", "mute"] + (["loglevel", "debug"] if debug else []) + g.system_clause("gpscalar") + [
        "--N", str(n), str(n), "--L", length, length, "--boundary", *boundary.split()] + g.envelopes("gpscalar") + ["--time", repr(steps * dt), "step", repr(dt),
        "--solver", "rk4", mode, *solver, "--precision", "fp64", "--backend", backend, "--process", "output", "not", "*", "--process", "output", "final", "psi",
        "type", "npy", "--process", "output", "final", "n", "type", "npy", "--path", str(out)] + list(fft) + list(zones)
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + (p.stdout + p.stderr)[-1500:])
    return {f.stem: np.load(f) for f in sorted(out.glob("*.npy"))}, p.stdout + p.stderr


class Report:
    """Collects the check lines and the failure count."""

    def __init__(self):
        self.failures = 0

    def check(self, ok, text):
        print(("PASS  " if ok else "FAIL  ") + text, flush=True)
        self.failures += 0 if ok else 1


def part_identity(ctx, rep):
    """An all-ones mask changes nothing but round-off, with x2 and the stack, on every backend and execution mode."""
    exe, work, backends, jit, pool = ctx
    jobs = {}
    for backend in backends:
        for mode in ("fused", "sequential"):
            for tag, zones in (("x2", g.X2), ("stack", g.STACK)):
                zt = g.zone_tokens(zones)
                key = (backend, mode, tag)
                jobs[key] = (pool.submit(job, exe, work, f"id_{backend}_{mode}_{tag}_plain", jit, backend=backend, mode=mode, zones=zt),
                             pool.submit(job, exe, work, f"id_{backend}_{mode}_{tag}_ones", jit, backend=backend, mode=mode, zones=zt,
                                         fft=fft_words(ONES, ["every", "5"])))
    for (backend, mode, tag), (plain, ones) in jobs.items():
        bits, diff = g.compare(plain.result()[0], ones.result()[0])
        rep.check(diff <= IDENTITY_TOLERANCE, f"identity mask, {tag}, {backend} {mode}: difference to the run without --fft {diff:.2e} ({'bit identical' if bits else 'round-off'})")


def part_accuracy(ctx, rep):
    """The filtered zoned run is closer to the filtered uniform fine run than the filtered base grid, and the filter changes the zone."""
    exe, work, _, jit, pool = ctx
    cadence, fine_cadence = ["every", "10", "once"], lambda f: ["every", str(10 * f * f), "once"]
    for tag, zones, levels in (("x2", g.X2, 1), ("stack", STACK2, 2)):
        f = 1 << levels
        zt = g.zone_tokens(zones)
        names = ["psi"]
        reference_plain = pool.submit(job, exe, work, f"acc_{tag}_fine_plain", jit, n=g.N0 * f, steps=g.STEPS * f * f, dt=g.DT0 / (f * f))
        zoned_plain = pool.submit(job, exe, work, f"acc_{tag}_zone_plain", jit, zones=zt)
        for label, width in (("wide", WIDE), ("narrow", NARROW)):
            reference = pool.submit(job, exe, work, f"acc_{tag}_{label}_fine", jit, n=g.N0 * f, steps=g.STEPS * f * f, dt=g.DT0 / (f * f),
                                    fft=fft_words(mask_formula(width, f), fine_cadence(f)))
            base_only = pool.submit(job, exe, work, f"acc_{tag}_{label}_base", jit, fft=fft_words(mask_formula(width), cadence))
            zoned = pool.submit(job, exe, work, f"acc_{tag}_{label}_zone", jit, zones=zt, fft=fft_words(mask_formula(width), cadence))
            ref, base, zone, plain = reference.result()[0], base_only.result()[0], zoned.result()[0], zoned_plain.result()[0]
            for where, cells in (("whole domain", None), ("zone footprint", FOOTPRINT)):
                err_base = g.relative_error(base, ref, levels, names, cells)
                err_zone = g.relative_error(zone, ref, levels, names, cells)
                rep.check(err_zone < ACCURACY_RATIO * err_base, f"accuracy, {tag}, {label} mask, {where}: zoned {err_zone:.3e} vs base grid {err_base:.3e} "
                                                              f"(ratio {err_zone / err_base:.3f}, need < {ACCURACY_RATIO})")
            err_plain = g.relative_error(plain, ref, levels, names)
            rep.check(err_zone < ACCURACY_RATIO * err_plain, f"accuracy, {tag}, {label} mask: zoned {err_zone:.3e} vs the zoned run without the filter {err_plain:.3e}")
            change = float(np.max(np.abs(zone["level1_psi"] - plain["level1_psi"]))) / float(np.max(np.abs(plain["level1_psi"])))
            if label == "narrow":
                rep.check(change > CUT_VISIBLE, f"accuracy, {tag}, narrow mask: the filter changes the level-1 atlas by {change:.2e} of its maximum (need > {CUT_VISIBLE})")
        reference_plain.result()


def part_consistency(ctx, rep):
    """Fused equals sequential (bit for bit, or within FUSED_TOLERANCE where the same pair of runs without the filter also differs in the last bits), CUDA equals Vulkan."""
    exe, work, backends, jit, pool = ctx
    cadences = {"once": ["every", "10", "once"], "every10": ["every", "10"], "every0.2ps": ["every", "0.2ps"]}
    jobs = {}
    for tag, zones in (("x2", g.X2), ("stack", g.STACK)):
        for backend in backends:
            for mode in ("fused", "sequential"):
                jobs[("plain", tag, backend, mode)] = pool.submit(job, exe, work, f"con_plain_{tag}_{backend}_{mode}", jit, backend=backend, mode=mode, zones=g.zone_tokens(zones))
                for cname, cadence in cadences.items():
                    jobs[(cname, tag, backend, mode)] = pool.submit(job, exe, work, f"con_{cname}_{tag}_{backend}_{mode}", jit, backend=backend, mode=mode,
                                                                    zones=g.zone_tokens(zones), fft=fft_words(mask_formula(NARROW), cadence))
    for cname in cadences:
        for tag in ("x2", "stack"):
            for backend in backends:
                bits, diff = g.compare(jobs[(cname, tag, backend, "fused")].result()[0], jobs[(cname, tag, backend, "sequential")].result()[0])
                plain_bits, plain_diff = g.compare(jobs[("plain", tag, backend, "fused")].result()[0], jobs[("plain", tag, backend, "sequential")].result()[0])
                rep.check(diff <= FUSED_TOLERANCE and (bits or not plain_bits),
                          f"{cname}, {tag}, {backend}: fused vs sequential {'bit identical' if bits else f'{diff:.2e}'} (without --fft: {'bit identical' if plain_bits else f'{plain_diff:.2e}'})")
            if len(backends) > 1:
                bits, diff = g.compare(jobs[(cname, tag, backends[0], "fused")].result()[0], jobs[(cname, tag, backends[1], "fused")].result()[0])
                rep.check(diff <= BACKEND_TOLERANCE, f"{cname}, {tag}: {backends[0]} vs {backends[1]} {diff:.2e} (need <= {BACKEND_TOLERANCE:.0e})")


def part_batching(ctx, rep):
    """Batches that end at an FFT cadence give the bits of `nobatch`."""
    exe, work, backends, jit, pool = ctx
    cadences = {"every3": ["every", "3"], "once7": ["every", "7", "once"], "every4": ["every", "4"]}
    variants = {"nobatch": ["nobatch"], "default": [], "batch4": ["batch", "4"], "batch3": ["batch", "3"]}
    zones = g.zone_tokens(g.STACK)
    jobs = {}
    for cname, cadence in cadences.items():
        for backend, mode in [(b, m) for b in backends for m in ("fused", "sequential")]:
            for vname, solver in variants.items():
                jobs[(cname, backend, mode, vname)] = pool.submit(job, exe, work, f"bat_{cname}_{backend}_{mode}_{vname}", jit, backend=backend, mode=mode, steps=25,
                                                                  zones=zones, boundary="zero", fft=fft_words(mask_formula(NARROW), cadence), solver=solver, debug=True)
    for (cname, backend, mode, vname), future in jobs.items():
        if vname == "nobatch":
            continue
        reference, _ = jobs[(cname, backend, mode, "nobatch")].result()
        out, log = future.result()
        bits, diff = g.compare(reference, out)
        match = re.search(r"Batching: (\d+) plan re-record", log)
        batched = match is not None and int(match.group(1)) > 0
        rep.check(bits and batched, f"{cname}, {backend} {mode}, {vname}: {'bit identical' if bits else f'differs by {diff:.2e}'} to nobatch, "
                                    f"{'batched' if batched else 'did not batch'}")


PARTS = {"identity": part_identity, "accuracy": part_accuracy, "consistency": part_consistency, "batching": part_batching}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exe", default=g.DEFAULT_EXE)
    ap.add_argument("--work", required=True)
    ap.add_argument("--backends", nargs="+", default=["cuda", "vulkan"])
    ap.add_argument("--part", default="all", choices=["all"] + list(PARTS))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rep = Report()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        ctx = (args.exe, work, args.backends, work / "jit", pool)
        for name, part in PARTS.items():
            if args.part in ("all", name):
                print(f"== {name}", flush=True)
                part(ctx, rep)
    print(f"{rep.failures} check(s) failed" if rep.failures else "all checks passed")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
