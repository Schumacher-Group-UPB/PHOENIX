"""Bit-identity gate of the B2 optimizations: runs a case matrix with one executable and compares every dumped array
byte for byte with the output of a reference executable.

Cases: nlse2d zone cases of `gate_a.py` (single x2, x2/x4/x8 stack, overlapping zones, periodic wrap),
gpscalar with pump, temporal pulse and potential (`gate_f.py`, `--zone auto x2|x4`), and runs without zones (gpscalar pulse + pump, nlse2d;
default batching, `nobatch` and `batch 8`). Each is run on CUDA and Vulkan, fused and sequential, fp32 and fp64.

The B4 cases (`zb_*`, `mid_*`) use a `zero` boundary, the only one that lets the base path batch (a periodic axis disables batching), and exercise zones with default
batching, `batch 8`, `batch 3` (odd), `nobatch`, odd step counts that end mid-batch, a Gaussian temporal pump on x4 and x8 levels, Neumann and Dirichlet walls, and
`mid_*` cases additionally dump the base state at times that are no multiple of the superstep or the batch. Against a reference binary that never batches zones this is
the batching-invariance gate. The end times are chosen so that the batched run lands on `t_max` like the unbatched one: with some batch lengths the batch start
time accumulates as `t + K dt` and the run takes one step more (e.g. `batch 8` to 2.0 ps), which also happens without zones.

With --ref every run is also checked against expected_batching(): a case that must batch fails when its debug log shows no batch or a refusal, and the
`zb_pulse_*` controls (a time-dependent inline pulse, which refuses batching with and without zones) fail when they batch. The GPS base of the `zb_*` and `mid_*` cases has no
pulse, so only its separable `time gauss` pump (PUMP_T) is time dependent and it batches.

Usage:  python bitcmp.py [--exe <exe>] --out <dir> [--ref <dir of a previous run>] [--only substring]
Without --ref the run only produces the output tree; with it every file of every case is compared.
"""
import argparse
import itertools
import pathlib
import re
import subprocess
import sys

DEFAULT_EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")
NLSE = ["--system", "nlse2d", "g", "1", "--N", "96", "96", "--L", "47.5", "47.5", "--boundary", "periodic", "--initRandom", "1", "42", "--seed", "42",
        "--envelope", "initial_state", "1", "add", "width", "8", "8", "pos", "3", "-2", "--time", "0.4", "step", "0.02"]
GAUSS = "exp(-((x-0.37)^2+(y+0.21)^2)/4)"
GPS = ["--system", "gpscalar", "--N", "64", "64", "--L", "31.5", "31.5", "--boundary", "periodic",
       "--envelope", "initial_state", "1", "add", "expr", f"(x-0.37)*{GAUSS}",
       "--envelope", "initial_state", "1", "add+complex", "expr", f"(y+0.21)*{GAUSS}",
       "--envelope", "pump", "3", "add", "width", "3", "3", "pos", "0.4", "-0.2",
       "--envelope", "potential", "2e-4", "add", "width", "4", "4", "pos", "-1", "0.5",
       "--envelope", "pulse", "2e-5", "add+complex", "width", "3", "3", "pos", "0.5", "0", "charge", "1", "time", "iexp", "0.5", "0.3", "0.2",
       "--time", "1.0", "step", "0.02"]
GPS_LONG = GPS[:-4] + ["--time", "6.0", "step", "0.02"]
PUMP_T = ["--envelope", "pump", "2", "add", "width", "5", "5", "pos", "1", "0", "time", "gauss", "1.5", "0.8", "0"]


def zone_tokens(spec):
    return [t for z in spec for t in ["--zone", z[0], "cells"] + [str(v) for v in z[1:]]]


ZONES = {
    "single_x2": [("x2", 30, 30, 60, 60)],
    "stack_x248": [("x2", 24, 24, 72, 72), ("x4", 36, 36, 60, 60), ("x8", 44, 44, 52, 52)],
    "overlap": [("x2", 10, 10, 60, 40), ("x2", 40, 10, 90, 40), ("x4", 38, 18, 62, 32)],
    "wrap": [("x2", -12, 40, 20, 70)],
}
CASES = {f"nlse_{k}": NLSE + zone_tokens(v) for k, v in ZONES.items()}
CASES["gps_auto_x2"] = GPS + ["--zone", "auto", "x2"]
CASES["gps_auto_x4"] = GPS + ["--zone", "auto", "x4"]
CASES["gps_auto_x4_long"] = GPS_LONG + ["--zone", "auto", "x4"]
CASES["gps_pumpt_x2"] = GPS + PUMP_T + ["--zone", "auto", "x2"]
CASES["nozone_gps"] = GPS
CASES["nozone_gps_long"] = GPS_LONG
CASES["nozone_gps_nobatch"] = GPS_LONG + ["--solver", "nobatch"]
CASES["nozone_gps_batch8"] = GPS_LONG + ["--solver", "batch 8"]
CASES["nozone_gps_pumpt_batch8"] = GPS_LONG + PUMP_T + ["--solver", "batch 8"]
CASES["nozone_nlse"] = NLSE


def zero_boundary(args, boundary="zero"):
    """The runstring with its `--boundary periodic` replaced by @p boundary (words, e.g. `neumann 0`)."""
    i = args.index("--boundary")
    return args[:i + 1] + boundary.split() + args[i + 2:]


def with_time(args, t):
    """The runstring with its `--time <t> step <dt>` total time replaced by @p t."""
    i = args.index("--time")
    return args[:i + 1] + [str(t)] + args[i + 2:]


def without_envelope(args, slot):
    """The runstring without its `--envelope <slot> ...` clause (up to the next `--envelope` or `--time`)."""
    start = next(k for k, word in enumerate(args) if word == "--envelope" and args[k + 1] == slot)
    end = start + 2
    while end < len(args) and args[end] not in ("--envelope", "--time"):
        end += 1
    return args[:start] + args[end:]


GPS_Z = zero_boundary( without_envelope( GPS, "pulse" ) )
GPS_PULSE_Z = zero_boundary( GPS )
NLSE_Z = zero_boundary( NLSE )
STACK = zone_tokens( ZONES["stack_x248"] )
CASES["zb_x4_default"] = with_time( GPS_Z, 1.9 ) + ["--zone", "auto", "x4"]
CASES["zb_x4_batch8"] = with_time( GPS_Z, 1.9 ) + ["--zone", "auto", "x4", "--solver", "batch 8"]
CASES["zb_x4_batch3"] = with_time( GPS_Z, 2.0 ) + ["--zone", "auto", "x4", "--solver", "batch 3"]
CASES["zb_x4_nobatch"] = with_time( GPS_Z, 2.0 ) + ["--zone", "auto", "x4", "--solver", "nobatch"]
CASES["zb_x4_batch16_odd"] = with_time( GPS_Z, 0.46 ) + ["--zone", "auto", "x4", "--solver", "batch 16"]
CASES["zb_x2_pumpt_default"] = with_time( GPS_Z, 1.0 ) + PUMP_T + ["--zone", "auto", "x2"]
CASES["zb_x4_pumpt_batch8"] = with_time( GPS_Z, 1.0 ) + PUMP_T + ["--zone", "auto", "x4", "--solver", "batch 8"]
CASES["zb_x8_pumpt_batch3"] = with_time( GPS_Z, 0.5 ) + PUMP_T + ["--zone", "auto", "x8", "--solver", "batch 3"]
CASES["zb_x8_pumpt_default"] = with_time( GPS_Z, 0.46 ) + PUMP_T + ["--zone", "auto", "x8"]
CASES["zb_nlse_stack_default"] = NLSE_Z + STACK
CASES["zb_nlse_stack_batch8"] = NLSE_Z + STACK + ["--solver", "batch 8"]
CASES["zb_nlse_overlap_batch3"] = with_time( NLSE_Z, 0.48 ) + zone_tokens( [("x2", 14, 14, 64, 44), ("x2", 44, 14, 84, 44), ("x4", 42, 22, 66, 36)] ) + ["--solver", "batch 3"]
CASES["zb_nlse_neumann_batch8"] = zero_boundary( NLSE, "neumann 0" ) + STACK + ["--solver", "batch 8"]
CASES["zb_nlse_dirichlet_batch4"] = zero_boundary( NLSE, "dirichlet 0.1" ) + STACK + ["--solver", "batch 4"]
CASES["mid_x4_default"] = with_time( GPS_Z, 2.0 ) + PUMP_T + ["--zone", "auto", "x4"]
CASES["mid_x4_batch8"] = with_time( GPS_Z, 1.91 ) + PUMP_T + ["--zone", "auto", "x4", "--solver", "batch 8"]
CASES["mid_x8_batch3_odd"] = with_time( GPS_Z, 1.91 ) + PUMP_T + ["--zone", "auto", "x8", "--solver", "batch 3"]
CASES["zb_pulse_x4_default"] = with_time( GPS_PULSE_Z, 0.5 ) + ["--zone", "auto", "x4"]
CASES["zb_pulse_x4_batch8"] = with_time( GPS_PULSE_Z, 0.5 ) + ["--zone", "auto", "x4", "--solver", "batch 8"]
OUTPUT_AT = ["--process", "output", "at", "0.13ps", "0.77ps", "1.9ps", "psi", "n", "type", "npy"]


def expected_batching(case):
    """Whether @p case must batch (True), must not (False: `nobatch`, or a time-dependent inline pulse that refuses batching) or is not asserted (None)."""
    if case.startswith("zb_pulse_"):
        return False
    if case.startswith(("zb_", "mid_")):
        return not case.endswith("nobatch")
    return None


def batching_problem(case, text):
    """Why the log @p text of a run contradicts expected_batching( @p case ), or None.
    A batching run logs `Batching: <n> plan re-record(s)` at debug level (n counts changes of the batch length, so n >= 1 means a batch longer than 1
    was recorded); a refused explicit `batch <N>` logs `cannot take effect`."""
    expected = expected_batching(case)
    if expected is None:
        return None
    match = re.search(r"Batching: (\d+) plan re-record", text)
    if match is None:
        return "no `Batching:` line in the debug log"
    batched = int(match.group(1)) > 0
    refused = "cannot take effect" in text
    if expected and (not batched or refused):
        return "expected batching, got " + ( "a refusal" if refused else "no batch" )
    if not expected and batched:
        return "expected no batching, but a batch was recorded"
    if not expected and case.endswith("batch8") and not refused:
        return "expected the explicit batch to be refused, no refusal logged"
    return None


def command(exe, case, backend, mode, precision, out, jit):
    extra = CASES[case]
    solver = ["--solver", "rk4", mode]
    extra = list(extra)
    while "--solver" in extra:
        i = extra.index("--solver")
        solver += extra[i + 1].split()
        del extra[i:i + 2]
    return [str(exe), "-headless", "--jit", "cache", str(jit), "--cli", "mute", "loglevel", "debug"] + extra + solver + ["--precision", precision, "--backend", backend,
            "--process", "output", "not", "*"] + (OUTPUT_AT if case.startswith("mid_") else []) + ["--process", "output", "final", "psi", "type", "npy"] + (
            ["--process", "output", "final", "n", "type", "npy"] if "gpscalar" in extra else []) + ["--path", str(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    jit = out.parent / "jit"
    jit.mkdir(parents=True, exist_ok=True)
    bad = n = 0
    for case, backend, mode, prec in itertools.product(CASES, ["cuda", "vulkan"], ["fused", "sequential"], ["fp32", "fp64"]):
        tag = f"{case}__{backend}_{mode}_{prec}"
        if a.only not in tag:
            continue
        d = out / tag
        d.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(command(a.exe, case, backend, mode, prec, d, jit), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            print("FAILED RUN", tag, (p.stdout + p.stderr)[-800:].encode("ascii", "replace").decode())
            bad += 1
            continue
        if a.ref:
            problem = batching_problem(case, p.stdout + p.stderr)
            if problem:
                bad += 1
                print("BATCHING", tag, problem)
        files = sorted(f.name for f in d.glob("*.npy"))
        if not files:
            print("NO OUTPUT", tag)
            bad += 1
            continue
        n += 1
        if a.ref:
            r = pathlib.Path(a.ref) / tag
            rfiles = sorted(f.name for f in r.glob("*.npy"))
            same = files == rfiles and all((d / f).read_bytes() == (r / f).read_bytes() for f in files)
            if not same:
                bad += 1
                print("DIFFERS", tag, files if files != rfiles else "")
    print(f"{n} runs compared, {bad} problems" if a.ref else f"{n} runs produced, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
