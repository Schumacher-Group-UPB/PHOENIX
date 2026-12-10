"""Interleaved wall-time measurement for the B1 matrix.

Other GPU processes drift in and out, so configurations are measured round-robin (one warm-up round that is
discarded, then --rounds rounds); the median and the minimum over the rounds are reported, and ratios between
configurations are taken per round. Results are appended as JSON lines (one per configuration, all rounds).

Usage: python interleaved.py --work <scratch dir> --out <results.jsonl> [--rounds 5] [--time 20] [--set core|variants|b2|b4] [--exe <exe>] [--also name=<exe> ...]
With --also every configuration is measured with the extra executables in the same rounds (labels get a ` [name]` suffix),
so binaries of different optimization steps share the background load of the GPU.
"""
import argparse
import json
import os
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bench  # noqa: E402

EXE = str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe")


def cfg(label, case, backend="cuda", solver="RK4 fused", precision="fp32", threads="8", bake=True, extra="", env=None, time=None, args="", also=True):
    return dict(label=label, case=case, backend=backend, solver=solver, precision=precision, threads=threads, bake=bake, extra=extra,
                env=env or {}, time=time, args=args, also=also)


CORE = [cfg(f"cuda fused {c}", c) for c in ["a_zones", "a_none", "a_uniform", "b_zones", "b_none", "b_uniform", "c_zones", "ct_zones", "c_none", "c_uniform"]] \
    + [cfg(f"cuda seq {c}", c, solver="RK4 sequential") for c in ["a_zones", "a_none", "b_zones", "c_zones"]] \
    + [cfg(f"vulkan fused {c}", c, backend="vulkan") for c in ["a_zones", "a_none", "a_uniform", "b_zones", "c_zones"]]
VARIANTS = [cfg("cuda fused a_zones", "a_zones"), cfg("cuda fused a_none", "a_none")] \
    + [cfg(f"{t} {c}", c, **kw) for t, kw in [("fp64", dict(precision="fp64")), ("nobake", dict(bake=False)), ("threads1", dict(threads="1")),
                                               ("threads16", dict(threads="16")), ("nobatch", dict(extra="nobatch")), ("batch8", dict(extra="batch 8"))]
       for c in ["a_zones", "a_none"]]
B2 = [cfg(f"cuda fused {c}", c) for c in ["a_zones", "b_zones", "c_zones", "ct_zones"]]     + [cfg(f"cuda seq {c}", c, solver="RK4 sequential") for c in ["a_zones", "b_zones", "c_zones"]]     + [cfg(f"vulkan fused {c}", c, backend="vulkan") for c in ["a_zones", "b_zones", "c_zones"]]     + [cfg(f"cuda fused {c} (300 ps)", c, time=300.0) for c in ["a_none", "b_none"]]     + [cfg(f"cuda fused {c} nobatch (300 ps)", c, extra="nobatch", time=300.0) for c in ["a_none", "b_none"]]
RARE = "--process output at 5ps 10ps 15ps psi type npy"
B4 = [cfg(f"{t} {c}{' ' + n if n else ''}", c, backend=be, solver=s, extra=x, also=(x == ""))
      for t, be, s in [("cuda fused", "cuda", "RK4 fused"), ("vulkan fused", "vulkan", "RK4 fused"), ("cuda seq", "cuda", "RK4 sequential")]
      for c in ["a_zones", "b_zones", "c_zones"] for n, x in [("", ""), ("batch 4", "batch 4"), ("batch 8", "batch 8"), ("batch 16", "batch 16"), ("nobatch", "nobatch")]]     + [cfg(f"cuda fused {c} rare output", c, args=RARE) for c in ["a_zones", "c_zones"]]     + [cfg(f"cuda fused {c} (300 ps)", c, time=300.0) for c in ["a_none", "b_none"]]     + [cfg(f"cuda fused {c} nobatch (300 ps)", c, extra="nobatch", time=300.0, also=False) for c in ["a_none", "b_none"]]
B4_LONG = [cfg(f"{t} {c}{' ' + n if n else ''} (300 ps)", c, backend=be, solver=s, extra=x, time=300.0, also=(x == ""))
           for t, be, s, cs in [("cuda fused", "cuda", "RK4 fused", ["a_zones", "b_zones", "c_zones"]), ("vulkan fused", "vulkan", "RK4 fused", ["a_zones", "c_zones"]),
                                ("cuda seq", "cuda", "RK4 sequential", ["a_zones", "c_zones"])]
           for c in cs for n, x in [("", ""), ("batch 4", "batch 4"), ("batch 8", "batch 8"), ("nobatch", "nobatch")]]
SETS = dict(core=CORE, variants=VARIANTS, b2=B2, b4=B4, b4long=B4_LONG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--set", default="core")
    ap.add_argument("--only", default="", help="keep only configurations whose label contains this text")
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--also", action="append", default=[], metavar="NAME=EXE", help="extra executable measured in the same rounds")
    a = ap.parse_args()
    pathlib.Path(a.work, "jit").mkdir(parents=True, exist_ok=True)
    configs = []
    for c in [c for c in SETS[a.set] if a.only in c["label"]]:
        configs.append(dict(c, exe=a.exe))
        for spec in a.also if c["also"] else []:
            name, exe = spec.split("=", 1)
            configs.append(dict(c, exe=exe, label=c["label"] + f" [{name}]"))
    samples = {c["label"]: [] for c in configs}
    host = {}
    for rnd in range(a.rounds + 1):
        for c in configs:
            extra = ["--backend", c["backend"], "--precision", c["precision"], "--threads", c["threads"]] + (["-bake"] if c["bake"] else []) + c["args"].split()
            os.environ.update(c["env"])
            mus, _, steps, dt = bench.run_once(c["exe"], a.work, bench.case_args(c["case"]), extra, c["solver"].split() + c["extra"].split(), c["time"] or a.time)
            if rnd > 0:
                samples[c["label"]].append(mus)
                host[c["label"]] = (bench.run_once.b1, steps, dt)
        print(f"round {rnd} done", file=sys.stderr, flush=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for c in configs:
            v = samples[c["label"]]
            b1, steps, dt = host[c["label"]]
            f.write(json.dumps(dict(label=c["label"], case=c["case"], dt=dt, steps=steps, median=statistics.median(v), min=min(v), all=v,
                                    ms_per_ps=statistics.median(v) * 1e-3 / dt, host_timing=b1)) + "\n")


if __name__ == "__main__":
    main()
