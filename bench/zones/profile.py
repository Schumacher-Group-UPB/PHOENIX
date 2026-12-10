"""Nsight Systems breakdown of the refinement-zone superstep (B1).

Runs one headless PHOENIX case under `nsys profile` (CUDA graph nodes traced individually),
exports the SQLite database and prints, per base iteration (= one graph launch):
launch counts and GPU time by kernel class and grid, GPU busy span versus the launch period,
and the host CUDA API calls between two launches.

Usage: python profile.py --work <scratch dir> --case a_zones [--time 20] [--solver "RK4 fused"] [--precision fp32]
"""
import argparse
import collections
import pathlib
import sqlite3
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bench  # noqa: E402

NSYS = "C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe"


def classify(name):
    """Kernel class of a JIT kernel name (bandwidth_probe is the generic copy kernel used for the RK snapshot)."""
    for prefix, cls in (("fused_rk", "step (fused RK)"), ("level_transfer", "level transfer"),
                        ("bandwidth_probe", "RK snapshot copy"), ("halo", "halo"), ("sum", "step (sequential sums)"),
                        ("stage", "step (sequential stages)")):
        if name.startswith(prefix):
            return cls
    return "other: " + name.rsplit("_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(pathlib.Path(__file__).resolve().parents[2] / "bin" / "PHOENIX_GUI.exe"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--case", default="a_zones")
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--solver", default="RK4 fused")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    (work / "jit").mkdir(parents=True, exist_ok=True)
    rep = work / f"prof_{a.case}"
    cmd = [NSYS, "profile", "-t", "cuda", "--cuda-graph-trace=node", "-o", str(rep), "-f", "true",
           a.exe, "-headless", "--jit", "cache", str(work / "jit"), "--path", str(work / "run"), "--time", f"{a.time}ps",
           "--cli", "mute", "--process", "output", "not", "*", "--backend", a.backend, "--precision", a.precision,
           "--threads", "8", "-bake"] + bench.case_args(a.case) + ["--solver"] + a.solver.split()
    subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    subprocess.run([NSYS, "export", "-t", "sqlite", "-f", "true", "-o", str(rep) + ".sqlite", str(rep) + ".nsys-rep"],
                   capture_output=True, check=True)
    c = sqlite3.connect(str(rep) + ".sqlite")
    S = dict(c.execute("select id,value from StringIds"))
    launches = [r for r in c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")
                if S[r[2]].startswith("cudaGraphLaunch")]
    lo, hi = len(launches) // 4, len(launches) * 3 // 4
    win = launches[lo:hi]
    t0, t1 = win[0][0], win[-1][0]
    n = len(win) - 1
    periods = [win[i + 1][0] - win[i][0] for i in range(n)]
    print(f"case {a.case}  solver {a.solver}  {a.backend} {a.precision}: {len(launches)} graph launches, steady window {n} supersteps")
    print(f"launch period median {statistics.median(periods) / 1e3:.1f} us   cudaGraphLaunch call median "
          f"{statistics.median([w[1] - w[0] for w in win]) / 1e3:.1f} us")

    ks = c.execute("select start,end,shortName,gridX from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start", (t0, t1)).fetchall()
    durations = collections.defaultdict(list)
    for s, e, nm, gx in ks:
        durations[(classify(S[nm]), gx)].append(e - s)

    def p10(v):
        """10th percentile: an estimate of the duration without GPU contention from other processes."""
        return sorted(v)[len(v) // 10]

    by = {k: [len(v), sum(v), p10(v) * len(v)] for k, v in durations.items()}
    cls = collections.defaultdict(lambda: [0, 0, 0])
    for (k, _), (cnt, tot, tot10) in by.items():
        cls[k][0] += cnt
        cls[k][1] += tot
        cls[k][2] += tot10
    print("\nper superstep: kernel class")
    print(f"{'class':32s} {'launches':>9s} {'GPU us':>9s} {'GPU us (p10)':>13s}")
    tl = tg = tg10 = 0
    for k, (cnt, tot, tot10) in sorted(cls.items(), key=lambda x: -x[1][1]):
        if cnt / n < 0.5:
            continue
        print(f"{k:32s} {cnt / n:9.1f} {tot / n / 1e3:9.1f} {tot10 / n / 1e3:13.1f}")
        tl += cnt
        tg += tot
        tg10 += tot10
    print(f"{'TOTAL':32s} {tl / n:9.1f} {tg / n / 1e3:9.1f} {tg10 / n / 1e3:13.1f}")
    print("\nper superstep: class, grid blocks (x = distinguishes the levels)")
    print(f"{'class':32s} {'blocks':>7s} {'launches':>9s} {'mean us':>8s} {'p10 us':>8s} {'GPU us (p10)':>13s}")
    for (k, gx), (cnt, tot, tot10) in sorted(by.items(), key=lambda x: -x[1][2])[:24]:
        if cnt / n < 0.5:
            continue
        print(f"{k:32s} {gx:7d} {cnt / n:9.1f} {tot / cnt / 1e3:8.2f} {tot10 / cnt / 1e3:8.2f} {tot10 / n / 1e3:13.1f}")

    spans = []
    for i in range(n):
        s0, s1 = win[i][0], win[i + 1][0]
        sel = [(s, e) for s, e, _, _ in ks if s0 <= s < s1]
        if sel:
            spans.append((min(s for s, _ in sel) - s0, max(e for _, e in sel) - s0, sum(e - s for s, e in sel)))
    print(f"\nGPU first kernel after launch {statistics.median(s[0] for s in spans) / 1e3:.1f} us, "
          f"last kernel ends {statistics.median(s[1] for s in spans) / 1e3:.1f} us, "
          f"sum of kernel times {statistics.median(s[2] for s in spans) / 1e3:.1f} us "
          f"(period {statistics.median(periods) / 1e3:.1f} us)")

    api = collections.defaultdict(lambda: [0, 0])
    for s, e, nm in c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and start<?", (t0, t1)):
        nme = S[nm].split("_v")[0]
        api[nme][0] += 1
        api[nme][1] += e - s
    print("\nhost CUDA API per superstep (calls, summed duration us; blocking waits included)")
    for k, (cnt, tot) in sorted(api.items(), key=lambda x: -x[1][1])[:8]:
        print(f"{k:28s} {cnt / n:7.1f} {tot / n / 1e3:9.1f}")
    mem = c.execute("select count(*),sum(bytes) from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<?", (t0, t1)).fetchone()
    print(f"memcpy per superstep: {mem[0] / n:.1f} copies, {mem[1] / n:.0f} bytes")
    c.close()
    if not a.keep:
        for ext in (".nsys-rep", ".sqlite"):
            pathlib.Path(str(rep) + ext).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
