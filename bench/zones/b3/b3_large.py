"""B3 follow-up: are the zones too small?  S1 with larger finest zones (`auto x<f> min <cells>`), same references as b3_analysis.

Run after `b3.py acc --scenarios S1 --configs x4_m32 x4_m57 x8_m32`: python b3_large.py
Writes results/large_fp64.json, figs/S1L_*.png and appends a section to results/tables.md.
The fixed region is the base cells of the finest zone of the standard x4 run (4.4 um square), identical for every variant.
"""
import json
import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import b3  # noqa: E402
import b3_analysis as an  # noqa: E402

VARIANTS = [("x4", 4, "x4 standard"), ("x4_m32", 4, "x4, finest zone >= 32 cells"), ("x4_m57", 4, "x4, finest zone >= 57 cells"),
            ("x8", 8, "x8 standard"), ("x8_m32", 8, "x8, finest zone >= 32 cells")]
COL = {"x4": "#009e73", "x4_m32": "#0072b2", "x4_m57": "#cc79a7", "x8": "#d55e00", "x8_m32": "#e69f00", "base": "#555555"}


def at(files, t):
    """psi of the dump nearest to time t."""
    k = min(files, key=lambda s: abs(s - t))
    assert abs(k - t) < 0.05
    return an.load_psi(files[k])


def zone_size(run_dir, level):
    """Edge length [um] of the first zone core of a level (square assumed)."""
    c = an.zone_cores(run_dir, level)[0]
    return c["w"] * b3.DX0 / 2 ** level


def main():
    an.set_scenario("S1")
    meta = json.loads((b3.RESULTS / "acc_fp64.json").read_text(encoding="utf-8"))
    refs = {f: b3.snapshot_files(meta[f"S1_fine{f}"]["dir"]) for f in (4, 8)}
    base_files = b3.snapshot_files(meta["S1_base"]["dir"])
    fixed = an.footprint_mask(meta["S1_x4"]["final_20"]["dir"], 2, b3.N0)
    res = {"fixed_cells": int(fixed.sum())}
    maps = {}
    for key, f, label in VARIANTS:
        nl = int(np.log2(f))
        zm = meta[f"S1_{key}"]
        zfiles = b3.snapshot_files(zm["traj"]["dir"])
        d20 = zm["final_20"]["dir"]
        inner = an.footprint_mask(d20, nl, b3.N0)
        lvl1 = an.footprint_mask(d20, 1, b3.N0)
        mid, outer = lvl1 & ~inner, ~lvl1
        r = {"label": label, "finest_um": zone_size(d20, nl), "level1_um": zone_size(d20, 1)}
        for name in ("fixed_zone", "fixed_base", "inner_zone", "inner_base", "mid_zone", "mid_base", "outer_zone", "outer_base", "all_zone", "all_base"):
            r[name] = []
        for t in b3.TRAJ_TIMES:
            ref = an.to_base(at(refs[f], t), nl)
            z, b = at(zfiles, t), at(base_files, t)
            for nm, m in (("fixed", fixed), ("inner", inner), ("mid", mid), ("outer", outer), ("all", None)):
                r[f"{nm}_zone"].append(an.rel(z, ref, m))
                r[f"{nm}_base"].append(an.rel(b, ref, m))
            if t in (12.0, 16.0) and key in ("x4", "x4_m32", "x4_m57"):
                maps[(key, t)] = (np.abs(z - ref), np.abs(b - ref), d20)
        r["finest_level"] = []
        for t in b3.TIMES:
            d = zm[f"final_{t:g}"]["dir"]
            num = den = 0.0
            for c in an.zone_cores(d, nl):
                rw = an.ref_window(at(refs[f], t), c)
                num += np.sum(np.abs(c["psi"] - rw) ** 2)
                den += np.sum(np.abs(rw) ** 2)
            r["finest_level"].append(float(np.sqrt(num / den)))
        res[key] = r
    (b3.RESULTS / "large_fp64.json").write_text(json.dumps(res), encoding="utf-8")
    figures(res, maps, meta)
    write_tables(res)


def figures(res, maps, meta):
    """S1L_error.png (fixed region and whole domain vs time) and S1L_maps.png (error maps at 12 and 16 ps)."""
    T = b3.TRAJ_TIMES
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (key, title) in zip(axs, [("fixed", "fixed 4.4 um central region"), ("mid", "between finest and x2-zone edge"), ("all", "whole domain")]):
        for k, f, label in VARIANTS:
            r = res[k]
            ax.semilogy(T, r[f"{key}_zone"], color=COL[k], label=f"{label} ({r['finest_um']:.1f} um)", ls="-" if k.startswith("x4") else "--")
        ax.semilogy(T, res["x4"][f"{key}_base"], color=COL["base"], lw=2, label="uniform base (x4 reference)")
        ax.set_title(f"S1: error vs fine run of the same factor, {title}", fontsize=8)
        ax.set_xlabel("t [ps]")
        ax.set_ylabel("rel. L2 error of $\\psi$")
        ax.legend(fontsize=6)
    fig.tight_layout()
    (b3.HERE / "figs").mkdir(exist_ok=True)
    fig.savefig(b3.HERE / "figs" / "S1L_error.png", dpi=110)
    plt.close(fig)
    keys = ["x4", "x4_m32", "x4_m57"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.4))
    for i, t in enumerate((12.0, 16.0)):
        vmax = max(np.percentile(maps[(k, t)][0], 99.5) for k in keys)
        panels = [("uniform base", maps[("x4", t)][1])] + [(k, maps[(k, t)][0]) for k in keys]
        for j, (nm, m) in enumerate(panels):
            ax = axs[i, j]
            ax.imshow(m, origin="lower", extent=(an.X0, -an.X0, an.X0, -an.X0), cmap="magma", vmin=0, vmax=vmax)
            if j > 0:
                for level in (1, 2):
                    for c in an.zone_cores(maps[(nm, t)][2], level):
                        dx = b3.DX0 / 2 ** level
                        ax.add_patch(Rectangle((an.X0 + c["gx0"] * dx, an.X0 + c["gy0"] * dx), c["w"] * dx, c["h"] * dx, fill=False, ec="w", lw=0.9, ls="-" if level == 2 else ":"))
            ax.set_title(f"|psi - ref| (base cells), {nm}, t = {t:g} ps", fontsize=8)
            ax.set_xlim(-14, 14)
            ax.set_ylim(-14, 14)
            ax.set_xlabel("x [$\\mu$m]")
    fig.suptitle("S1 x4: error maps (same colour scale per row; dotted = x2 zone, solid = x4 zone)", fontsize=10)
    fig.tight_layout()
    fig.savefig(b3.HERE / "figs" / "S1L_maps.png", dpi=100)
    plt.close(fig)


def write_tables(res):
    """Append the follow-up section to results/tables.md (replacing an earlier one)."""
    f = b3.RESULTS / "tables.md"
    txt = f.read_text(encoding="utf-8").replace("\r\n", "\n")
    txt = txt.split("## Larger zones")[0].rstrip() + "\n\n"
    ts = [2, 4, 8, 12, 16, 20]
    idx = [b3.TRAJ_TIMES.index(float(t)) for t in ts]
    head = "| variant | " + " | ".join(f"{t} ps" for t in ts) + " |\n| --- |" + " ---: |" * len(ts) + "\n"
    out = ["## Larger zones (S1, fp64): relative L2 error of psi vs the fine run of the same factor\n"]
    out.append("Zone sizes: " + "; ".join(f"{res[k]['label']}: finest {res[k]['finest_um']:.1f} um, level-1 {res[k]['level1_um']:.1f} um" for k, _, _ in VARIANTS) + "\n")
    for key, title in [("fixed", f"fixed central region ({res['fixed_cells']} base cells = footprint of the standard finest zone)"), ("inner", "finest-zone footprint of each variant"),
                       ("mid", "between finest zone and level-1 zone edge"), ("outer", "outside the level-1 zone"), ("all", "whole domain")]:
        out.append(f"### {title}\n")
        out.append(head)
        for k, f_, label in VARIANTS:
            out.append(f"| {label} | " + " | ".join(f"{res[k][key + '_zone'][i]:.2e}" for i in idx) + " |")
        for k, f_, label in VARIANTS[:1] + VARIANTS[3:4]:
            out.append(f"| uniform base (vs fine x{f_}) | " + " | ".join(f"{res[k][key + '_base'][i]:.2e}" for i in idx) + " |")
        out.append("")
    out.append("### finest-level cells (error vs fine, exact alignment)\n")
    out.append("| variant | " + " | ".join(f"{t} ps" for t in b3.TIMES) + " |\n| --- |" + " ---: |" * len(b3.TIMES))
    for k, f_, label in VARIANTS:
        out.append(f"| {label} | " + " | ".join(f"{v:.2e}" for v in res[k]["finest_level"]) + " |")
    out.append("")
    f.write_text(txt + "\n".join(out), encoding="utf-8", newline="\r\n")


if __name__ == "__main__":
    main()
