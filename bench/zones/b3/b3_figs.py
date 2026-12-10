"""Figures of B3 (called by b3_analysis.analyze): panels, error vs time, core trajectories, radial profiles, norm, runtime bars."""
import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import b3  # noqa: E402
import b3_analysis as an  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
WINDOW = {"S1": 7.0, "S2": 14.0, "S1c": 10.0}
T = b3.TRAJ_TIMES


def extent(gx0, gy0, w, h, level):
    """Physical extent (x0, x1, y0, y1) of a block of level cells."""
    dx = b3.DX0 / 2 ** level
    return (an.X0 + gx0 * dx, an.X0 + (gx0 + w) * dx, an.X0 + gy0 * dx, an.X0 + (gy0 + h) * dx)


def draw(ax, layers, kind, win, vmax, outlines=()):
    """Draw [(extent, complex field)] layers in order (nearest pixels); @p outlines = [(extent, level)]."""
    for ext, f in layers:
        img = np.abs(f) ** 2 if kind == "n" else np.angle(f)
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", cmap="viridis" if kind == "n" else "twilight",
                  vmin=0 if kind == "n" else -np.pi, vmax=vmax if kind == "n" else np.pi)
    for ext, level in outlines:
        ax.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, ec=LEVEL(level), lw=1.1))
    ax.set_xlim(-win, win)
    ax.set_ylim(-win, win)
    ax.grid(False)
    ax.set_aspect("equal")


def LEVEL(level):
    return an.LEVEL_COLOR[level]


def panels(sc, meta):
    """Density and phase at t_max: base without zones, x2, x4, x8 composite with zone outlines, uniform fine8."""
    win = WINDOW[sc]
    cfgs = ["base", "x2", "x4", "x8", "fine8"]
    titles = [f"uniform base {b3.N0}$^2$", "zones x2", "zones x4", "zones x8 (composite)", f"uniform fine {8 * b3.N0}$^2$"]
    t = f"{b3.T_MAX:g}"
    layers_of, outl_of = {}, {}
    full = (an.X0, -an.X0, an.X0, -an.X0)
    for c in cfgs:
        if c == "base":
            files = b3.snapshot_files(meta[f"{sc}_base"]["dir"])
            layers_of[c] = [(full, an.load_psi(files[min(files, key=lambda s: abs(s - b3.T_MAX))]))]
            outl_of[c] = []
        elif c == "fine8":
            files = b3.snapshot_files(meta[f"{sc}_fine8"]["dir"])
            layers_of[c] = [(full, an.load_psi(files[min(files, key=lambda s: abs(s - b3.T_MAX))]))]
            outl_of[c] = []
        else:
            f = int(c[1:])
            d = pathlib.Path(meta[f"{sc}_{c}"][f"final_{t}"]["dir"])
            layers = [(full, an.load_psi(d / "psi.npy"))]
            outl = []
            for level in range(1, int(np.log2(f)) + 1):
                for core in an.zone_cores(d, level):
                    ext = extent(core["gx0"], core["gy0"], core["w"], core["h"], level)
                    layers.append((ext, core["psi"]))
                    outl.append((ext, level))
            layers_of[c], outl_of[c] = layers, outl
    vmax = float(np.percentile(np.abs(layers_of["fine8"][0][1]) ** 2, 99.8))
    fig, axs = plt.subplots(2, 5, figsize=(17, 7.2))
    for j, c in enumerate(cfgs):
        for i, kind in enumerate(("n", "phase")):
            ax = axs[i, j]
            draw(ax, layers_of[c], kind, win, vmax, outl_of[c])
            if i == 0:
                ax.set_title(titles[j])
            ax.set_xlabel("x [$\\mu$m]")
            if j == 0:
                ax.set_ylabel(("density $|\\psi|^2$" if kind == "n" else "phase arg $\\psi$") + "\n y [$\\mu$m]")
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=LEVEL(l), label=f"level {l} zone (x{2 ** l})") for l in (1, 2, 3)]
    axs[0, 3].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.8)
    fig.suptitle(f"{sc}: gpscalar vortex, t = {b3.T_MAX:g} ps, fp64 (finest level overlaid at its position; zone outlines per level)", fontsize=11)
    fig.tight_layout()
    out = b3.HERE / "figs" / f"{sc}_panels.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def errors(sc, m):
    """Composite-base error against the matching fine run vs time: whole domain and finest zone footprint."""
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for j, f in enumerate(b3.FACTORS):
        e = m[f"err_x{f}"]
        for i, (key, bkey, lab) in enumerate([("all", "base_all", "whole domain"), ("fz", "base_fz", "finest-zone footprint")]):
            ax = axs[i, j]
            ax.semilogy(T, e[bkey], color=an.CFG_COLOR["base"], label="uniform base (no zones)", marker="o", ms=3)
            ax.semilogy(T, e[key], color=an.CFG_COLOR[f"x{f}"], label=f"zones x{f}", marker="o", ms=3)
            if i == 0:
                ax.semilogy(T, e["ref8_all"], color=an.CFG_COLOR[f"fine{f}"], ls="--", label=f"uniform fine x{f} vs fine x8")
            ax.set_title(f"x{f}: {lab}")
            if j == 0:
                ax.set_ylabel("rel. L2 error of $\\psi$ on base cells")
            if i == 1:
                ax.set_xlabel("t [ps]")
            ax.legend(fontsize=7)
    fig.suptitle(f"{sc}: error of the base against the uniform fine run restricted to the base (fourth-order kernel)", fontsize=11)
    fig.tight_layout()
    out = b3.HERE / "figs" / f"{sc}_error.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def cores(sc, m):
    """Vortex core paths (relative to the pulse centres) and drift against the matching fine run."""
    nseed = len(b3.SCENARIOS[sc])
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))

    def arr(tr):
        return np.array([[np.nan if p[1] is None else p[1], np.nan if p[2] is None else p[2]] for p in tr])

    ax = axs[0]
    for k in range(nseed):
        s0 = b3.SCENARIOS[sc][k]
        off = np.array([s0[0], s0[1]])
        for key, kw in [("fine8", dict(color="k", lw=1.5)), ("base", dict(color=an.CFG_COLOR["base"], ls="--")),
                        ("x8_base", dict(color=an.CFG_COLOR["x8"], ls=":", lw=2))]:
            xy = arr(m["tracks"][key][str(k)]) - off
            ax.plot(*xy.T, label={"fine8": "uniform fine x8", "base": "uniform base", "x8_base": "zones x8 (composite base)"}[key] if k == 0 else None, **kw)
    ax.plot(0, 0, "k+", ms=10)
    ax.set_xlabel("x - x$_{pulse}$ [$\\mu$m]")
    ax.set_ylabel("y - y$_{pulse}$ [$\\mu$m]")
    ax.set_title("core paths, t = 1 ... 20 ps (+ marks the pulse centre)")
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
    ax = axs[1]
    for f in b3.FACTORS:
        ref = arr(m["tracks"][f"fine{f}"]["0"])
        refr = arr(m["tracks"][f"fine{f}_restricted"]["0"])
        c = an.CFG_COLOR[f"x{f}"]
        ax.semilogy(T, np.hypot(*(arr(m["tracks"]["base"]["0"]) - ref).T) + 1e-6, ls="--", color=c, alpha=0.45, label=f"uniform base vs fine x{f}")
        ax.semilogy(T, np.hypot(*(arr(m["tracks"][f"x{f}_base"]["0"]) - refr).T) + 1e-6, ls="-", color=c, label=f"zones x{f}, composite base vs restricted fine x{f}")
        ce = [np.nan if v is None else v for v in m[f"finest_x{f}"]["core_err"]]
        ax.semilogy(b3.TIMES, ce, "o", color=c, ms=5, label=f"zones x{f}, finest level vs fine x{f}")
    ax.set_xlabel("t [ps]")
    ax.set_ylabel("core position error [$\\mu$m] (first vortex)")
    ax.set_title("core drift against the uniform fine run of the same factor")
    ax.legend(fontsize=6, ncol=1)
    fig.suptitle(f"{sc}: vortex core position (zero of the bilinear interpolant of $\\psi$)", fontsize=11)
    fig.tight_layout()
    out = b3.HERE / "figs" / f"{sc}_cores.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def profiles(sc, m):
    """Azimuthal density profile around the first core at t_max."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for j, f in enumerate(b3.FACTORS):
        p = m[f"profile_x{f}"]
        ax = axs[j]
        if p is None:
            continue
        ax.plot(p["r"], p["ref"], "k-", lw=2, label=f"uniform fine x{f}")
        ax.plot(p["r"], p["base"], color=an.CFG_COLOR["base"], ls="--", marker="o", ms=3, label="uniform base")
        ax.plot(p["r"], p["zone"], color=an.CFG_COLOR[f"x{f}"], marker="s", ms=3, label=f"zones x{f} (composite)")
        ax.set_xlabel("r from the fine-run core [$\\mu$m]")
        ax.set_title(f"x{f}")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("azimuthal mean $|\\psi|^2$")
    fig.suptitle(f"{sc}: radial density profile around the core, t = {b3.T_MAX:g} ps (bins of 0.4 $\\mu$m; base cells are {b3.DX0:.2f} $\\mu$m)", fontsize=11)
    fig.tight_layout()
    out = b3.HERE / "figs" / f"{sc}_profile.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def norms(sc, m):
    """Relative norm difference against the matching fine run and the norm itself vs time."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    n8 = np.array(m["norm"]["fine8"])
    axs[0].plot(T, n8, "k", label="fine x8")
    axs[0].plot(T, m["norm"]["base"], color=an.CFG_COLOR["base"], ls="--", label="uniform base")
    axs[0].set_ylabel("norm $\\sum|\\psi|^2 dx^2$ [$\\mu$m$^2$ units]")
    for f in b3.FACTORS:
        d = (np.array(m["norm"][f"x{f}"]) - np.array(m["norm"][f"fine{f}"])) / np.array(m["norm"][f"fine{f}"])
        axs[1].plot(T, d, color=an.CFG_COLOR[f"x{f}"], label=f"zones x{f} vs fine x{f}")
        axs[0].plot(T, m["norm"][f"x{f}"], color=an.CFG_COLOR[f"x{f}"], ls=":", label=f"zones x{f}")
    db = (np.array(m["norm"]["base"]) - n8) / n8
    axs[1].plot(T, db, color=an.CFG_COLOR["base"], ls="--", label="uniform base vs fine x8")
    axs[1].set_ylabel("relative norm difference")
    for ax in axs:
        ax.set_xlabel("t [ps]")
        ax.legend(fontsize=7)
    fig.suptitle(f"{sc}: total norm (composite base for zone runs)", fontsize=11)
    fig.tight_layout()
    out = b3.HERE / "figs" / f"{sc}_norm.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def runtime(timing):
    """Bars of the median solver wall time to t_max per scenario and precision."""
    ncol = max(len(an.timing_scenarios(tm)) for tm in timing.values())
    fig, axs = plt.subplots(len(timing), ncol, figsize=(4.6 * ncol, 3.8 * len(timing)), squeeze=False)
    for r, (prec, tm) in enumerate(timing.items()):
        for c, sc in enumerate(an.timing_scenarios(tm)):
            ax = axs[r, c]
            if f"{sc}_fine8" not in tm:
                ax.set_visible(False)
                continue
            x = np.arange(3)
            zt = [tm[f"{sc}_x{f}"]["runtime_median"] for f in b3.FACTORS]
            ft = [tm[f"{sc}_fine{f}"]["runtime_median"] for f in b3.FACTORS]
            ax.bar(x - 0.2, zt, 0.4, color=[an.CFG_COLOR[f"x{f}"] for f in b3.FACTORS], label="zones")
            ax.bar(x + 0.2, ft, 0.4, color=[an.CFG_COLOR[f"fine{f}"] for f in b3.FACTORS], label="uniform fine", hatch="//", alpha=0.7)
            ax.axhline(tm[f"{sc}_base"]["runtime_median"], color="k", ls="--", lw=1, label="uniform base")
            for i in range(3):
                ax.text(x[i] - 0.2, zt[i], f"{zt[i]:.1f}s", ha="center", va="bottom", fontsize=7)
                ax.text(x[i] + 0.2, ft[i], f"{ft[i]:.1f}s\n({ft[i] / zt[i]:.1f}x)", ha="center", va="bottom", fontsize=7)
            ax.set_yscale("log")
            ax.set_xticks(x, [f"x{f}" for f in b3.FACTORS])
            ax.set_ylabel(f"time to {b3.T_MAX:g} ps [s]")
            ax.set_title(f"{sc}, {prec}")
            ax.set_ylim(top=ax.get_ylim()[1] * 2)
            ax.legend(fontsize=7, loc="upper left")
        for c in range(len(an.timing_scenarios(tm)), ncol):
            axs[r, c].set_visible(False)
    fig.tight_layout()
    out = b3.HERE / "figs" / "runtime.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def make(precision, M, meta, timing):
    """Write every figure; returns the list of paths."""
    (b3.HERE / "figs").mkdir(exist_ok=True)
    out = []
    for sc, m in M.items():
        an.set_scenario(sc)
        out += [panels(sc, meta), errors(sc, m), cores(sc, m), profiles(sc, m), norms(sc, m)]
    if timing:
        out.append(runtime(timing))
    for p in out:
        print(p)
    return out
