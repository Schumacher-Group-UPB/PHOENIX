"""Plot a PHOENIX vortex run with x2/x4/x8 zones against the base-only run and a uniform x8 run.

Run:  python plot_vortex.py [--exe <PHOENIX exe>] [--backend cuda]   (writes vortex_zones_phoenix.png into --work)

nlse2d, g = 1, periodic base 64^2 with dx0 = 0.5, T = 2, RK4 fp64; the same vortex and units as gate_d.py.
"""
import argparse
import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from gate_d import DEFAULT_EXE, DT0, DX0, N0, STEPS, run

ZONES = [(1, 16, 16, 48, 48), (2, 24, 24, 40, 40), (3, 28, 28, 36, 36)]
RING = 18
COLORS = {1: "tab:orange", 2: "tab:red", 3: "tab:purple"}


def cores(outdir, l):
    """List of (x0, y0, core array [x, y]) of the level-l blocks from the atlas dump."""
    atlas = np.load(outdir / f"level{l}_psi.npy")
    out, oy = [], 0
    for z in [z for z in ZONES if z[0] == l]:
        w, h = (z[3] - z[1]) * 2 ** l, (z[4] - z[2]) * 2 ** l
        out.append((z[1], z[2], atlas[oy + RING: oy + RING + h, RING: RING + w].T))
        oy += h + 2 * RING
    return out


def extent(x0, y0, n, l):
    """Physical extent of n x n level-l cells starting at base cell (x0, y0); base node i sits at -L/2 + i dx0."""
    lo = -(N0 - 1) * DX0 / 2 - DX0 / 2
    dx = DX0 / 2 ** l
    return (lo + x0 * DX0, lo + x0 * DX0 + n[0] * dx, lo + y0 * DX0, lo + y0 * DX0 + n[1] * dx)


def draw(ax, layers, kind, zoom, outlines=False):
    """Draw (extent, field [x, y]) layers in order, nearest pixels; optional zone outlines."""
    for ext, f in layers:
        img = np.abs(f) if kind == "abs" else np.angle(f)
        ax.imshow(img.T, origin="lower", extent=ext, interpolation="nearest",
                  cmap="viridis" if kind == "abs" else "twilight", vmin=0 if kind == "abs" else -np.pi,
                  vmax=0.9 if kind == "abs" else np.pi)
    if outlines:
        for l, x0, y0, x1, y1 in ZONES:
            e = extent(x0, y0, ((x1 - x0) * 2 ** l, (y1 - y0) * 2 ** l), l)
            ax.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fill=False, ec=COLORS[l], lw=1.2,
                                   label=f"x{2 ** l}"))
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE, help="PHOENIX executable (default: bin/PHOENIX_GUI.exe of the repository)")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_plot"))
    a = ap.parse_args()
    work, exe = pathlib.Path(a.work), pathlib.Path(a.exe)
    base0 = np.load(run(exe, a.backend, N0, DT0, STEPS, [], work / "nozone") / "psi.npy").T
    dz = run(exe, a.backend, N0, DT0, STEPS, ZONES, work / "zones")
    nf = N0 * 8
    ref = np.load(run(exe, a.backend, nf, DT0 / 64, STEPS * 64, [], work / "uniform8") / "psi.npy").T
    base_layer = [(extent(0, 0, (N0, N0), 0), base0)]
    zone_layers = [(extent(0, 0, (N0, N0), 0), np.load(dz / "psi.npy").T)]
    for l in (1, 2, 3):
        zone_layers += [(extent(x0, y0, c.shape, l), c) for x0, y0, c in cores(dz, l)]
    ref_layer = [(extent(0, 0, (nf, nf), 3), ref)]
    fig, axs = plt.subplots(2, 4, figsize=(19, 9.5))
    titles = ["with zones (whole domain)", "base only 64x64, zoom", "with x2/x4/x8 zones, zoom", "uniform 512x512, zoom"]
    for row, kind in enumerate(("abs", "arg")):
        draw(axs[row, 0], zone_layers, kind, 16, outlines=True)
        draw(axs[row, 1], base_layer, kind, 3)
        draw(axs[row, 2], zone_layers, kind, 3, outlines=True)
        draw(axs[row, 3], ref_layer, kind, 3)
        for c, ax in enumerate(axs[row]):
            ax.set_title(("|psi| " if kind == "abs" else "arg psi ") + titles[c], fontsize=10)
            ax.set_xlabel("x [um]")
            ax.set_ylabel("y [um]")
    axs[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"PHOENIX nlse2d vortex, T = {STEPS * DT0:g}, RK4 fp64, {a.backend}", fontsize=12)
    fig.tight_layout()
    out = work / "vortex_zones_phoenix.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
