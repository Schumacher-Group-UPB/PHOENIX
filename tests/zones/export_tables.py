"""Exports the transfer tables of the NumPy reference `Hierarchy` as text fixtures for the C++ zone tests.

Each configuration becomes one `<name>.txt` file in the output directory. Tables are written in atlas
coordinates `(x, y)` (x = first array axis, the column of the C++ atlas), not in flat indices, so the
C++ test can compare them with its own memory layout. Run:

    python export_tables.py [output directory]   (default: tests/system/zone_fixtures of the repository)

File format (whitespace separated, `#` lines are comments):

    config <n0> <ring> <mean|o4>
    zone <level> <x0> <y0> <x1> <y1>               one line per zone, in list order
    interp_w <16 weights>                          weight of source k of every interpolation entry
    rest_w <taps*taps weights>                     weight of source k of every restriction entry
    level <l> <ax> <ay>                            atlas size of level l (no padding)
    block <ox> <oy> <w> <h>
    copy <n>                                       then n lines:  dx dy sx sy
    interp <n>                                     then n lines:  dx dy  (sx sy) * 16
    restrict <n> <taps>                            then n lines:  dx dy  (sx sy) * taps^2
    zero <n>                                       then n lines:  dx dy
"""
import os
import pathlib
import sys

import numpy as np

import multilevel as ml
from multilevel import Zone

DEFAULT_OUT = str(pathlib.Path(__file__).resolve().parents[1] / "system" / "zone_fixtures")


def configurations():
    """Return `(name, n0, zones, restrict, ring)` for every exported configuration."""
    r4 = ml.ring_width()
    return [
        ("single_x2", 40, [Zone(1, 14, 14, 26, 24)], "o4", r4),
        ("stack_x248", 32, [Zone(1, 8, 8, 24, 24), Zone(2, 12, 12, 20, 20), Zone(3, 14, 14, 18, 18)], "mean", 6),
        ("overlap_x2", 32, [Zone(1, 6, 8, 16, 18), Zone(1, 12, 10, 22, 20)], "o4", 6),
        ("touching_x2", 32, [Zone(1, 6, 8, 14, 18), Zone(1, 14, 8, 22, 18)], "mean", 6),
        ("x4_over_two_x2", 32, [Zone(1, 4, 8, 14, 18), Zone(1, 12, 8, 24, 18), Zone(2, 8, 11, 18, 15)], "o4", 6),
        ("periodic_wrap", 24, [Zone(1, -5, 6, 6, 14), Zone(1, 18, 16, 29, 22)], "mean", 6),
        ("periodic_wrap_o4_x4", 24, [Zone(1, -6, 4, 8, 16), Zone(2, -2, 7, 4, 12)], "o4", 6),
    ]


def xy(flat, ay):
    """Splits a flat index of an array with second dimension `ay` into `(x, y)`."""
    return divmod(int(flat), int(ay))


def write_config(path, name, n0, zones, restrict, ring):
    """Builds the hierarchy and writes its tables."""
    h = ml.Hierarchy(n0, float(n0), 0.01, zones=zones, restrict=restrict, ring=ring)
    with open(path, "w", newline="\n") as f:
        f.write(f"# {name}: exported by export_tables.py from multilevel.Hierarchy\n")
        f.write(f"config {n0} {ring} {restrict}\n")
        for z in zones:
            f.write(f"zone {z.level} {z.x0} {z.y0} {z.x1} {z.y1}\n")
        f.write("interp_w " + " ".join(f"{w:.17g}" for w in h.interp_w) + "\n")
        f.write("rest_w " + " ".join(f"{w:.17g}" for w in h.rest_w) + "\n")
        for l in range(1, len(h.levels)):
            lev, par = h.levels[l], h.levels[l - 1]
            ax, ay = lev.gx.shape
            pay = par.gx.shape[1]
            f.write(f"level {l} {ax} {ay}\n")
            for blk in lev.blocks:
                _, ox, oy, w, hh = blk
                f.write(f"block {ox} {oy} {w} {hh}\n")
            f.write(f"copy {len(lev.copy_dst)}\n")
            for d, s in zip(lev.copy_dst, lev.copy_src):
                f.write("%d %d %d %d\n" % (*xy(d, ay), *xy(s, ay)))
            f.write(f"interp {len(lev.int_dst)}\n")
            for d, src in zip(lev.int_dst, lev.int_src):
                f.write("%d %d " % xy(d, ay) + " ".join("%d %d" % xy(s, pay) for s in src) + "\n")
            taps = len(h.rest_offs)
            f.write(f"restrict {len(lev.res_dst)} {taps}\n")
            for d, src in zip(lev.res_dst, lev.res_src):
                f.write("%d %d " % xy(d, pay) + " ".join("%d %d" % xy(s, ay) for s in src) + "\n")
            zero = lev.zero
            f.write(f"zero {len(zero)}\n")
            for d in zero:
                f.write("%d %d\n" % xy(d, ay))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    for name, n0, zones, restrict, ring in configurations():
        path = os.path.join(out, name + ".txt")
        write_config(path, name, n0, zones, restrict, ring)
        print(f"{name}: {os.path.getsize(path) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
