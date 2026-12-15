"""Phase 7a gate: refinement-zone patch output (`<field>.patches.npz` / `.patches.txt`) round trip.

Run:  python patches.py [--exe <PHOENIX exe>] [--backend cuda|vulkan]

A zoned nlse2d run (x2 zone with an x4 zone inside, an analytic Gaussian initial state without noise) is run twice, with npy and
with txt matrix output, each writing the initial state, interval frames and the final state. The test checks that
 * every patch file exists next to its matrix file and `pyphoenix.load_patches()` reads it;
 * the final patches equal the atlas cores of the debug dump (`level<l>_psi.npy`, `level<l>_blocks.txt`) bit for bit (npy) or within the
   print precision (txt), and the txt patches agree with the npy ones;
 * the initial patches equal the analytic envelope evaluated at the physical cell centres of the patches, which verifies origin and spacing;
 * the run manifest lists the patch files and the zones;
 * a run without zones writes no patch file.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import pyphoenix as px  # noqa: E402

DEFAULT_EXE = str(REPO / "bin" / "PHOENIX_GUI.exe")
N = 96
DX0 = 0.5
LENGTH = (N - 1) * DX0
DT = 0.02
STEPS = 20
WIDTH = 6.0
POS = (3.0, -2.0)
ZONES = [("x2", 24, 24, 72, 72), ("x4", 36, 36, 60, 60)]
PRECISION = 10


def run(exe, outdir, fmt, backend, zoned=True):
    """Runs one case into @p outdir and returns the process output."""
    cmd = [
        str(exe), "-headless", "--system", "nlse2d", "g", "1", "--N", str(N), str(N), "--L", str(LENGTH), str(LENGTH),
        "--boundary", "periodic", "--seed", "42",
        "--envelope", "initial_state", "1", "add", "width", str(WIDTH), str(WIDTH), "pos", str(POS[0]), str(POS[1]),
        "--time", str(STEPS * DT), "step", str(DT), "--solver", "rk4", "fused", "--precision", "fp64", "--backend", backend,
        "--cli", "mute", "--process", "output", "not", "*",
        "--process", "output", "initial", "psi", "type", fmt, "precision", str(PRECISION),
        "--process", "output", "interval", "every", "0.2ps", "psi", "type", fmt, "precision", str(PRECISION),
        "--process", "output", "final", "psi", "type", fmt, "precision", str(PRECISION),
        "--path", str(outdir),
    ]
    if zoned:
        for factor, x0, y0, x1, y1 in ZONES:
            cmd += ["--zone", factor, "cells", str(x0), str(y0), str(x1), str(y1)]
    outdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("PHOENIX failed:\n" + " ".join(cmd) + "\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
    return proc.stdout


def atlas_cores(outdir, level):
    """Cores of a level from the debug dump: {zone: array[h, w]}."""
    ring, blocks = 0, []
    for line in (outdir / f"level{level}_blocks.txt").read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "ring":
            ring = int(parts[1])
        elif parts[0].isdigit():
            blocks.append(tuple(int(v) for v in parts[:5]))
    atlas = np.load(outdir / f"level{level}_psi.npy")
    return {zone: atlas[oy + ring: oy + ring + h, ox + ring: ox + ring + w] for zone, ox, oy, w, h in blocks}


def gaussian_form(base, x, y):
    """Finds which Gaussian convention the envelope uses by matching the base initial state; returns a function (x, y) -> psi."""
    xx, yy = np.meshgrid(x, y)
    r2 = ((xx - POS[0]) ** 2 + (yy - POS[1]) ** 2)
    best = None
    for denominator in (WIDTH ** 2, 2 * WIDTH ** 2, 0.5 * WIDTH ** 2, 4 * WIDTH ** 2):
        err = np.max(np.abs(np.exp(-r2 / denominator) - base))
        if best is None or err < best[0]:
            best = (err, denominator)
    err, denominator = best
    if err > 1e-6:
        raise AssertionError(f"initial envelope does not match a Gaussian (best error {err:.2e})")
    return lambda px_, py_: np.exp(-((px_ - POS[0]) ** 2 + (py_ - POS[1]) ** 2) / denominator)


def check_zoned(exe, work, fmt, backend):
    """Runs the zoned case in @p fmt and returns the loaded final and initial patches."""
    outdir = work / f"zoned_{fmt}"
    run(exe, outdir, fmt, backend)
    ext = "npz" if fmt == "npy" else "txt"
    initial = outdir / f"initial_psi.patches.{ext}"
    final = outdir / f"psi.patches.{ext}"
    for f in (initial, final):
        assert f.is_file(), f"missing {f}"
    frames = sorted((outdir / "matrices").rglob(f"psi_*.patches.{ext}"))
    assert frames, "no interval patch file written"
    for frame in frames:
        assert frame.with_name(frame.name.replace(".patches." + ext, "." + fmt)).is_file(), f"{frame} has no matrix file next to it"
    return outdir, px.load_patches(initial), px.load_patches(final), frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--work", default=str(pathlib.Path(tempfile.gettempdir()) / "phoenix_zone_patches"))
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    shutil.rmtree(work, ignore_errors=True)

    npy_dir, npy_initial, npy_final, npy_frames = check_zoned(args.exe, work, "npy", args.backend)
    txt_dir, txt_initial, txt_final, txt_frames = check_zoned(args.exe, work, "txt", args.backend)

    assert [p.level for p in npy_final.patches] == [1, 2] and [p.zone for p in npy_final.patches] == [0, 1]
    assert len(npy_frames) == len(txt_frames)
    assert abs(npy_final.t - STEPS * DT) < 1e-9, npy_final.t
    for level in (1, 2):
        cores = atlas_cores(npy_dir, level)
        for patch in npy_final.level(level):
            assert np.array_equal(patch.data, cores[patch.zone]), f"level {level} zone {patch.zone}: patches differ from the atlas dump"
        assert npy_final.level(level)[0].dx == DX0 / 2 ** level

    scale = max(float(np.max(np.abs(p.data))) for p in npy_final.patches)
    worst_txt = 0.0
    for a, b in zip(npy_final.patches, txt_final.patches):
        assert a.base_rect == b.base_rect and a.cell_origin == b.cell_origin and a.x_origin == b.x_origin
        worst_txt = max(worst_txt, float(np.max(np.abs(a.data - b.data))) / scale)
    assert worst_txt < 10 ** (-(PRECISION - 2)), worst_txt

    base = np.load(npy_dir / "initial_psi.npy")
    nodes = -LENGTH / 2 + DX0 * np.arange(N)
    analytic = gaussian_form(base.real, nodes, nodes)
    worst_coord = 0.0
    for patch in npy_initial.patches:
        xx, yy = np.meshgrid(patch.x, patch.y)
        worst_coord = max(worst_coord, float(np.max(np.abs(patch.data - analytic(xx, yy)))))
    assert worst_coord < 1e-12, f"initial patches differ from the analytic envelope by {worst_coord:.2e}"

    manifest = json.loads((npy_dir / "manifest.json").read_text())
    listed = set(manifest["outputs"]["patches"])
    assert {"initial_psi.patches.npz", "psi.patches.npz"} <= listed and len(listed) == 2 + len(npy_frames), listed
    assert [(z["level"], z["x0"], z["y0"], z["x1"], z["y1"]) for z in manifest["zones"]] == [(1, 24, 24, 72, 72), (2, 36, 36, 60, 60)]

    plain = work / "plain_npy"
    run(args.exe, plain, "npy", args.backend, zoned=False)
    stray = [p.name for p in plain.rglob("*") if ".patches." in p.name]
    assert not stray, stray
    assert "patches" not in json.loads((plain / "manifest.json").read_text())["outputs"]

    print(f"patches: final == atlas cores bit for bit, txt vs npy {worst_txt:.2e}, coordinates vs analytic {worst_coord:.2e}, "
          f"{len(npy_frames)} interval frames, manifest ok, no patches without zones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
