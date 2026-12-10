"""Analysis and figures of B3 (see b3.py): reads the dumps written by `b3.py acc` and the timing JSON, writes
results/metrics_<precision>.json, results/tables.md and figs/*.png.

Conventions: arrays are [row, column] = [y, x]; the base node i sits at X0 + (i + 1/2) dx0 with X0 = -N dx0 / 2, level-l cell g at
X0 + (g + 1/2) dx0 / 2^l (the cell edges are X0 + g dx0 / 2^l).  A refined base is the composite: every base cell holds what the solver's
restriction wrote into it (fourth-order kernel (-1, 9, 9, -1) / 16 per axis for a non-stochastic run), so the composite base is compared with
the uniform fine reference restricted with the same kernel applied level by level.  The block mean is evaluated alongside.
"""
import json
import pathlib
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import b3  # noqa: E402

FIGS = b3.HERE / "figs"
X0 = -b3.PERIOD / 2
LEVEL_COLOR = {1: "#e69f00", 2: "#d55e00", 3: "#cc79a7"}
CFG_COLOR = {"base": "#555555", "x2": "#0072b2", "x4": "#009e73", "x8": "#d55e00", "fine2": "#56b4e9", "fine4": "#66c2a5", "fine8": "#000000"}


def load_psi(path):
    """Complex [row, col] array of an .npy dump."""
    return np.load(path)


def restrict4(f):
    """One fourth-order restriction step (periodic): taps -1..2 around the first child, weights (-1, 9, 9, -1) / 16 per axis."""
    for ax in (0, 1):
        g = (-np.roll(f, 1, ax) + 9 * f + 9 * np.roll(f, -1, ax) - np.roll(f, -2, ax)) / 16
        f = g[::2] if ax == 0 else g[:, ::2]
    return f


def restrict_mean(f):
    """One block-mean restriction step (2 x 2 children)."""
    return 0.25 * (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2])


def to_base(f, levels, kind="o4"):
    """Restrict a fine field to the base grid, level by level like the solver."""
    for _ in range(levels):
        f = restrict4(f) if kind == "o4" else restrict_mean(f)
    return f


def rel(a, b, mask=None):
    """Relative L2 difference of two arrays (optionally on a boolean mask)."""
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def parse_blocks(path):
    """(ring, [(zone, ox, oy, w, h, gx0, gy0), ...]) of a level<l>_blocks.txt."""
    ring, blocks = 0, []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("ring"):
            ring = int(line.split()[1])
        elif re.match(r"^\d+( -?\d+){6}$", line.strip()):
            blocks.append(tuple(int(v) for v in line.split()))
    return ring, blocks


def zone_cores(run_dir, level):
    """List of dict(psi=core array, gx0, gy0, w, h) of every zone core of a level in a zone run directory."""
    d = pathlib.Path(run_dir)
    ring, blocks = parse_blocks(d / f"level{level}_blocks.txt")
    atlas = load_psi(d / f"level{level}_psi.npy")
    return [dict(psi=atlas[oy + ring: oy + ring + h, ox + ring: ox + ring + w], gx0=gx0, gy0=gy0, w=w, h=h, zone=z)
            for z, ox, oy, w, h, gx0, gy0 in blocks]


def ref_window(ref, core):
    """The part of a uniform fine field at the cells of a zone core (periodic wrap)."""
    n = ref.shape[0]
    rows = (core["gy0"] + np.arange(core["h"])) % n
    cols = (core["gx0"] + np.arange(core["w"])) % n
    return ref[np.ix_(rows, cols)]


def composite_on_fine(base, run_dir, factor):
    """Composite of base and level cores painted on the fine lattice (cell g of level l covers 2^(L-l) fine cells), L = log2(factor)."""
    nl = int(np.log2(factor))
    n = base.shape[0] * factor
    img = np.kron(base, np.ones((factor, factor)))
    for level in range(1, nl + 1):
        s = factor >> level
        for c in zone_cores(run_dir, level):
            rows = ((c["gy0"] * s) + np.arange(c["h"] * s)) % n
            cols = ((c["gx0"] * s) + np.arange(c["w"] * s)) % n
            img[np.ix_(rows, cols)] = np.kron(c["psi"], np.ones((s, s)))
    return img


def footprint_mask(run_dir, level, n_base):
    """Boolean base-cell mask of the cores of the zones of @p level (level cells -> base cells)."""
    m = np.zeros((n_base, n_base), bool)
    for c in zone_cores(run_dir, level):
        s = 2 ** level
        rows = (c["gy0"] // s + np.arange(-(-c["h"] // s))) % n_base
        cols = (c["gx0"] // s + np.arange(-(-c["w"] // s))) % n_base
        m[np.ix_(rows, cols)] = True
    return m


def vortices(psi, dx, gx0=0, gy0=0, periodic=True):
    """Vortices of a complex field: list of (x, y, charge) with the charge in the pulse convention (charge = - plaquette winding).

    The position is the zero of the bilinear interpolant of Re and Im inside the plaquette with a winding (Newton from its centre),
    in physical coordinates for cells of size dx with global cell offset (gx0, gy0).
    """
    ph = np.angle(psi)

    def dph(a, b):
        return (b - a + np.pi) % (2 * np.pi) - np.pi

    p00, p01, p11, p10 = ph[:-1, :-1], ph[:-1, 1:], ph[1:, 1:], ph[1:, :-1]
    if periodic:
        ph2 = np.pad(ph, ((0, 1), (0, 1)), mode="wrap")
        p00, p01, p11, p10 = ph2[:-1, :-1], ph2[:-1, 1:], ph2[1:, 1:], ph2[1:, :-1]
        z = np.pad(psi, ((0, 1), (0, 1)), mode="wrap")
    else:
        z = psi
    w = (dph(p00, p01) + dph(p01, p11) + dph(p11, p10) + dph(p10, p00)) / (2 * np.pi)
    out = []
    for r, c in zip(*np.nonzero(np.abs(w) > 0.5)):
        corners = np.array([z[r, c], z[r, c + 1], z[r + 1, c], z[r + 1, c + 1]])
        s = t = 0.5
        for _ in range(12):
            wgt = np.array([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t])
            dws = np.array([-(1 - t), (1 - t), -t, t])
            dwt = np.array([-(1 - s), -s, (1 - s), s])
            f = wgt @ corners
            js, jt = dws @ corners, dwt @ corners
            jac = np.array([[js.real, jt.real], [js.imag, jt.imag]])
            if abs(np.linalg.det(jac)) < 1e-300:
                break
            ds, dt = np.linalg.solve(jac, [-f.real, -f.imag])
            s, t = float(np.clip(s + ds, -0.5, 1.5)), float(np.clip(t + dt, -0.5, 1.5))
            if abs(ds) + abs(dt) < 1e-12:
                break
        x = X0 + (gx0 + c + s + 0.5) * dx
        y = X0 + (gy0 + r + t + 0.5) * dx
        out.append((x, y, -int(round(w[r, c]))))
    return out


def track(fields, seeds, wrap=None):
    """Follow vortices: fields = [(t, [(x, y, q)...])], seeds = [(x, y, q)]; returns {k: [(t, x, y) or None]} nearest same-charge vortex per step."""
    wrap = wrap or b3.PERIOD
    res = {str(k): [] for k in range(len(seeds))}
    prev = [(x, y) for x, y, _ in seeds]
    for t, vs in fields:
        for k, (_, _, q) in enumerate(seeds):
            cand = [(x, y) for x, y, qq in vs if qq == q]
            if not cand:
                res[str(k)].append((t, None, None))
                continue
            d = [np.hypot((x - prev[k][0] + wrap / 2) % wrap - wrap / 2, (y - prev[k][1] + wrap / 2) % wrap - wrap / 2) for x, y in cand]
            i = int(np.argmin(d))
            if d[i] > 3.0:
                res[str(k)].append((t, None, None))
                continue
            prev[k] = cand[i]
            res[str(k)].append((t, *cand[i]))
    return res


def radial_profile(img, factor, centre, rmax=6.0, nb=15):
    """Azimuthal mean of |psi|^2 of a fine-lattice image around @p centre = (x, y), bins of rmax / nb."""
    n = img.shape[0]
    dx = b3.DX0 / factor
    xs = X0 + (np.arange(n) + 0.5) * dx
    dxs = (xs[None, :] - centre[0] + b3.PERIOD / 2) % b3.PERIOD - b3.PERIOD / 2
    dys = (xs[:, None] - centre[1] + b3.PERIOD / 2) % b3.PERIOD - b3.PERIOD / 2
    r = np.hypot(dxs, dys)
    n2 = np.abs(img) ** 2
    edges = np.linspace(0, rmax, nb + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb)
    sums = np.bincount(idx[ok], n2.ravel()[ok], nb)
    cnt = np.bincount(idx[ok], minlength=nb)
    return 0.5 * (edges[1:] + edges[:-1]), sums / np.maximum(cnt, 1)


def traj_fields(run_dir, factor, tmin=0.0):
    """(t, psi) pairs of the `at` dumps of a run directory, sorted."""
    return sorted((t, p) for t, p in b3.snapshot_files(run_dir).items())


def norm(psi, dx):
    """Total norm sum |psi|^2 dx^2."""
    return float(np.sum(np.abs(psi) ** 2) * dx * dx)


def set_scenario(sc):
    """Select the base grid of scenario @p sc (b3.use_scenario) and the matching coordinate origin X0."""
    global X0
    b3.use_scenario(sc)
    X0 = -b3.PERIOD / 2


def analyze_scenario(sc, precision, meta):
    """All metrics of one scenario; returns a JSON-able dict."""
    set_scenario(sc)
    res = {"times": b3.TIMES, "traj_times": b3.TRAJ_TIMES}
    refs = {f: dict(b3.snapshot_files(meta[f"{sc}_fine{f}"]["dir"])) for f in b3.FACTORS}
    base_files = b3.snapshot_files(meta[f"{sc}_base"]["dir"])
    seeds = b3.SCENARIOS[sc]
    seeds = [(x, y, q) for x, y, q in seeds]

    def at(files, t):
        k = min(files, key=lambda s: abs(s - t))
        assert abs(k - t) < 0.05, (t, k)
        return load_psi(files[k])

    # reference cores (finest fine reference) over the trajectory times
    ref8 = [(t, vortices(at(refs[8], t), b3.DX0 / 8)) for t in b3.TRAJ_TIMES]
    res["tracks"] = {"fine8": track(ref8, seeds)}
    res["norm"] = {"fine8": [norm(at(refs[8], t), b3.DX0 / 8) for t in b3.TRAJ_TIMES]}
    res["nvortices"] = {"fine8": [[sum(1 for v in vs if v[2] > 0), sum(1 for v in vs if v[2] < 0)] for _, vs in ref8]}
    base_fields = [(t, at(base_files, t)) for t in b3.TRAJ_TIMES]
    res["tracks"]["base"] = track([(t, vortices(p, b3.DX0)) for t, p in base_fields], seeds)
    res["norm"]["base"] = [norm(p, b3.DX0) for _, p in base_fields]
    res["nvortices"]["base"] = [[sum(1 for v in vortices(p, b3.DX0) if v[2] > 0), sum(1 for v in vortices(p, b3.DX0) if v[2] < 0)] for _, p in base_fields]
    for f in b3.FACTORS:
        nl = int(np.log2(f))
        cfg = f"x{f}"
        zm = meta[f"{sc}_{cfg}"]
        zfiles = b3.snapshot_files(zm["traj"]["dir"])
        fine_traj = [(t, at(refs[f], t)) for t in b3.TRAJ_TIMES]
        res["norm"][f"fine{f}"] = [norm(p, b3.DX0 / f) for _, p in fine_traj]
        res["norm"][cfg] = [norm(at(zfiles, t), b3.DX0) for t in b3.TRAJ_TIMES]
        z_tr = [(t, vortices(at(zfiles, t), b3.DX0)) for t in b3.TRAJ_TIMES]
        res["tracks"][f"{cfg}_base"] = track(z_tr, seeds)
        fine_v = [(t, vortices(p, b3.DX0 / f)) for t, p in fine_traj]
        res["tracks"][f"fine{f}"] = track(fine_v, seeds)
        res["nvortices"][f"fine{f}"] = [[sum(1 for v in vs if v[2] > 0), sum(1 for v in vs if v[2] < 0)] for _, vs in fine_v]
        res["tracks"][f"fine{f}_restricted"] = track([(t, vortices(to_base(p, nl), b3.DX0)) for t, p in fine_traj], seeds)
        res["nvortices"][cfg] = [[sum(1 for v in vs if v[2] > 0), sum(1 for v in vs if v[2] < 0)] for _, vs in z_tr]
        # base errors (composite base vs fine restricted), 20 times
        e = {k: [] for k in ["all", "fz", "oz", "all_abs", "all_n", "all_blk", "base_all", "base_fz", "base_oz", "base_all_abs", "base_all_n", "ref8_all", "x_vs8_all"]}
        fz = footprint_mask(zm[f"final_{b3.T_MAX:g}"]["dir"], nl, b3.N0)
        oz = footprint_mask(zm[f"final_{b3.T_MAX:g}"]["dir"], 1, b3.N0)
        for (t, pf), (_, pb) in zip(fine_traj, base_fields):
            r4 = to_base(pf, nl)
            rb = to_base(pf, nl, "mean")
            z = at(zfiles, t)
            e["all"].append(rel(z, r4))
            e["fz"].append(rel(z, r4, fz))
            e["oz"].append(rel(z, r4, oz))
            e["all_abs"].append(rel(np.abs(z), np.abs(r4)))
            e["all_n"].append(rel(np.abs(z) ** 2, np.abs(r4) ** 2))
            e["all_blk"].append(rel(z, rb))
            e["base_all"].append(rel(pb, r4))
            e["base_fz"].append(rel(pb, r4, fz))
            e["base_oz"].append(rel(pb, r4, oz))
            e["base_all_abs"].append(rel(np.abs(pb), np.abs(r4)))
            e["base_all_n"].append(rel(np.abs(pb) ** 2, np.abs(r4) ** 2))
            r8 = to_base(at(refs[8], t), 3)
            e["ref8_all"].append(rel(r4, r8))
            e["x_vs8_all"].append(rel(z, r8))
        res[f"err_{cfg}"] = e
        # finest level vs reference at the snapshot times, from the final dumps
        fin = {"psi": [], "abs": [], "n": [], "base_psi_fz": [], "cores": []}
        prof = {}
        for t in b3.TIMES:
            d = zm[f"final_{t:g}"]["dir"]
            num = den = numa = dena = numn = denn = 0.0
            for c in zone_cores(d, nl):
                rw = ref_window(at(refs[f], t), c)
                num += np.sum(np.abs(c["psi"] - rw) ** 2)
                den += np.sum(np.abs(rw) ** 2)
                numa += np.sum((np.abs(c["psi"]) - np.abs(rw)) ** 2)
                dena += np.sum(np.abs(rw) ** 2)
                numn += np.sum((np.abs(c["psi"]) ** 2 - np.abs(rw) ** 2) ** 2)
                denn += np.sum(np.abs(rw) ** 4)
            fin["psi"].append(float(np.sqrt(num / den)))
            fin["abs"].append(float(np.sqrt(numa / dena)))
            fin["n"].append(float(np.sqrt(numn / denn)))
            vs = []
            for c in zone_cores(d, nl):
                vs += vortices(c["psi"], b3.DX0 / f, c["gx0"], c["gy0"], periodic=False)
            fin["cores"].append([list(v) for v in vs])
        ref_tr = {int(round(p[0])): p for p in res["tracks"][f"fine{f}"]["0"]}
        fin["core_err"] = []
        for i, t in enumerate(b3.TIMES):
            rp = ref_tr[int(round(t))]
            cand = [np.hypot(c[0] - rp[1], c[1] - rp[2]) for c in fin["cores"][i] if c[2] == seeds[0][2]] if rp[1] is not None else []
            fin["core_err"].append(float(min(cand)) if cand else None)
        res[f"finest_{cfg}"] = fin
        # radial profiles at t_max around the tracked core of the first seed
        t = b3.T_MAX
        d = zm[f"final_{t:g}"]["dir"]
        comp = composite_on_fine(load_psi(pathlib.Path(d) / "psi.npy"), d, f)
        ref = at(refs[f], t)
        centre = res["tracks"][f"fine{f}"]["0"][-1][1:]
        if None not in centre:
            r, n_ref = radial_profile(ref, f, centre)
            _, n_z = radial_profile(comp, f, centre)
            _, n_b = radial_profile(np.kron(at(base_files, t), np.ones((f, f))), f, centre)
            prof[cfg] = dict(r=r.tolist(), ref=n_ref.tolist(), zone=n_z.tolist(), base=n_b.tolist(), centre=list(centre))
            # composite-on-fine-lattice error in the finest footprint (box +-2 um around the first seed)
            xs = X0 + (np.arange(comp.shape[0]) + 0.5) * b3.DX0 / f
            box = (np.abs(xs[None, :] - seeds[0][0]) < 2.0) & (np.abs(xs[:, None] - seeds[0][1]) < 2.0)
            res[f"box_{cfg}"] = dict(zone=rel(comp, ref, box), base_nearest=rel(np.kron(at(base_files, t), np.ones((f, f))), ref, box))
        res[f"profile_{cfg}"] = prof.get(cfg)
    return res


def fmt(v, p=2):
    return "-" if v is None else f"{v:.{p}e}"


def timing_scenarios(tm):
    """Scenario labels (S1, S2, S1c, S1z = S1 with zero boundary) present in a timing dict, in key order."""
    return list(dict.fromkeys(k.rsplit("_", 1)[0] for k in tm))


def tables(precision, M, timing):
    """Markdown tables (accuracy, cores, norm, vortex counts, runtime) of all scenarios."""
    out = []
    idx = [b3.TRAJ_TIMES.index(t) for t in b3.TIMES]
    head = "| " + " | ".join(f"{t:g} ps" for t in b3.TIMES) + " |"
    sep = "| --- |" + " ---: |" * len(b3.TIMES)
    for sc, m in M.items():
        out.append(f"### {sc} accuracy at t = {b3.T_MAX:g} ps ({precision}): relative L2 error of psi against the uniform fine run of the same factor\n")
        out.append("| factor | base, no zones (whole domain) | zones, composite base (whole domain) | base, no zones (finest-zone footprint) | zones, composite base (finest-zone footprint) | finest level cells | zones (whole domain), block-mean reference | fine run vs fine x8 (whole domain) |")
        out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for f in b3.FACTORS:
            e = m[f"err_x{f}"]
            out.append(f"| x{f} | {fmt(e['base_all'][-1])} | {fmt(e['all'][-1])} | {fmt(e['base_fz'][-1])} | {fmt(e['fz'][-1])} | {fmt(m[f'finest_x{f}']['psi'][-1])} | {fmt(e['all_blk'][-1])} | {fmt(e['ref8_all'][-1])} |")
        out.append("")
        out.append(f"### {sc} error against time (relative L2 of psi; reference = fine run of the same factor)\n")
        out.append("| factor | quantity |" + head[1:])
        out.append(sep.replace("| --- |", "| --- | --- |", 1))
        for f in b3.FACTORS:
            e = m[f"err_x{f}"]
            for lab, key in [("base, whole domain", "base_all"), ("zones, whole domain", "all"), ("base, finest-zone footprint", "base_fz"), ("zones, finest-zone footprint", "fz"),
                             ("base, x2-zone footprint", "base_oz"), ("zones, x2-zone footprint", "oz")]:
                out.append(f"| x{f} | {lab} | " + " | ".join(fmt(e[key][i]) for i in idx) + " |")
            out.append(f"| x{f} | finest level cells | " + " | ".join(fmt(v) for v in m[f"finest_x{f}"]["psi"]) + " |")
            out.append(f"| x{f} | finest level cells, |psi| | " + " | ".join(fmt(v) for v in m[f"finest_x{f}"]["abs"]) + " |")
            out.append(f"| x{f} | finest level cells, density | " + " | ".join(fmt(v) for v in m[f"finest_x{f}"]["n"]) + " |")
            out.append(f"| x{f} | zones vs fine x8, whole domain | " + " | ".join(fmt(e["x_vs8_all"][i]) for i in idx) + " |")
        out.append("")
        out.append(f"### {sc} core position error [um] of the first vortex (charge {b3.SCENARIOS[sc][0][2]:+d}) against the fine run of the same factor\n")
        out.append("| factor | quantity |" + head[1:])
        out.append(sep.replace("| --- |", "| --- | --- |", 1))

        def pos(tr, t):
            for p in tr:
                if abs(p[0] - t) < 1e-6:
                    return None if p[1] is None else np.array(p[1:])

        def dist(a, b):
            return None if a is None or b is None else float(np.hypot(*(a - b)))

        for f in b3.FACTORS:
            rf, rr = m["tracks"][f"fine{f}"]["0"], m["tracks"][f"fine{f}_restricted"]["0"]
            out.append(f"| x{f} | base without zones (vs fine run) | " + " | ".join(fmt(dist(pos(m["tracks"]["base"]["0"], t), pos(rf, t))) for t in b3.TIMES) + " |")
            out.append(f"| x{f} | zones, composite base (vs restricted fine run) | " + " | ".join(fmt(dist(pos(m["tracks"][f"x{f}_base"]["0"], t), pos(rr, t))) for t in b3.TIMES) + " |")
            out.append(f"| x{f} | zones, finest level (vs fine run) | " + " | ".join(fmt(v) for v in m[f"finest_x{f}"]["core_err"]) + " |")
        out.append("")
        n8 = np.array(m["norm"]["fine8"])
        out.append(f"### {sc} norm and vortex content\n")
        out.append("| run | norm at t=1 ps | norm at 20 ps | relative drift of the norm 1 -> 20 ps | norm difference to the matching fine run at 20 ps | max over time of that difference | vortices (+,-) at 20 ps |")
        out.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for key, ref in [("fine8", "fine8"), ("base", "fine8"), ("x2", "fine2"), ("x4", "fine4"), ("x8", "fine8"), ("fine2", "fine2"), ("fine4", "fine4")]:
            v, r = np.array(m["norm"][key]), np.array(m["norm"][ref])
            d = (v - r) / r
            out.append(f"| {key} | {v[0]:.2f} | {v[-1]:.2f} | {(v[-1] - v[0]) / v[0]:+.2e} | {d[-1]:+.2e} | {np.max(np.abs(d)):.2e} | {m['nvortices'].get(key, [[None, None]])[-1]} |")
        out.append("(`base` is compared with fine x8, a zone run with its own fine run; the norm of a zone run is that of the composite base.)\n")
        out.append(f"### {sc} error in a 4 um box around the first pulse centre on the finest lattice at t = {b3.T_MAX:g} ps\n")
        out.append("| factor | zones (levels painted on the fine lattice) | base without zones, nearest-cell upsampling |")
        out.append("| --- | ---: | ---: |")
        for f in b3.FACTORS:
            bx = m.get(f"box_x{f}")
            if bx:
                out.append(f"| x{f} | {fmt(bx['zone'])} | {fmt(bx['base_nearest'])} |")
        out.append("")
    for prec, tm in timing.items():
        out.append(f"### Runtime to t = {b3.T_MAX:g} ps, {prec}, median of {len(next(iter(tm.values()))['runtime_all'])} interleaved rounds\n")
        out.append("| scenario | config | solver steps | solver time [s] (range) | us per base step | speed-up vs uniform fine of the same factor (median; best round) | cost vs uniform base (median) | process wall [s] |")
        out.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
        for sc in timing_scenarios(tm):
            base = tm[f"{sc}_base"]["runtime_median"]
            for cfg in ["base", "x2", "fine2", "x4", "fine4", "x8", "fine8"]:
                if f"{sc}_{cfg}" not in tm:
                    continue
                r = tm[f"{sc}_{cfg}"]
                fine = tm.get(f"{sc}_fine{cfg[1:]}") if cfg.startswith("x") else None
                su = f"{fine['runtime_median'] / r['runtime_median']:.1f}x ({min(fine['runtime_all']) / min(r['runtime_all']):.1f}x)" if fine else "-"
                out.append(f"| {sc} | {cfg} | {r['solver_steps']} | {r['runtime_median']:.2f} ({min(r['runtime_all']):.2f}-{max(r['runtime_all']):.2f}) | "
                           f"{r['runtime_median'] / r['base_steps'] * 1e6:.0f} | {su} | {r['runtime_median'] / base:.1f}x | {r['wall_median']:.1f} |")
        out.append("")
    return "\n".join(out)


def analyze(precision="fp64"):
    """Run the whole analysis for one precision (needs the dumps of `b3.py acc`)."""
    meta = json.loads((b3.RESULTS / f"acc_{precision}.json").read_text(encoding="utf-8"))
    M = {sc: analyze_scenario(sc, precision, meta) for sc in b3.SCENARIOS if f"{sc}_fine8" in meta}
    (b3.RESULTS / f"metrics_{precision}.json").write_text(json.dumps(M), encoding="utf-8")
    timing = {}
    for p in ("fp64", "fp32"):
        for f in sorted(b3.RESULTS.glob(f"timing_{p}*.json")):
            timing.setdefault(p, {}).update(json.loads(f.read_text(encoding="utf-8")))
    (b3.RESULTS / "tables.md").write_text(tables(precision, M, timing), encoding="utf-8")
    import b3_figs
    b3_figs.make(precision, M, meta, timing)
