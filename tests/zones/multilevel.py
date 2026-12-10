"""NumPy reference for nested, locally refined zones (phase 0 of the supersampling-zone plan).

Equation (dimensionless, hbar = m = 1), optional terms switched by `Phys`:

    d psi/dt = i/2 lap psi - i g (|psi|^2 - s/dV) psi - gamma_c/2 psi + (R n/2 - i g_r n) psi
    d n/dt   = -(gamma_r + R (|psi|^2 - s/dV)) n + pump
    noise    : psi += dW sqrt((R n + gamma_c) / (4 dV)) after every step, Re/Im dW with variance dt

with s = 1 when noise is on and 0 otherwise.

Geometry: level 0 is a periodic base grid with N0 x N0 cells of size dx0 = length / N0. Level l has
dx_l = dx0 / 2^l and dt_l = dt0 / 4^l, cell-centred (cell g of level l covers [g, g+1) dx_l, centre at
-length/2 + (g + 1/2) dx_l). A zone is a rectangle of base cells (end exclusive) plus a level.

Atlas: all zones of one level are packed into one dense array along its second axis. Each zone owns a
block of its core plus a ring of width `ring` on every side. The Runge-Kutta step is applied to the whole
atlas with zero outside, exactly as a GPU kernel would. Every atlas cell knows its global cell on the
periodic level grid, so transfers are driven by integer index tables plus weights.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional

import numpy as np

import coupling

SUBSTEPS = 4


class Zone(NamedTuple):
    """Rectangle of base cells [x0, x1) x [y0, y1) refined to `level` (resolution 2^level)."""
    level: int
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class Phys:
    """Physical parameters. `reservoir` activates n, `pump(X, Y)` is a real envelope on cell centres."""
    g: float = 1.0
    gamma_c: float = 0.0
    gamma_r: float = 0.0
    R: float = 0.0
    g_r: float = 0.0
    noise: bool = False
    reservoir: bool = False
    pump: Optional[Callable] = None


def ring_width(stages=4, radius=1):
    """Ring width that keeps contamination from the atlas block edge out of the core for one superstep.

    Each of the SUBSTEPS fine steps spreads errors by `stages * radius` cells; two further cells cover the
    restriction and interpolation stencils.
    """
    return SUBSTEPS * stages * radius + 2


def laplacian(u, h, periodic):
    """5-point Laplacian, periodic or with zero outside."""
    p = np.zeros((u.shape[0] + 2, u.shape[1] + 2), u.dtype)
    p[1:-1, 1:-1] = u
    if periodic:
        p[0, 1:-1] = u[-1]
        p[-1, 1:-1] = u[0]
        p[1:-1, 0] = u[:, -1]
        p[1:-1, -1] = u[:, 0]
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * u) / (h * h)


def _lin(x, c, k):
    return None if x is None else x + c * k


class Hierarchy:
    """Base grid plus nested zones, advanced by recursive supersteps.

    Args:
        n0: base cells per axis (periodic).
        length: domain size, so dx0 = length / n0.
        dt0: base time step; level l uses dt0 / 4^l.
        zones: list of `Zone`. Overlap and touching are allowed. Core cells shared by overlapping zones are
            owned by the first zone in the list.
        phys: `Phys` parameters.
        restrict: "mean" (2x2 block mean) or "o4" (4th order, weights -1/16, 9/16, 9/16, -1/16 per axis).
        ring: ring width; defaults to `ring_width()`.
        restrict_all_copies: write restricted values to every atlas copy of a covered parent cell (the
            correct behaviour); False writes only to the owner and exists to demonstrate the failure.
        zero_unused: zero atlas cells that belong to no block at every fill.
        detail: add detail noise eta - P(Rm(eta)) to ring cells interpolated from the parent.
        seed: seed of the random generator.
    """

    def __init__(self, n0, length, dt0, zones=(), phys=None, restrict="mean", ring=None,
                 restrict_all_copies=True, zero_unused=True, detail=False, seed=0):
        self.n0, self.length, self.dt0 = n0, length, dt0
        self.phys = phys or Phys()
        self.ring = ring_width() if ring is None else ring
        self.restrict_all_copies = restrict_all_copies
        self.zero_unused = zero_unused
        self.detail = detail
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        right = coupling.weights(3)[1]
        self.interp_offs = np.array(right[0])
        self.interp_left_offs = -self.interp_offs
        wv = np.asarray(right[1])
        self.interp_w = np.outer(wv, wv).ravel()
        if restrict == "mean":
            self.rest_offs, w1 = np.array([0, 1]), np.array([.5, .5])
        else:
            self.rest_offs, w1 = np.array([-1, 0, 1, 2]), np.array([-1, 9, 9, -1]) / 16
        self.rest_w = np.outer(w1, w1).ravel()
        self.zones = list(zones)
        self.levels = self._build(self.zones)

    def _layout(self, l, zones):
        s, n = 2 ** l, self.n0 * 2 ** l
        lev = SimpleNamespace(l=l, n=n, dx=self.length / n, dt=self.dt0 / 4 ** l, blocks=[])
        if l == 0:
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            lev.gx, lev.gy = gx, gy
            lev.used = np.ones((n, n), bool)
            lev.owned = np.ones((n, n), bool)
            lev.owner_flat = np.arange(n * n).reshape(n, n)
        else:
            r = self.ring
            zs = [z for z in zones if z.level == l]
            dims = [((z.x1 - z.x0) * s, (z.y1 - z.y0) * s) for z in zs]
            ax = max(w for w, _ in dims) + 2 * r
            ay = sum(h + 2 * r for _, h in dims)
            gx = np.full((ax, ay), -1)
            gy = np.full((ax, ay), -1)
            owner = np.full((n, n), -1)
            oy = 0
            for z, (w, h) in zip(zs, dims):
                gx[:w + 2 * r, oy:oy + h + 2 * r] = ((z.x0 * s - r + np.arange(w + 2 * r)) % n)[:, None]
                gy[:w + 2 * r, oy:oy + h + 2 * r] = ((z.y0 * s - r + np.arange(h + 2 * r)) % n)[None, :]
                lev.blocks.append((z, 0, oy, w, h))
                gxs = (z.x0 * s + np.arange(w)) % n
                gys = (z.y0 * s + np.arange(h)) % n
                flat = (r + np.arange(w))[:, None] * ay + (oy + r + np.arange(h))[None, :]
                cur = owner[np.ix_(gxs, gys)]
                owner[np.ix_(gxs, gys)] = np.where(cur < 0, flat, cur)
                oy += h + 2 * r
            lev.gx, lev.gy, lev.owner_flat = gx, gy, owner
            lev.used = gx >= 0
            lev.owned = np.zeros(gx.shape, bool)
            lev.owned.reshape(-1)[owner[owner >= 0]] = True
        ux = np.where(lev.used, lev.gx * n + lev.gy, -1)
        uniq, inv = np.unique(ux[lev.used], return_inverse=True)
        lev.uid = np.zeros(lev.gx.shape, np.int64)
        lev.uid[lev.used] = inv
        lev.nuniq = len(uniq)
        lev.x = np.where(lev.used, -self.length / 2 + (lev.gx + .5) * lev.dx, 0.0)
        lev.y = np.where(lev.used, -self.length / 2 + (lev.gy + .5) * lev.dx, 0.0)
        lev.psi = np.zeros(gx.shape if l else (n, n), complex)
        lev.res = np.zeros(lev.psi.shape) if self.phys.reservoir else None
        pump = self.phys.pump
        lev.pump = pump(lev.x, lev.y) * lev.used if (pump and self.phys.reservoir) else 0.0
        return lev

    def _interp_src(self, par, cx, cy):
        """Flat parent-atlas indices (M, 16) of the bicubic stencil of child cells (cx, cy); -1 if uncovered."""
        px, py = cx // 2, cy // 2
        ox = np.where((cx % 2 == 1)[:, None], self.interp_offs, self.interp_left_offs)
        oy = np.where((cy % 2 == 1)[:, None], self.interp_offs, self.interp_left_offs)
        gxs = (px[:, None] + ox) % par.n
        gys = (py[:, None] + oy) % par.n
        return par.owner_flat[gxs[:, :, None], gys[:, None, :]].reshape(len(cx), 16)

    @staticmethod
    def _check(src, what):
        bad = int((src < 0).any(axis=1).sum()) if src.ndim == 2 else int((src < 0).sum())
        if bad:
            raise ValueError(f"nesting violated: {bad} cells of {what} read parent cells outside every parent core")

    def _tables(self, levels, l):
        lev, par = levels[l], levels[l - 1]
        gxf, gyf = lev.gx.reshape(-1), lev.gy.reshape(-1)
        tgt = np.flatnonzero(lev.used.reshape(-1) & ~lev.owned.reshape(-1))
        ow = lev.owner_flat[gxf[tgt], gyf[tgt]]
        lev.copy_dst, lev.copy_src = tgt[ow >= 0], ow[ow >= 0]
        lev.int_dst = tgt[ow < 0]
        lev.int_src = self._interp_src(par, gxf[lev.int_dst], gyf[lev.int_dst])
        self._check(lev.int_src, f"level {l} ring fill")
        lev.zero = np.flatnonzero(~lev.used.reshape(-1))
        cov = lev.owner_flat[0::2, 0::2]
        self._check(par.owner_flat[cov >= 0], f"level {l} restriction")
        pgx, pgy = par.gx.reshape(-1), par.gy.reshape(-1)
        pt = np.flatnonzero(par.used.reshape(-1))
        c = cov[pgx[pt], pgy[pt]]
        sel = c >= 0
        if not self.restrict_all_copies:
            sel &= par.owner_flat[pgx[pt], pgy[pt]] == pt
        lev.res_dst = pt[sel]
        bx, by = np.divmod(c[sel], lev.gx.shape[1])
        o = self.rest_offs
        lev.res_src = ((bx[:, None, None] + o[None, :, None]) * lev.gx.shape[1]
                       + by[:, None, None] + o[None, None, :]).reshape(len(bx), -1)

    def _build(self, zones):
        nlev = 1 + max([z.level for z in zones], default=0)
        for l in range(1, nlev):
            if not any(z.level == l for z in zones):
                raise ValueError(f"no zone on level {l}")
        levels = [self._layout(l, zones) for l in range(nlev)]
        for l in range(1, nlev):
            self._tables(levels, l)
        return levels

    def _detail_field(self, lev):
        """Global detail noise eta - P(Rm(eta)) on level `lev`, <|eta|^2> = 1/(2 dV)."""
        a = np.sqrt(0.25 / lev.dx ** 2)
        eta = a * (self.rng.standard_normal((lev.n, lev.n)) + 1j * self.rng.standard_normal((lev.n, lev.n)))
        return eta - coupling.prolong(coupling.restrict(eta, "mean"), 3)

    def fill(self, l):
        """Fill every non-owned cell of level l at the current time of level l-1."""
        lev, par = self.levels[l], self.levels[l - 1]
        for dst_arr, src_arr in ((lev.psi, par.psi), (lev.res, par.res)):
            if dst_arr is None:
                continue
            d, s = dst_arr.reshape(-1), src_arr.reshape(-1)
            if self.zero_unused:
                d[lev.zero] = 0
            vals = (s[lev.int_src] * self.interp_w).sum(axis=1)
            if self.detail and dst_arr is lev.psi:
                vals = vals + self._detail_field(lev)[lev.gx.reshape(-1)[lev.int_dst], lev.gy.reshape(-1)[lev.int_dst]]
            d[lev.int_dst] = vals
            d[lev.copy_dst] = d[lev.copy_src]

    def restrict(self, l):
        """Restrict level l into level l-1, writing every atlas copy of each covered parent cell."""
        lev, par = self.levels[l], self.levels[l - 1]
        for c_arr, p_arr in ((lev.psi, par.psi), (lev.res, par.res)):
            if c_arr is not None:
                p_arr.reshape(-1)[lev.res_dst] = (c_arr.reshape(-1)[lev.res_src] * self.rest_w).sum(axis=1)

    def _rhs(self, lev, psi, n):
        ph = self.phys
        dens = psi.real ** 2 + psi.imag ** 2
        if ph.noise:
            dens = dens - 1.0 / lev.dx ** 2
        dpsi = 0.5j * laplacian(psi, lev.dx, lev.l == 0) + (-1j * ph.g * dens - 0.5 * ph.gamma_c) * psi
        if n is None:
            return dpsi, None
        dpsi = dpsi + (0.5 * ph.R - 1j * ph.g_r) * n * psi
        return dpsi, -(ph.gamma_r + ph.R * dens) * n + lev.pump

    def step(self, l):
        """One RK4 step of level l over its whole atlas (zero outside), then the noise kick."""
        lev, ph, dt = self.levels[l], self.phys, self.levels[l].dt
        p0, n0 = lev.psi, lev.res
        a1, b1 = self._rhs(lev, p0, n0)
        a2, b2 = self._rhs(lev, p0 + dt / 2 * a1, _lin(n0, dt / 2, b1))
        a3, b3 = self._rhs(lev, p0 + dt / 2 * a2, _lin(n0, dt / 2, b2))
        a4, b4 = self._rhs(lev, p0 + dt * a3, _lin(n0, dt, b3))
        lev.psi = p0 + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        if n0 is not None:
            lev.res = n0 + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        if ph.noise:
            z = self.rng.standard_normal((2, lev.nuniq))
            dw = (z[0] + 1j * z[1])[lev.uid] * np.sqrt(dt) * lev.used
            rate = ph.gamma_c + (ph.R * lev.res if lev.res is not None else 0.0)
            lev.psi = lev.psi + dw * np.sqrt(np.maximum(rate, 0.0) / (4 * lev.dx ** 2))

    def superstep(self, l=0):
        """Advance level l by dt_l and all finer levels to the same time."""
        nxt = l + 1 < len(self.levels)
        if nxt:
            self.fill(l + 1)
        self.step(l)
        if nxt:
            for _ in range(SUBSTEPS):
                self.superstep(l + 1)
            self.restrict(l + 1)

    def run(self, nsteps, callback=None):
        """Advance `nsteps` base steps; `callback(self)` is called after each one."""
        for _ in range(nsteps):
            self.superstep(0)
            self.t += self.dt0
            if callback:
                callback(self)

    def sync_down(self):
        """Restrict from the finest level down so that parents under zones hold the composite."""
        for l in range(len(self.levels) - 1, 0, -1):
            self.restrict(l)

    def set_fields(self, psi_fn, res_fn=None):
        """Evaluate analytic fields on every level's cells (including rings), then synchronise."""
        for lev in self.levels:
            lev.psi = psi_fn(lev.x, lev.y).astype(complex) * lev.used
            if lev.res is not None and res_fn is not None:
                lev.res = res_fn(lev.x, lev.y) * lev.used
        self.sync_down()

    def set_base(self, base, base_res=None):
        """Set level 0 from an array and interpolate every finer core from its parent."""
        self.levels[0].psi = np.array(base, complex)
        if base_res is not None:
            self.levels[0].res = np.array(base_res, float)
        for l in range(1, len(self.levels)):
            self._interp_core(l, np.flatnonzero(self.levels[l].owned.reshape(-1)), False)

    def _interp_core(self, l, idx, detail):
        lev, par = self.levels[l], self.levels[l - 1]
        gx, gy = lev.gx.reshape(-1)[idx], lev.gy.reshape(-1)[idx]
        src = self._interp_src(par, gx, gy)
        self._check(src, f"level {l} core initialisation")
        for c_arr, p_arr in ((lev.psi, par.psi), (lev.res, par.res)):
            if c_arr is not None:
                vals = (p_arr.reshape(-1)[src] * self.interp_w).sum(axis=1)
                if detail and c_arr is lev.psi:
                    vals = vals + self._detail_field(lev)[gx, gy]
                c_arr.reshape(-1)[idx] = vals

    def set_zones(self, zones, detail=False):
        """Replace the zone list between supersteps, keeping data where the new core overlaps the old one.

        Newly covered core cells are interpolated from the (already rebuilt) parent level, optionally plus
        detail noise. Rings are left zero and are filled at the next superstep. `levels[l].new_cells` lists
        the flat atlas indices of the newly covered core cells.
        """
        old = self.levels
        self.zones = list(zones)
        self.levels = self._build(self.zones)
        self.levels[0].psi, self.levels[0].res = old[0].psi, old[0].res
        for l in range(1, len(self.levels)):
            lev = self.levels[l]
            idx = np.flatnonzero(lev.owned.reshape(-1))
            gx, gy = lev.gx.reshape(-1)[idx], lev.gy.reshape(-1)[idx]
            of = old[l].owner_flat[gx, gy] if l < len(old) else np.full(len(idx), -1)
            keep = of >= 0
            for new_arr, old_arr in ((lev.psi, old[l].psi if l < len(old) else None),
                                     (lev.res, old[l].res if l < len(old) else None)):
                if new_arr is not None and old_arr is not None:
                    new_arr.reshape(-1)[idx[keep]] = old_arr.reshape(-1)[of[keep]]
            lev.new_cells = idx[~keep]
            if len(lev.new_cells):
                self._interp_core(l, lev.new_cells, detail)

    def composite(self, l):
        """Level-l field on the global level grid; NaN where no level-l core covers the cell."""
        lev = self.levels[l]
        out = np.full((lev.n, lev.n), np.nan, complex)
        m = lev.owner_flat >= 0
        out[m] = lev.psi.reshape(-1)[lev.owner_flat[m]]
        return out

    def composite_res(self, l):
        """Reservoir analogue of `composite`."""
        lev = self.levels[l]
        out = np.full((lev.n, lev.n), np.nan)
        m = lev.owner_flat >= 0
        out[m] = lev.res.reshape(-1)[lev.owner_flat[m]]
        return out

    def core(self, l, k):
        """Atlas slices (rows, cols) of the core of the k-th zone block on level l."""
        _, ox, oy, w, h = self.levels[l].blocks[k]
        r = self.ring
        return slice(ox + r, ox + r + w), slice(oy + r, oy + r + h)

    def mass(self):
        """Base-grid norm sum |psi|^2 dV."""
        return float((np.abs(self.levels[0].psi) ** 2).sum() * self.levels[0].dx ** 2)
