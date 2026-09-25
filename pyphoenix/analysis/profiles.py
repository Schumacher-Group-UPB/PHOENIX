"""Spatial profiles and vortex topology for 2-D fields.

Generalises the radial/angular analysis and phase-winding bookkeeping that the
example notebooks performed by hand (``examples/example_3`` labels vortex states
by their charges ``(m₊, m₋)``).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from pyphoenix.analysis.field import Field

__all__ = [
    "radial_profile",
    "angular_profile",
    "phase_unwrap",
    "winding_number",
    "find_vortices",
]

_TWO_PI = 2.0 * np.pi


def _as_field(obj: Union[Field, np.ndarray], name: str = "") -> Field:
    if isinstance(obj, Field):
        return obj
    return Field.from_matrix(name, obj)


def _wrap(a: np.ndarray) -> np.ndarray:
    """Wrap phase differences into (-π, π]."""
    return (a + np.pi) % _TWO_PI - np.pi


def _center_xy(field: Field, center: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    if center is None:
        return float(np.mean(field.x)), float(np.mean(field.y))
    return float(center[0]), float(center[1])


def _binned_mean(r: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of *values* per radial bin (NaN for empty bins), complex-safe."""
    idx = np.digitize(r.ravel(), edges) - 1
    valid = (idx >= 0) & (idx < len(edges) - 1)
    idx = idx[valid]
    vals = values.ravel()[valid]
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    if np.iscomplexobj(vals):
        re = np.bincount(idx, weights=vals.real, minlength=len(edges) - 1)
        im = np.bincount(idx, weights=vals.imag, minlength=len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (re + 1j * im) / counts
    else:
        s = np.bincount(idx, weights=np.asarray(vals, dtype=np.float64),
                        minlength=len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = s / counts
    out[counts == 0] = np.nan
    return out


def radial_profile(field: Union[Field, np.ndarray], center: Optional[Tuple[float, float]] = None,
                   bins: int = 64, component: str = "density") -> Tuple[np.ndarray, np.ndarray]:
    """Area-averaged radial profile of *component* around *center*.

    Returns ``(r, profile)`` with *r* the bin centres (physical units) and empty
    bins filled with NaN.
    """
    f = _as_field(field)
    cx, cy = _center_xy(f, center)
    X, Y = np.meshgrid(f.x, f.y)
    r = np.hypot(X - cx, Y - cy)
    edges = np.linspace(0.0, float(r.max()), int(bins) + 1)
    profile = _binned_mean(r, f.component(component), edges)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    return r_centers, profile


def angular_profile(field: Union[Field, np.ndarray], center: Optional[Tuple[float, float]] = None,
                    radius: Optional[float] = None, component: str = "phase",
                    bins: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Angular profile around *center*.

    With *radius* given, only the annulus within one grid cell of it is used;
    otherwise every grid point contributes. Returns ``(theta, profile)``.
    """
    f = _as_field(field)
    cx, cy = _center_xy(f, center)
    X, Y = np.meshgrid(f.x, f.y)
    dx = X - cx
    dy = Y - cy
    r = np.hypot(dx, dy)
    mask = np.ones_like(r, dtype=bool)
    if radius is not None:
        dr = 0.5 * max(abs(f.dx), abs(f.dy))
        mask = np.abs(r - float(radius)) <= dr
    theta = np.arctan2(dy, dx)
    edges = np.linspace(-np.pi, np.pi, int(bins) + 1)
    values = f.component(component)
    theta_c = theta[mask]
    values_c = values[mask]
    idx = np.clip(np.digitize(theta_c, edges) - 1, 0, bins - 1)
    counts = np.bincount(idx, minlength=bins).astype(float)
    if np.iscomplexobj(values_c):
        re = np.bincount(idx, weights=values_c.real, minlength=bins)
        im = np.bincount(idx, weights=values_c.imag, minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = (re + 1j * im) / counts
    else:
        s = np.bincount(idx, weights=np.asarray(values_c, dtype=np.float64), minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = s / counts
    profile[counts == 0] = np.nan
    theta_centers = 0.5 * (edges[:-1] + edges[1:])
    return theta_centers, profile


def phase_unwrap(field: Union[Field, np.ndarray]) -> np.ndarray:
    """2-D phase unwrap (columns, then rows) of the field's phase."""
    f = _as_field(field)
    phase = f.phase
    return np.unwrap(np.unwrap(phase, axis=1), axis=0)


def winding_number(field: Union[Field, np.ndarray], center: Optional[Tuple[float, float]] = None,
                   radius: Optional[float] = None, component: Optional[str] = None) -> int:
    """Topological charge (phase winding) around *center*.

    Samples the complex field on a circle and sums the wrapped phase
    increments, ``∮dφ/2π``. ``component`` may name ``psi_plus``/``psi_minus``
    when the caller passes a twin-system field; the derived real components
    (density/phase) are rejected because winding needs the complex amplitude.
    """
    f = _as_field(field)
    if component in ("density", "abs2", "amplitude", "abs", "phase", "angle"):
        raise ValueError("winding_number needs the complex amplitude, not %r" % (component,))
    data = f.data
    cx, cy = _center_xy(f, center)
    if radius is None:
        radius = 0.25 * min(f.nx * abs(f.dx), f.ny * abs(f.dy))
    radius = float(radius)
    step = 0.5 * min(abs(f.dx), abs(f.dy)) or 1.0
    n_pts = int(max(64, np.ceil(_TWO_PI * radius / step)))
    theta = np.linspace(0.0, _TWO_PI, n_pts, endpoint=False)
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)
    ix = np.clip(np.rint((xs - f.x[0]) / f.dx).astype(int), 0, f.nx - 1)
    iy = np.clip(np.rint((ys - f.y[0]) / f.dy).astype(int), 0, f.ny - 1)
    psi = data[iy, ix]
    increments = np.angle(psi * np.conj(np.roll(psi, 1)))
    total = float(np.sum(increments))
    return int(np.rint(total / _TWO_PI))


def find_vortices(field: Union[Field, np.ndarray], min_radius: int = 1,
                  threshold: float = 0.1) -> list:
    """Locate phase singularities and their topological charges.

    Candidate sites come from the 2×2 **cell** plaquette circulation (the
    discrete circulation is only reliable up to ``|m| = 1`` per plaquette, so
    strong cores also alias into non-zero candidates). Each cluster of
    candidates is then refined with :func:`winding_number` on a small circle,
    which resolves charges past ``|m| = 1`` correctly.

    Returns ``(x, y, charge, amplitude)`` tuples; *min_radius* excludes sites
    within that many grid cells of the boundary and *threshold* rejects
    candidates whose minimum corner amplitude is not below it (``≤ 0`` disables
    the check).
    """
    f = _as_field(field)
    phase = f.phase
    amp = f.amplitude

    d1 = _wrap(phase[:-1, 1:] - phase[:-1, :-1])
    d2 = _wrap(phase[1:, 1:] - phase[:-1, 1:])
    d3 = _wrap(phase[1:, :-1] - phase[1:, 1:])
    d4 = _wrap(phase[:-1, :-1] - phase[1:, :-1])
    q_cell = np.rint((d1 + d2 + d3 + d4) / _TWO_PI).astype(int)
    amp_cell = np.minimum.reduce([amp[:-1, :-1], amp[:-1, 1:], amp[1:, :-1], amp[1:, 1:]])

    r = int(max(0, min_radius))
    candidates = []
    for i, j in zip(*np.nonzero(q_cell)):
        if i < r or j < r or i > f.ny - 2 - r or j > f.nx - 2 - r:
            continue
        a_min = float(amp_cell[i, j])
        if threshold is not None and threshold > 0 and a_min >= threshold:
            continue
        candidates.append((0.5 * (f.x[j] + f.x[j + 1]),
                           0.5 * (f.y[i] + f.y[i + 1]), a_min))

    # Node diamonds: a singularity sitting exactly on a grid point gives zero
    # circulation around every adjacent cell, so loop the diagonal neighbours.
    a = phase[:-2, :-2]
    b = phase[:-2, 2:]
    c = phase[2:, 2:]
    d = phase[2:, :-2]
    q_node = np.rint((_wrap(b - a) + _wrap(c - b) + _wrap(d - c) + _wrap(a - d))
                     / _TWO_PI).astype(int)
    amp_node = np.minimum.reduce([amp[:-2, :-2], amp[:-2, 2:], amp[2:, :-2], amp[2:, 2:]])
    for i, j in zip(*np.nonzero(q_node)):
        if i < r or j < r or i + 1 > f.ny - 2 - r or j + 1 > f.nx - 2 - r:
            continue
        a_min = float(amp_node[i, j])
        if threshold is not None and threshold > 0 and a_min >= threshold:
            continue
        candidates.append((f.x[j + 1], f.y[i + 1], a_min))
    if not candidates:
        return []

    radius = 2.0 * max(abs(f.dx), abs(f.dy))
    link = 2.5 * max(abs(f.dx), abs(f.dy))
    n = len(candidates)
    used = [False] * n
    out = []
    for start in range(n):
        if used[start]:
            continue
        # Transitive clustering: strong cores alias across several cells.
        members = []
        stack = [start]
        used[start] = True
        while stack:
            idx = stack.pop()
            members.append(idx)
            cx, cy = candidates[idx][0], candidates[idx][1]
            for k in range(n):
                if used[k]:
                    continue
                if np.hypot(candidates[k][0] - cx, candidates[k][1] - cy) <= link:
                    used[k] = True
                    stack.append(k)
        mx = float(np.mean([candidates[m][0] for m in members]))
        my = float(np.mean([candidates[m][1] for m in members]))
        a_min = float(min(candidates[m][2] for m in members))
        q = winding_number(f, center=(mx, my), radius=radius)
        if q == 0:
            continue
        out.append((mx, my, int(q), a_min))
    out.sort(key=lambda item: (-abs(item[2]), item[0], item[1]))
    return out
