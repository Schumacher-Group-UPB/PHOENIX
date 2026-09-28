"""Correlation functions and TWA statistics.

Generalises the Monte-Carlo / truncated-Wigner analysis of
``examples/example_4``: :func:`center_disk` extracts the central k-space disk,
:func:`twa_moments` returns ``(n_c, Δn_c)`` and :func:`quantum_coherence_zeta`
implements the quantum-coherence formula of the referenced PRX Quantum paper
(``Γ``-normalised, Bessel ``I₀``).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.special import ive as _bessel_ive

from pyphoenix.analysis.field import Field

__all__ = [
    "g1",
    "g2_zero",
    "center_disk",
    "twa_moments",
    "quantum_coherence_zeta",
]


def _as_fields(obj) -> list:
    """Coerce an ``Ensemble``/``Field``/array/list into a list of ``Field``."""
    if obj is None:
        raise TypeError("expected an Ensemble, a Field or a sequence of fields")
    if hasattr(obj, "fields"):
        return list(obj.fields())
    if isinstance(obj, Field):
        return [obj]
    arr = np.asarray(obj) if not isinstance(obj, (list, tuple)) else None
    if arr is not None:
        if arr.ndim == 2:
            return [Field.from_matrix("psi", arr)]
        if arr.ndim == 3:
            return [Field.from_matrix("psi", frame) for frame in arr]
    out = []
    for item in obj:
        out.append(item if isinstance(item, Field) else Field.from_matrix("psi", np.asarray(item)))
    return out


def _slice_shift(a: np.ndarray, dr: int, dc: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(left, right)`` where ``right`` is ``left`` shifted by (dr, dc)."""
    ny, nx = a.shape
    ys0, ys1 = (0, ny - dr) if dr >= 0 else (-dr, ny)
    xs0, xs1 = (0, nx - dc) if dc >= 0 else (-dc, nx)
    return a[ys0:ys1, xs0:xs1], a[ys0 + dr:ys1 + dr, xs0 + dc:xs1 + dc]


def g1(ensemble_or_fields, r) -> complex:
    """Spatial first-order correlation at displacement *r* (grid cells).

    *r* is ``(dy, dx)`` offsets (an int is taken as ``dx``). Returns the
    ensemble-averaged normalised overlap
    ``⟨ψ(r')·ψ*(r'+r)⟩ / (|ψ(r')||ψ(r'+r)|)``.
    """
    if np.isscalar(r):
        dr, dc = 0, int(r)
    else:
        dr, dc = (int(v) for v in r)
    fields = _as_fields(ensemble_or_fields)
    acc: list = []
    for f in fields:
        left, right = _slice_shift(f.data, dr, dc)
        denom = np.abs(left) * np.abs(right)
        good = denom > 0
        if not np.any(good):
            continue
        acc.append(np.mean((left[good] * np.conj(right[good])) / denom[good]))
    if not acc:
        raise ValueError("no overlapping samples for displacement %r" % (r,))
    return complex(np.mean(acc))


def g2_zero(ensemble_or_fields) -> float:
    """Zero-delay second-order correlation ``⟨|ψ|⁴⟩ / ⟨|ψ|²⟩²``."""
    fields = _as_fields(ensemble_or_fields)
    values = []
    for f in fields:
        d = f.density.ravel()
        mean = float(np.mean(d))
        if mean == 0.0:
            continue
        values.append(float(np.mean(d ** 2)) / mean ** 2)
    if not values:
        raise ValueError("cannot compute g2 on empty/zero fields")
    return float(np.mean(values))


def center_disk(fft_field, radius: Optional[int] = None, threshold: float = 0.1):
    """Central k-space disk used by the TWA statistics.

    *fft_field* is an intensity field (complex input is squared). When *radius*
    is ``None`` it is grown from the centre until the intensity drops below
    *threshold*. Returns ``(samples, radius)`` with *samples* the flattened disk
    values.
    """
    if isinstance(fft_field, Field):
        data = fft_field.data
        nx, ny = fft_field.nx, fft_field.ny
    else:
        data = np.asarray(fft_field)
        ny, nx = data.shape
    if np.iscomplexobj(data):
        data = np.abs(data) ** 2
    cy, cx = ny // 2, nx // 2
    if radius is None:
        limit = min(cx, cy)
        radius = limit
        for i in range(1, limit):
            if abs(data[cy, cx + i]) < threshold or abs(data[cy + i, cx]) < threshold:
                radius = i
                break
    radius = int(radius)
    yy, xx = np.mgrid[0:ny, 0:nx]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
    return data[mask], radius


def twa_moments(ensemble_or_fields, region=None, offset: float = 0.5):
    """Mean excitation and variance ``(n_c, Δn_c)`` of a k-space ensemble.

    Each sample is interpreted as the shot-noise-subtracted momentum density
    ``b``; *region* is a disk radius (``None`` → grow it from the first sample
    with :func:`center_disk`). Reproduces example 4's
    ``n_c = ⟨b − ½⟩`` and ``Δn_c = ⟨b² − b⟩ − ⟨(b − ½)²⟩``.
    """
    fields = _as_fields(ensemble_or_fields)
    if region is None:
        _, radius = center_disk(fields[0])
    else:
        radius = int(region)
    # First and second moments are taken ACROSS the ensemble per disk pixel, not
    # by squaring each sample in place: the old notebook averaged `b` and `b²`
    # over realisations separately (`fft` and `ffts2`). Squaring a single sample
    # and then averaging makes `⟨b² − b⟩ − ⟨(b − ½)²⟩ ≡ −¼` identically, which
    # collapses Δn_c and blows zeta up.
    samples = np.stack([center_disk(f, radius=radius)[0] for f in fields], axis=0)
    b = samples.mean(axis=0)          # ⟨b⟩ per disk pixel
    b2 = (samples ** 2).mean(axis=0)  # ⟨b²⟩ per disk pixel
    n_c = float(np.mean(b - offset))
    delta_nc = float(np.mean(b2 - b) - np.mean((b - offset) ** 2))
    return n_c, delta_nc


def quantum_coherence_zeta(n_c, delta_nc):
    """Quantum coherence ``C`` from ``(n_c, Δn_c)`` (example 4, PRX Quantum 2, 030320)."""
    n_c = np.asarray(n_c, dtype=np.float64)
    delta_nc = np.asarray(delta_nc, dtype=np.float64)

    def _scalar(nc, dnc):
        alpha0_sq = np.sqrt(max(nc + nc ** 2 - dnc, 0.0))
        nbar = nc - alpha0_sq
        denom = (nbar + 1.0) ** 2 - nbar ** 2
        factor = 2.0 * alpha0_sq / denom
        # ive(0, x) = exp(-|x|)·I₀(x): exponentially scaled, so no 0·inf.
        return (1.0 - _bessel_ive(0, factor)) / denom

    if n_c.ndim == 0:
        return float(_scalar(float(n_c), float(delta_nc)))
    out = np.empty(n_c.shape, dtype=np.float64)
    for idx in np.ndindex(n_c.shape):
        out[idx] = _scalar(float(n_c[idx]), float(delta_nc[idx]))
    return out
