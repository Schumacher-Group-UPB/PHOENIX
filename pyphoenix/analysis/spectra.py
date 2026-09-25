"""Momentum and frequency spectra, mode decomposition and peak finding.

The PSD/condensate-fraction helpers replace the ``np.fft.fft2`` calls scattered
through the example notebooks; :func:`fit_peaks` wraps
:func:`scipy.signal.find_peaks` (examples 2 and 4).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np

from pyphoenix.analysis.field import Field

__all__ = [
    "spatial_psd",
    "radial_psd",
    "temporal_psd",
    "condensate_fraction",
    "dominant_k",
    "mode_decomposition",
    "mode_populations",
    "fit_peaks",
]

_WINDOWS = {
    "hann": np.hanning, "hanning": np.hanning, "hamming": np.hamming,
    "blackman": np.blackman, "bartlett": np.bartlett,
}


def _as_field(obj: Union[Field, np.ndarray], name: str = "") -> Field:
    return obj if isinstance(obj, Field) else Field.from_matrix(name, obj)


def spatial_psd(field: Union[Field, np.ndarray], log: bool = False):
    """Power spectral density in momentum space.

    Returns ``(kx, ky, P)`` where ``P = |fftshift(fft2(ψ))|² / N`` and the axes
    are ``fftshift(2π·fftfreq(N, dx))``. With ``log=True`` the base-10 logarithm
    of ``P`` is returned.
    """
    f = _as_field(field)
    F = np.fft.fftshift(np.fft.fft2(f.data))
    P = np.abs(F) ** 2 / f.data.size
    kx = np.fft.fftshift(2.0 * np.pi * np.fft.fftfreq(f.nx, d=f.dx))
    ky = np.fft.fftshift(2.0 * np.pi * np.fft.fftfreq(f.ny, d=f.dy))
    if log:
        P = np.log10(P + 1e-300)
    return kx, ky, P


def radial_psd(field: Union[Field, np.ndarray], bins: int = 64, log: bool = False):
    """Angle-averaged PSD as ``(kr, P_radial)`` (annulus mean of :func:`spatial_psd`)."""
    f = _as_field(field)
    kx, ky, P = spatial_psd(f)
    KX, KY = np.meshgrid(kx, ky)
    kr = np.hypot(KX, KY)
    edges = np.linspace(0.0, float(kr.max()), int(bins) + 1)
    idx = np.digitize(kr.ravel(), edges) - 1
    valid = (idx >= 0) & (idx < bins)
    idx = idx[valid]
    counts = np.bincount(idx, minlength=bins).astype(float)
    sums = np.bincount(idx, weights=P.ravel()[valid], minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = sums / counts
    prof[counts == 0] = np.nan
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, prof


def temporal_psd(times, signal, window: Optional[str] = "hann"):
    """One-sided (real) or two-sided (complex) temporal PSD.

    *times* is a uniformly sampled time vector; ``freq`` is in 1/time units.
    """
    t = np.asarray(times, dtype=np.float64)
    sig = np.asarray(signal)
    if t.ndim != 1 or sig.ndim != 1 or t.size != sig.size:
        raise ValueError("times and signal must be matching 1-D arrays")
    if t.size < 2:
        raise ValueError("need at least two samples")
    n = t.size
    dt = float(np.median(np.diff(t)))
    if window:
        fn = _WINDOWS.get(window.lower())
        if fn is None:
            raise ValueError("unknown window %r" % (window,))
        sig = sig * fn(n)
    if np.iscomplexobj(sig):
        F = np.fft.fft(sig)
        freq = np.fft.fftfreq(n, d=dt)
        P = np.abs(F) ** 2
    else:
        F = np.fft.rfft(sig)
        freq = np.fft.rfftfreq(n, d=dt)
        P = np.abs(F) ** 2
    return freq, P


def condensate_fraction(field: Union[Field, np.ndarray], k0=(0.0, 0.0),
                        radius_k: Optional[float] = None) -> float:
    """Fraction of k-space power within *radius_k* of the momentum *k0*."""
    f = _as_field(field)
    kx, ky, P = spatial_psd(f)
    KX, KY = np.meshgrid(kx, ky)
    if radius_k is None:
        radius_k = 0.05 * max(float(np.max(np.abs(kx))), float(np.max(np.abs(ky))))
    mask = np.hypot(KX - float(k0[0]), KY - float(k0[1])) <= float(radius_k)
    total = float(P.sum())
    if total == 0.0:
        return 0.0
    return float(P[mask].sum() / total)


def dominant_k(field: Union[Field, np.ndarray]) -> Tuple[float, float]:
    """``(kx, ky)`` of the largest k-space amplitude."""
    f = _as_field(field)
    kx, ky, P = spatial_psd(f)
    iy, ix = np.unravel_index(int(np.argmax(P)), P.shape)
    return float(kx[ix]), float(ky[iy])


def _mode_data(mode) -> np.ndarray:
    if isinstance(mode, Field):
        return mode.data
    return np.asarray(mode)


def _overlap(psi: np.ndarray, mode: np.ndarray) -> complex:
    return complex(np.sum(np.conj(mode) * psi))


def mode_decomposition(field_or_history, modes: Dict[str, object]):
    """Project a field (or a stack of fields) onto *modes*.

    Returns ``{name: complex amplitude}``; for a 3-D stack ``(n_t, n_y, n_x)``
    (or a :class:`~pyphoenix.analysis.History`) each value is a 1-D array over
    time. The overlap is the unnormalised inner product ``⟨mode|ψ⟩``.
    """
    if hasattr(field_or_history, "to_array"):
        psi = np.asarray(field_or_history.to_array())
    elif isinstance(field_or_history, Field):
        psi = field_or_history.data
    else:
        psi = np.asarray(field_or_history)
    prepared = {name: _mode_data(mode) for name, mode in modes.items()}
    out: Dict[str, object] = {}
    if psi.ndim == 3:
        for name, mode in prepared.items():
            out[name] = np.array([_overlap(frame, mode) for frame in psi])
    elif psi.ndim == 2:
        for name, mode in prepared.items():
            out[name] = _overlap(psi, mode)
    else:
        raise ValueError("expected a 2-D field or a 3-D stack")
    return out


def mode_populations(field_or_history, modes: Dict[str, object]):
    """``|⟨mode|ψ⟩|²`` for each mode (see :func:`mode_decomposition`)."""
    amps = mode_decomposition(field_or_history, modes)
    return {name: np.abs(value) ** 2 for name, value in amps.items()}


def fit_peaks(freq, power, height: float = 0.3, distance: Optional[float] = None,
              prominence: Optional[float] = None, normalize: bool = True):
    """Find peaks in *power* over *freq* (wraps ``scipy.signal.find_peaks``).

    With ``normalize`` (default) a *height* in ``(0, 1]`` is taken relative to
    ``max(power)``, matching the example notebooks' normalized spectra. Returns
    ``(freq[peaks], properties)``.
    """
    from scipy.signal import find_peaks
    freq = np.asarray(freq, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    height_arg = height
    if normalize and height is not None and 0 < height <= 1:
        height_arg = height * float(np.max(power)) if power.size else height
    kwargs = {}
    if height_arg is not None:
        kwargs["height"] = height_arg
    if distance is not None:
        kwargs["distance"] = distance
    if prominence is not None:
        kwargs["prominence"] = prominence
    peaks, props = find_peaks(power, **kwargs)
    return freq[peaks], props
