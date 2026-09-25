"""Linear response ``χ(k, ω)`` by Wiener deconvolution.

A port of ``examples/example_5/example.m``'s ``response()`` helper plus the
analytic 2×2 non-Hermitian model used as its comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dc_field
from typing import Optional, Tuple

import numpy as np

__all__ = ["ResponseResult", "linear_response", "from_run",
           "nonhermitian_2x2_eigenvalues"]

_TWO_PI = 2.0 * np.pi


@dataclass
class ResponseResult:
    """Susceptibility ``chi`` on the angular-frequency/momentum grid ``(W, K)``."""

    chi: np.ndarray
    W: np.ndarray
    K: np.ndarray
    meta: dict = _dc_field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.chi.shape)  # type: ignore[return-value]

    def absorption(self) -> np.ndarray:
        """Imaginary part of ``chi`` (the absorptive response)."""
        return -self.chi.imag

    def at_k(self, k: float) -> np.ndarray:
        """chi(·, k) at the momentum bin nearest *k*."""
        idx = int(np.argmin(np.abs(self.K - k)))
        return self.chi[:, idx]

    def to_xarray(self):
        import xarray as xr
        return xr.DataArray(self.chi, dims=("W", "K"),
                            coords={"W": self.W, "K": self.K}, name="chi")


def _ifftshift2(a: np.ndarray) -> np.ndarray:
    return np.fft.ifftshift(np.fft.ifftshift(a, axes=0), axes=1)


def linear_response(psi_series, drive_series, *, dt: float, dx: float,
                    pad_factor: int = 1, noise_floor: float = 1e-8) -> ResponseResult:
    """Susceptibility ``χ = Y·P*/(|P|² + α)`` in ``(ω, k)`` space.

    ``psi_series`` and ``drive_series`` are ``(n_t, n_x)`` arrays sampled on a
    line cut (frame index × position). The transform mirrors the MATLAB helper:
    optional time zero-padding, ``ifftshift`` on both axes, ``fft2``,
    ``fftshift``; then a Wiener filter with
    ``α = noise_floor·max(|P|²)``.
    """
    Y = np.asarray(psi_series, dtype=np.complex128)
    P = np.asarray(drive_series, dtype=np.complex128)
    if Y.ndim != 2 or P.ndim != 2:
        raise ValueError("psi_series and drive_series must be 2-D (n_t, n_x)")
    if Y.shape != P.shape:
        raise ValueError("psi_series %s and drive_series %s must match"
                         % (Y.shape, P.shape))
    nt, nx = Y.shape
    n_pad = int(round(pad_factor * nt))
    if n_pad > nt:
        pad = n_pad - nt
        Y = np.concatenate([Y, np.zeros((pad, nx), dtype=Y.dtype)], axis=0)
        P = np.concatenate([P, np.zeros((pad, nx), dtype=P.dtype)], axis=0)
    rows = Y.shape[0]

    YP_kw = np.fft.fftshift(np.fft.fft2(_ifftshift2(Y)))
    P_kw = np.fft.fftshift(np.fft.fft2(_ifftshift2(P)))

    alpha = float(noise_floor) * float(np.max(np.abs(P_kw) ** 2))
    H = np.conj(P_kw) / (np.abs(P_kw) ** 2 + alpha)
    chi = YP_kw * H

    W = -_TWO_PI * (np.arange(rows) - rows // 2) / (float(dt) * rows)
    K = _TWO_PI * np.fft.fftshift(np.fft.fftfreq(nx, d=float(dx)))
    return ResponseResult(chi=chi, W=W, K=K,
                          meta={"dt": float(dt), "dx": float(dx),
                                "pad_factor": int(pad_factor),
                                "noise_floor": float(noise_floor)})


def from_run(run, matrix: str, cut_row: int, drive_matrix: str = "pulse",
             drive_time=None, dt: Optional[float] = None) -> ResponseResult:
    """Assemble a line-cut response from a :class:`~pyphoenix.runner.RunResult`.

    Reads every frame of *matrix* from the run's ``timeoutput/`` (through
    :class:`~pyphoenix.analysis.History`), takes row *cut_row*, and multiplies
    the drive matrix's matching row by a temporal envelope. The envelope comes
    from *drive_time* (an explicit ``(n_t,)`` array) or, failing that, from the
    ``pulse`` columns of ``scalar.txt``; otherwise a flat envelope is used.
    """
    from pyphoenix.analysis.field import Field
    from pyphoenix.analysis.history import History
    from pyphoenix import results as _results

    history = History(run.path, matrix=matrix)
    arr = np.asarray(history.to_array())
    times = np.asarray(history.times, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("expected a (n_t, n_y, n_x) history for %r" % (matrix,))
    nt, ny, nx = arr.shape
    cut = arr[:, cut_row, :]
    if dt is None:
        dt = float(np.median(np.diff(times))) if nt > 1 else 1.0

    drive_path = _results.find(run.path, drive_matrix)
    drive_data, drive_meta = _read_with_meta(drive_path)
    drive_row = np.asarray(drive_data)[cut_row, :]
    dx = drive_meta.dx or (float(np.median(np.diff(Field.from_file(drive_path).x))) if nx > 1 else 1.0)

    if drive_time is None:
        drive_time = _pulse_envelope(run, nt)
    drive = np.outer(np.asarray(drive_time, dtype=np.complex128), drive_row)
    # example_5 multiplies the pulse by a 90° phase before deconvolution.
    drive = drive * np.exp(1j * np.pi / 2)
    return linear_response(cut, drive, dt=dt, dx=dx)


def _read_with_meta(path):
    from pyphoenix.io import read_matrix_meta
    return read_matrix_meta(path)


def _pulse_envelope(run, n_t: int) -> np.ndarray:
    """Best-effort temporal envelope from ``scalar.txt`` (flat fallback)."""
    try:
        columns = run.scalar()
        if hasattr(columns, "data_vars"):
            columns = {k: np.asarray(v) for k, v in columns.data_vars.items()}
    except Exception:
        return np.ones(n_t, dtype=np.complex128)
    re_col = im_col = None
    for name in columns:
        low = name.lower()
        if "pulse" not in low:
            continue
        if low.endswith(("re", "_real")):
            re_col = columns[name]
        elif low.endswith(("im", "_imag")):
            im_col = columns[name]
        elif "abs" not in low and "arg" not in low and re_col is None:
            re_col = columns[name]
    if re_col is None:
        return np.ones(n_t, dtype=np.complex128)
    re = np.asarray(re_col, dtype=np.float64)[:n_t]
    if im_col is not None:
        im = np.asarray(im_col, dtype=np.float64)[:n_t]
        env = re + 1j * im
    else:
        env = re.astype(np.complex128)
    if env.size < n_t:
        env = np.concatenate([env, np.zeros(n_t - env.size, dtype=np.complex128)])
    return env


def nonhermitian_2x2_eigenvalues(k, hbar: float, meff: float, gammas,
                                 delta: float):
    """Eigenvalues and spin characters of the non-Hermitian 2×2 polariton model.

    ``H = [[ħ²k²/2m* − iγ₁ħ, −δk²], [−δk², ħ²k²/2m* − iγ₂ħ]]``. *k* may be a
    scalar or an array; ``gammas`` is ``(γ₁, γ₂)``. Returns
    ``(val1, val2, Sz1, Sz2)`` sorted by ascending real part.
    """
    g1, g2 = (float(g) for g in gammas)
    scalar = np.ndim(k) == 0
    kk = np.atleast_1d(np.asarray(k, dtype=np.float64))
    vals1 = np.empty(kk.size, dtype=np.complex128)
    vals2 = np.empty(kk.size, dtype=np.complex128)
    sz1 = np.empty(kk.size, dtype=np.float64)
    sz2 = np.empty(kk.size, dtype=np.float64)
    for i, ki in enumerate(kk):
        k2 = ki ** 2
        e = hbar ** 2 * k2 / (2.0 * meff)
        beta = -delta * k2
        H = np.array([[e - 1j * g1 * hbar, beta],
                      [beta, e - 1j * g2 * hbar]], dtype=np.complex128)
        w, v = np.linalg.eig(H)
        order = np.argsort(w.real)
        w = w[order]
        v = v[:, order]
        vals1[i], vals2[i] = w[0], w[1]
        sz1[i] = _sz(v[:, 0])
        sz2[i] = _sz(v[:, 1])
    if scalar:
        return (complex(vals1[0]), complex(vals2[0]), float(sz1[0]), float(sz2[0]))
    return vals1, vals2, sz1, sz2


def _sz(vec: np.ndarray) -> float:
    a, b = vec[0], vec[1]
    denom = abs(a) ** 2 + abs(b) ** 2
    return float((abs(a) ** 2 - abs(b) ** 2) / denom) if denom else 0.0
