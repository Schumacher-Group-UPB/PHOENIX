"""The :class:`Field` — a 2-D complex wavefunction with physical axes.

A :class:`Field` bundles a PHOENIX matrix (``(rows, cols)``, i.e. ``(y, x)``)
with the axis metadata the solver discarded in the old notebook helpers: the
``x``/``y`` coordinate vectors, the ``k``-space axes, ``dx``/``dy`` and the
simulation time. It is the input type every other :mod:`pyphoenix.analysis`
function accepts, and the price of entry for :class:`~pyphoenix.analysis.Ensemble`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field as _dc_field
from typing import Optional, Sequence, Union

import numpy as np

from pyphoenix.io import MatrixMeta, read_matrix_meta

__all__ = ["Field"]

_COMPONENTS = ("complex", "none", "psi", "abs", "amplitude", "density", "abs2",
               "phase", "angle", "real", "imag")

_WINDOWS = {
    "hann": np.hanning,
    "hanning": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "bartlett": np.bartlett,
}


def _derive_axis(n: int, length: Optional[float]) -> np.ndarray:
    """Cell-centre coordinates for *n* samples over *length* (default ``n``)."""
    if n <= 0:
        return np.array([])
    if length is None:
        length = float(n)
    return np.linspace(-length / 2.0, length / 2.0, n, endpoint=False)


@dataclass
class Field:
    """A 2-D complex field with physical axes.

    ``data`` is indexed ``[row, col]`` = ``[y, x]`` to match PHOENIX's matrix
    order. ``x``/``y`` are the cell-centre coordinates; when omitted they are
    taken from *meta* (or a unit-spaced grid). A field produced by
    :meth:`k_space` stores its (shifted) reciprocal axes in ``x``/``y`` and sets
    :attr:`is_k_space`.
    """

    data: np.ndarray
    meta: Optional[MatrixMeta] = None
    name: str = ""
    t: float = 0.0
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    is_k_space: bool = False
    _dx: Optional[float] = _dc_field(default=None, repr=False)
    _dy: Optional[float] = _dc_field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        if self.data.ndim != 2:
            raise ValueError("Field expects a 2-D array, got shape %s" % (self.data.shape,))
        ny, nx = self.data.shape
        if self.meta is not None and not self.t:
            self.t = float(self.meta.time)
        if self.x is None:
            length = self.meta.lx if self.meta is not None and self.meta.lx else None
            self.x = _derive_axis(nx, length)
        if self.y is None:
            length = self.meta.ly if self.meta is not None and self.meta.ly else None
            self.y = _derive_axis(ny, length)
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        if self._dx is None:
            self._dx = self.meta.dx if self.meta is not None and self.meta.dx else None
        if self._dy is None:
            self._dy = self.meta.dy if self.meta is not None and self.meta.dy else None
        if self._dx is None:
            self._dx = float(self.x[1] - self.x[0]) if nx > 1 else 1.0
        if self._dy is None:
            self._dy = float(self.y[1] - self.y[0]) if ny > 1 else 1.0

    # --- constructors ---------------------------------------------------

    @classmethod
    def from_matrix(cls, name: str, data: np.ndarray,
                    meta: Optional[MatrixMeta] = None) -> "Field":
        """Wrap *data* with optional header *meta*."""
        return cls(data=np.asarray(data), meta=meta, name=str(name))

    @classmethod
    def from_file(cls, path: str, name: Optional[str] = None) -> "Field":
        """Read a PHOENIX matrix file (``.txt``/``.npy``/``.ash``)."""
        data, meta = read_matrix_meta(path)
        return cls(data=data, meta=meta,
                   name=name if name is not None else os.path.splitext(os.path.basename(path))[0])

    @classmethod
    def from_run(cls, run, name: str, exact: bool = False) -> "Field":
        """Load matrix *name* from a :class:`~pyphoenix.runner.RunResult`."""
        from pyphoenix import results as _results
        path = _results.find(run.path, name, exact=exact)
        return cls.from_file(path, name=name)

    # --- axes -----------------------------------------------------------

    @property
    def ny(self) -> int:
        return int(self.data.shape[0])

    @property
    def nx(self) -> int:
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def dx(self) -> float:
        return float(self._dx)

    @property
    def dy(self) -> float:
        return float(self._dy)

    @property
    def kx(self) -> np.ndarray:
        """Momentum axis in 1/µm: ``2π·fftfreq`` (or the stored k axis)."""
        if self.is_k_space:
            return self.x
        return 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)

    @property
    def ky(self) -> np.ndarray:
        if self.is_k_space:
            return self.y
        return 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Physical ``(xmin, xmax, ymin, ymax)``."""
        return (float(self.x[0]), float(self.x[-1]), float(self.y[0]), float(self.y[-1]))

    # --- derived quantities ---------------------------------------------

    @property
    def density(self) -> np.ndarray:
        return np.abs(self.data) ** 2

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.data)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.data)

    def component(self, kind: Optional[str] = None) -> np.ndarray:
        """Return the array selected by *kind* (see :data:`_COMPONENTS`)."""
        if kind in (None, "complex", "none", "psi", "field"):
            return self.data
        if kind in ("abs", "amplitude"):
            return self.amplitude
        if kind in ("density", "abs2", "intensity"):
            return self.density
        if kind in ("phase", "angle"):
            return self.phase
        if kind == "real":
            return self.data.real
        if kind == "imag":
            return self.data.imag
        raise ValueError("unknown component %r (expected one of %s)" % (kind, _COMPONENTS))

    # --- transforms -----------------------------------------------------

    def k_space(self, component: str = "abs", normalize: bool = False) -> "Field":
        """Fourier transform into a k-space :class:`Field`.

        Axes are ``fftshift(2π·fftfreq(N, d))`` and the data is
        ``fftshift(fft2(ψ))``. *component* selects what is stored (``"abs"``,
        ``"real"``, ``"imag"``, ``"phase"`` or ``"complex"``); *normalize*
        applies the ``1/N`` convention of a unitary DFT.
        """
        F = np.fft.fftshift(np.fft.fft2(self.data))
        if normalize:
            F = F / self.data.size
        kx = np.fft.fftshift(2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx))
        ky = np.fft.fftshift(2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy))
        if component in (None, "complex", "none"):
            data = F
        elif component in ("abs", "amplitude"):
            data = np.abs(F)
        elif component == "density":
            data = np.abs(F) ** 2
        elif component == "phase":
            data = np.angle(F)
        elif component == "real":
            data = F.real
        elif component == "imag":
            data = F.imag
        else:
            raise ValueError("unknown k-space component %r" % (component,))
        kdx = float(kx[1] - kx[0]) if kx.size > 1 else 1.0
        kdy = float(ky[1] - ky[0]) if ky.size > 1 else 1.0
        return Field(data=data, name=self.name + "_k", t=self.t, x=kx, y=ky,
                     is_k_space=True, _dx=kdx, _dy=kdy)

    def energy_axis(self, *, hbar: float = 6.582119569e-1,
                    meff: float = 5.684e-1) -> np.ndarray:
        """Free-particle dispersion ``ħ²(kx²+ky²)/(2 m*)`` over the k-grid."""
        KX, KY = np.meshgrid(self.kx, self.ky)
        return hbar ** 2 * (KX ** 2 + KY ** 2) / (2.0 * meff)

    def window(self, kind: str = "hann") -> "Field":
        """Return a windowed copy (1-D windows applied along both axes)."""
        if kind in (None, "boxcar", "none", "rect"):
            w = np.ones((self.ny, self.nx))
        else:
            fn = _WINDOWS.get(str(kind).lower())
            if fn is None:
                raise ValueError("unknown window %r (expected one of %s)"
                                 % (kind, ", ".join(sorted(_WINDOWS))))
            w = np.outer(fn(self.ny), fn(self.nx))
        return Field(data=self.data * w, meta=self.meta, name=self.name, t=self.t,
                     x=self.x, y=self.y, is_k_space=self.is_k_space,
                     _dx=self._dx, _dy=self._dy)

    def crop(self, extent: Sequence[float]) -> "Field":
        """Sub-field covering physical ``(xmin, xmax, ymin, ymax)`` or ``N``."""
        if np.isscalar(extent):
            half = float(extent) / 2.0
            xmin, xmax, ymin, ymax = -half, half, -half, half
        else:
            xmin, xmax, ymin, ymax = (float(v) for v in extent)
        ix0 = np.searchsorted(self.x, xmin)
        iy0 = np.searchsorted(self.y, ymin)
        ix1 = np.searchsorted(self.x, xmax, side="right")
        iy1 = np.searchsorted(self.y, ymax, side="right")
        ix0 = max(0, min(ix0, self.nx - 1))
        iy0 = max(0, min(iy0, self.ny - 1))
        ix1 = max(ix0 + 1, min(ix1, self.nx))
        iy1 = max(iy0 + 1, min(iy1, self.ny))
        return Field(data=self.data[iy0:iy1, ix0:ix1], name=self.name, t=self.t,
                     x=self.x[ix0:ix1], y=self.y[iy0:iy1], is_k_space=self.is_k_space)

    def resample(self, n: Union[int, Sequence[int]], order: int = 1) -> "Field":
        """Resample to *n* points (int or ``(ny, nx)``); ``order=0`` nearest."""
        from scipy import ndimage
        if np.isscalar(n):
            ny = nx = int(n)
        else:
            ny, nx = (int(v) for v in n)
        factors = (ny / self.ny, nx / self.nx)
        if np.iscomplexobj(self.data):
            data = (ndimage.zoom(self.data.real, factors, order=order)
                    + 1j * ndimage.zoom(self.data.imag, factors, order=order))
        else:
            data = ndimage.zoom(self.data, factors, order=order)
        x = _derive_axis(nx, self.nx * self.dx)
        y = _derive_axis(ny, self.ny * self.dy)
        return Field(data=data, name=self.name, t=self.t, x=x, y=y,
                     is_k_space=self.is_k_space)

    # --- export / plotting ----------------------------------------------

    def to_xarray(self):
        """Return an :class:`xarray.DataArray` (``dims=("y", "x")``)."""
        import xarray as xr
        return xr.DataArray(self.data, dims=("y", "x"),
                            coords={"x": self.x, "y": self.y},
                            name=self.name or "field",
                            attrs={"t": self.t, "dx": self.dx, "dy": self.dy})

    def plot(self, ax=None, component: str = "density", **kwargs):
        """Optional matplotlib helper (lazy import; not needed for tests)."""
        import matplotlib.pyplot as plt
        values = self.component(component)
        if ax is None:
            _fig, ax = plt.subplots()
        mesh = ax.pcolormesh(self.x, self.y, values, shading="auto", **kwargs)
        ax.set_aspect("equal")
        return mesh

    def __repr__(self) -> str:  # concise, stable across numpy versions
        return ("Field(name=%r, shape=%s, t=%g, k_space=%s)"
                % (self.name, self.data.shape, self.t, self.is_k_space))
