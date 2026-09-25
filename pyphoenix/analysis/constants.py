"""Physical constants and unit helpers for :mod:`pyphoenix.analysis`.

PHOENIX's examples work in a small set of units — length in µm, time in ps and
energy in meV or eV. The reduced Planck constant therefore appears in three
guises depending on the example:

===========================  ===================  ======================
name                         value                units
===========================  ===================  ======================
:data:`hbar` (alias          ``6.582119569e-1``   meV·ps
:data:`hbar_meV_ps`)
:data:`hbar_eV_ps`           ``6.582119569e-4``   eV·ps
:data:`hbar_SI`              ``1.054571817e-34``  J·s
===========================  ===================  ======================

The default effective mass is the one used by ``examples/example_5``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "hbar",
    "hbar_meV_ps",
    "hbar_eV_ps",
    "hbar_SI",
    "meff_default",
    "angular_frequency",
    "energy_from_frequency",
    "parabolic_dispersion",
]

hbar_meV_ps = 6.582119569e-1
hbar_eV_ps = 6.582119569e-4
hbar_SI = 1.054571817e-34

#: Alias kept for convenience in formulas written against meV·ps.
hbar = hbar_meV_ps

#: Default effective mass in meV·ps²/µm² (``examples/example_5``).
meff_default = 5.684e-1


def angular_frequency(freq: np.ndarray) -> np.ndarray:
    """Ordinary frequency (1/ps or 1/µm) → angular frequency ω = 2π·f."""
    return 2.0 * np.pi * np.asarray(freq, dtype=np.float64)


def energy_from_frequency(freq: np.ndarray, hbar: float = hbar_meV_ps) -> np.ndarray:
    """Ordinary frequency (1/ps) → energy ``ħω = 2π·f·ħ`` (default meV)."""
    return angular_frequency(freq) * hbar


def parabolic_dispersion(k: np.ndarray, *, hbar: float = hbar_meV_ps,
                         meff: float = meff_default) -> np.ndarray:
    """Free-particle dispersion ``ħ²k²/(2 m*)`` for momentum *k* (1/µm)."""
    k = np.asarray(k, dtype=np.float64)
    return hbar ** 2 * k ** 2 / (2.0 * meff)
