"""``pyphoenix.analysis`` — GUI-free physics postprocessing for PHOENIX output.

The public surface is grouped by concern:

* :class:`Field` — a 2-D complex field with ``x``/``y``/``k`` axes.
* **profiles** — :func:`radial_profile`, :func:`angular_profile`,
  :func:`phase_unwrap`, :func:`winding_number`, :func:`find_vortices`.
* **spectra** — :func:`spatial_psd`, :func:`radial_psd`, :func:`temporal_psd`,
  :func:`condensate_fraction`, :func:`dominant_k`, :func:`mode_decomposition`,
  :func:`mode_populations`, :func:`fit_peaks`.
* **correlations** — :func:`g1`, :func:`g2_zero`, :func:`center_disk`,
  :func:`twa_moments`, :func:`quantum_coherence_zeta`.
* **response** — :func:`linear_response`, :func:`nonhermitian_2x2_eigenvalues`.
* :class:`History` and :class:`Ensemble` — chunked history and run ensembles.

Only ``numpy``/``scipy`` are required to import this package; ``xarray``,
``dask`` and ``matplotlib`` are imported lazily by the helpers that need them.
"""

from __future__ import annotations

from pyphoenix.analysis.constants import (
    angular_frequency,
    energy_from_frequency,
    hbar,
    hbar_eV_ps,
    hbar_meV_ps,
    hbar_SI,
    meff_default,
    parabolic_dispersion,
)
from pyphoenix.analysis.correlations import (
    center_disk,
    g1,
    g2_zero,
    quantum_coherence_zeta,
    twa_moments,
)
from pyphoenix.analysis.ensemble import Ensemble
from pyphoenix.analysis.field import Field
from pyphoenix.analysis.history import History
from pyphoenix.analysis.profiles import (
    angular_profile,
    find_vortices,
    phase_unwrap,
    radial_profile,
    winding_number,
)
from pyphoenix.analysis.response import (
    ResponseResult,
    linear_response,
    nonhermitian_2x2_eigenvalues,
)
from pyphoenix.analysis.spectra import (
    condensate_fraction,
    dominant_k,
    fit_peaks,
    mode_decomposition,
    mode_populations,
    radial_psd,
    spatial_psd,
    temporal_psd,
)

__all__ = [
    # constants
    "hbar", "hbar_meV_ps", "hbar_eV_ps", "hbar_SI", "meff_default",
    "angular_frequency", "energy_from_frequency", "parabolic_dispersion",
    # fields / containers
    "Field", "History", "Ensemble",
    # profiles
    "radial_profile", "angular_profile", "phase_unwrap", "winding_number",
    "find_vortices",
    # spectra
    "spatial_psd", "radial_psd", "temporal_psd", "condensate_fraction",
    "dominant_k", "mode_decomposition", "mode_populations", "fit_peaks",
    # correlations
    "g1", "g2_zero", "center_disk", "twa_moments", "quantum_coherence_zeta",
    # response
    "ResponseResult", "linear_response", "nonhermitian_2x2_eigenvalues",
]
