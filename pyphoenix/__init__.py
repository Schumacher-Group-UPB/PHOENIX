"""pyphoenix — configure, launch and evaluate PHOENIX simulations.

Notebook-first, but importable without IPython. The primary API is
``Simulation`` → ``RunConfig`` → ``RunResult``; legacy dict configs are still
accepted (see :meth:`RunConfig.from_dict`).
"""

from __future__ import annotations

from pyphoenix._version import __version__
from pyphoenix.binary import (
    BinaryInfo,
    BinaryNotFoundError,
    Capabilities,
    capabilities,
    find_binary,
)
from pyphoenix.config import RunConfig
from pyphoenix.devices import (
    Device,
    backends,
    devices,
    pick_devices,
    precisions,
    rng_engines,
    systems,
)
from pyphoenix.io import (
    MatrixMeta,
    read_analysis,
    read_matrix,
    read_matrix_meta,
    read_table,
    save_matrix,
)
from pyphoenix.manifest import RunRecord, Workspace, config_hash
from pyphoenix.project import PhoenixProject, load_phoenix
from pyphoenix.results import (
    find,
    latest_dir,
    latest_file,
    list_results,
    load,
    load_all,
    print_results,
)
from pyphoenix.runner import RunHandle, RunResult, Simulation

__all__ = [
    "__version__",
    # discovery / capabilities
    "find_binary",
    "capabilities",
    "BinaryInfo",
    "BinaryNotFoundError",
    "Capabilities",
    "devices",
    "backends",
    "precisions",
    "rng_engines",
    "systems",
    "pick_devices",
    "Device",
    # configuration / execution
    "Simulation",
    "RunConfig",
    "RunHandle",
    "RunResult",
    "Workspace",
    "RunRecord",
    "config_hash",
    # IO
    "MatrixMeta",
    "read_matrix",
    "read_matrix_meta",
    "save_matrix",
    "read_table",
    "read_analysis",
    # results discovery
    "find",
    "latest_dir",
    "latest_file",
    "list_results",
    "load",
    "load_all",
    "print_results",
    # projects
    "PhoenixProject",
    "load_phoenix",
]

# M2/M3 surface: exported as it lands without breaking this module's import.
_M2_NAMES = (
    "Field", "History", "Ensemble",
    "radial_profile", "angular_profile", "phase_unwrap", "winding_number",
    "find_vortices",
    "spatial_psd", "radial_psd", "temporal_psd", "condensate_fraction",
    "dominant_k", "mode_decomposition", "mode_populations", "fit_peaks",
    "g1", "g2_zero", "center_disk", "twa_moments", "quantum_coherence_zeta",
    "linear_response", "ResponseResult", "nonhermitian_2x2_eigenvalues",
    "hbar", "hbar_meV_ps", "hbar_eV_ps", "hbar_SI", "meff_default",
)
for _name in _M2_NAMES:
    try:
        _mod = __import__("pyphoenix.analysis", fromlist=[_name])
        globals()[_name] = getattr(_mod, _name)
        __all__.append(_name)
    except Exception:
        pass
try:
    from pyphoenix import analysis as analysis  # noqa: F401
    __all__.append("analysis")
except Exception:
    pass

try:
    from pyphoenix.sweep import (
        Job,
        RunResultSummary,
        Sweep,
        SweepResult,
        parameter_sweep,
        run_many,
    )
    __all__ += ["parameter_sweep", "run_many", "Sweep", "SweepResult",
                "RunResultSummary", "Job"]
except Exception:
    pass
