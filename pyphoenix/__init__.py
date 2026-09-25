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
for _name, _module in (("Field", "pyphoenix.analysis"),
                       ("Ensemble", "pyphoenix.analysis"),
                       ("parameter_sweep", "pyphoenix.sweep"),
                       ("run_many", "pyphoenix.sweep")):
    try:
        _mod = __import__(_module, fromlist=[_name])
        globals()[_name] = getattr(_mod, _name)
        __all__.append(_name)
    except Exception:
        pass
