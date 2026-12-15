"""A thin Python wrapper around the PHOENIX solver.

Everything is driven by a normal command-line argument list::

    import pyphoenix as px

    run = px.run(["--system", "gpscalar", "--N", 128, 128, ...], path="results")

    runs = px.results("results")      # scan what is on disk (no re-run)
    psi = runs.latest().load("psi")

Launching and reading are deliberately separate: :func:`run` / :func:`run_batch`
return launch records (:class:`Run` / :class:`Batch`) that only say what was
started and where, and :func:`results` finds the data again in a later session.
The wrapper only helps with finding the binary, launching runs (``--runs``),
and reading/writing PHOENIX files.  PHOENIX itself always writes NumPy matrices
in pyphoenix mode.
"""

from __future__ import annotations

from pyphoenix._version import __version__
from pyphoenix.binary import (
    PHOENIX_PATH_ENV,
    PHOENIX_STEMS,
    BinaryNotFoundError,
    find_binary,
)
from pyphoenix.io import (
    MATRIX_SUFFIXES,
    load_analysis,
    load_matrix,
    load_patches,
    load_table,
    Patch,
    Patches,
    read_matrix,
    save_matrix,
)
from pyphoenix.results import Result, Results, is_complete, results
from pyphoenix.container import (
    Capabilities,
    ContainerError,
    image_reference,
    probe,
    pull,
)
from pyphoenix.runner import (
    Batch,
    PhoenixError,
    Run,
    prepare,
    run,
    run_batch,
    runstring,
)

__all__ = [
    "__version__",
    "PHOENIX_PATH_ENV",
    "PHOENIX_STEMS",
    "BinaryNotFoundError",
    "find_binary",
    "run",
    "run_batch",
    "prepare",
    "runstring",
    "Run",
    "Batch",
    "PhoenixError",
    "results",
    "Result",
    "Results",
    "is_complete",
    "MATRIX_SUFFIXES",
    "save_matrix",
    "load_matrix",
    "load_patches",
    "Patch",
    "Patches",
    "read_matrix",
    "load_table",
    "load_analysis",
    "Capabilities",
    "ContainerError",
    "image_reference",
    "probe",
    "pull",
]
