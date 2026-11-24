"""Read and write the files a PHOENIX run produces.

Only file formats live here -- there is no physics and no configuration.  The
wrapper always asks PHOENIX for ``--process output type npy`` and removes any legacy
format flag it is given: pyphoenix mode is NumPy-only and that **cannot be overridden**
(launch the PHOENIX binary directly for ``txt``/``.ash`` output).  So
:func:`save_matrix` writes plain NumPy ``.npy`` files and :func:`load_matrix`
reads them back.  Legacy ``.txt`` / ``.ash`` files are still accepted when
reading old results.
"""

from __future__ import annotations

import csv
import io as _io
import os
from pathlib import Path
from typing import Union

import numpy as np

__all__ = [
    "MATRIX_SUFFIXES",
    "load_matrix",
    "read_matrix",
    "save_matrix",
    "load_table",
    "load_analysis",
]

PathLike = Union[str, os.PathLike]

MATRIX_SUFFIXES = (".npy", ".ash", ".txt")


# ---------------------------------------------------------------------------
# matrices
# ---------------------------------------------------------------------------


def save_matrix(array: np.ndarray, path: PathLike) -> str:
    """Write *array* as a NumPy ``.npy`` file PHOENIX can load.

    PHOENIX stores host matrices as row-major ``float64`` or ``complex128``;
    the array shape is ``(N_r, N_c)``, i.e. ``(height/y, width/x)``.

    If *path* has no suffix, ``.npy`` is appended.  Any other suffix is
    rejected: pyphoenix mode is NumPy-only.
    """
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError("save_matrix expects a 2-D array, got shape %s" % (arr.shape,))

    target = Path(path)
    if target.suffix == "":
        target = target.with_suffix(".npy")
    elif target.suffix.lower() != ".npy":
        raise ValueError(
            "pyphoenix exports NumPy matrices only; expected a .npy path, got %r" % str(target)
        )

    dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.ascontiguousarray(arr, dtype=dtype), allow_pickle=False)
    return str(target)


def _load_npy(path: Path) -> np.ndarray:
    # A writer-side failure (a stream that could not be opened, a full disk)
    # leaves a 0-byte file behind. NumPy only reports the opaque
    # "EOFError: No data left in file", so name the real problem here.
    if path.stat().st_size == 0:
        raise ValueError(
            "matrix file '%s' is empty - the run's writer failed; check that "
            "run's log for a 'Cannot write matrix file' error" % path
        )
    return np.load(path, allow_pickle=False)


def _load_ash(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw[:8] != b"\x93PHOENIX":
        raise ValueError("'%s' is not a PHOENIX .ash matrix" % path)
    # Same container as .npy, only the 8-byte magic differs.
    return np.load(_io.BytesIO(b"\x93NUMPY" + raw[8:]), allow_pickle=False)


def _load_txt(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError("matrix file '%s' is empty" % path)

    header = lines[0].strip()
    tokens = header.replace(",", " ").split()
    if tokens and tokens[0] == "#":
        tokens = tokens[1:]
    has_shape = len(tokens) >= 3 and tokens[0] == "SIZE"

    rows = cols = 0
    body = lines
    if has_shape:
        try:
            cols = int(float(tokens[1]))
            rows = int(float(tokens[2]))
        except (IndexError, ValueError):
            has_shape = False
        else:
            body = lines[1:]

    values: list[float] = []
    for line in body:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values.extend(float(v) for v in stripped.split())

    if not has_shape:
        if not values:
            raise ValueError("matrix file '%s' has no values" % path)
        return np.asarray(values, dtype=np.float64).reshape(1, -1)

    count = rows * cols
    if len(values) < count:
        raise ValueError("matrix file '%s' is truncated" % path)
    real = np.asarray(values[:count], dtype=np.float64).reshape(rows, cols)
    if len(values) >= 2 * count:
        imag = np.asarray(values[count : 2 * count], dtype=np.float64).reshape(rows, cols)
        return real + 1j * imag
    return real


def load_matrix(path: PathLike) -> np.ndarray:
    """Read one PHOENIX matrix (``.npy``, ``.ash`` or legacy ``.txt``)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError("matrix file not found: %s" % target)

    suffix = target.suffix.lower()
    if suffix == ".npy":
        return _load_npy(target)
    if suffix == ".ash":
        return _load_ash(target)
    if suffix == ".txt":
        return _load_txt(target)
    raise ValueError("unsupported matrix file '%s' (expected .npy, .ash or .txt)" % target)


#: Alias kept for callers that prefer the explicit name.
read_matrix = load_matrix


# ---------------------------------------------------------------------------
# tables (scalar.txt / times.txt)
# ---------------------------------------------------------------------------


def _first_data_line(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return index
    return -1


def load_table(path: PathLike) -> dict[str, np.ndarray]:
    """Read a headerful whitespace/comma table into ``{column: ndarray}``."""
    target = Path(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    header_at = _first_data_line(lines)
    if header_at < 0:
        raise ValueError("table '%s' is empty" % target)

    header_line = lines[header_at].strip().lstrip("#").strip()
    delimiter = "," if "," in header_line else None
    names = [name.strip() for name in header_line.split(delimiter or None) if name.strip()]

    body = [line for line in lines[header_at + 1 :] if line.strip()]
    if not body:
        return {name: np.empty(0) for name in names}

    if delimiter is None:
        values = np.loadtxt(body, ndmin=2)
    else:
        values = np.loadtxt(body, delimiter=delimiter, ndmin=2)
    if values.ndim == 1:
        values = values.reshape(1, -1)

    return {
        name: values[:, index]
        for index, name in enumerate(names)
        if index < values.shape[1]
    }


# ---------------------------------------------------------------------------
# analysis CSVs (--trackPoint / --trackCut / --matrixStats / ...)
# ---------------------------------------------------------------------------


def _load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("CSV '%s' is empty" % path)

    names = [name.strip() for name in rows[0]]
    columns: dict[str, list[str]] = {name: [] for name in names}
    for row in rows[1:]:
        for index, name in enumerate(names):
            columns[name].append(row[index].strip() if index < len(row) else "")

    parsed: dict[str, np.ndarray] = {}
    for name, values in columns.items():
        try:
            parsed[name] = np.asarray([float(value) for value in values], dtype=np.float64)
        except ValueError:
            parsed[name] = np.asarray(values, dtype=object)
    return parsed


def load_analysis(path: PathLike) -> Union[dict[str, np.ndarray], dict[str, dict]]:
    """Read one tracker CSV, or every CSV in an ``analysis/`` directory.

    A directory returns ``{stem: columns}``.  A run directory that contains an
    ``analysis/`` subdirectory is resolved to that subdirectory.
    """
    target = Path(path)
    if target.is_dir():
        if (target / "analysis").is_dir():
            target = target / "analysis"
        return {
            file.stem: _load_csv(file)
            for file in sorted(target.glob("*.csv"))
        }
    return _load_csv(target)
