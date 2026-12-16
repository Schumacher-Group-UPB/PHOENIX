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
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

__all__ = [
    "MATRIX_SUFFIXES",
    "load_matrix",
    "load_patches",
    "Patch",
    "Patches",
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
# refinement-zone patches
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Patch:
    """The core of one refinement zone of one state matrix.

    ``data`` has shape ``(h, w)`` (row, column) and holds the zone's cells at
    resolution ``factor = 2**level``.  Cell ``(r, c)`` sits at
    ``(x_origin + c * dx, y_origin + r * dy)`` in micrometres.
    """

    level: int  #: Refinement level ``l``; the resolution is ``x2**l``.
    zone: int  #: Index of the zone in the run's zone list.
    base_rect: tuple  #: ``(x0, y0, x1, y1)`` base cells of the zone, end exclusive.
    cell_origin: tuple  #: ``(gx0, gy0)`` level cell of the first core column and row.
    x_origin: float  #: Physical x of the first core column [um].
    y_origin: float  #: Physical y of the first core row [um].
    dx: float  #: Level cell spacing along x [um].
    dy: float  #: Level cell spacing along y [um].
    data: np.ndarray  #: Complex core values, shape ``(h, w)``.

    @property
    def factor(self) -> int:
        """Resolution factor ``2**level`` against the base grid."""
        return 2**self.level

    @property
    def x(self) -> np.ndarray:
        """Physical x of the core columns [um]."""
        return self.x_origin + self.dx * np.arange(self.data.shape[1])

    @property
    def y(self) -> np.ndarray:
        """Physical y of the core rows [um]."""
        return self.y_origin + self.dy * np.arange(self.data.shape[0])


@dataclass(frozen=True)
class Patches:
    """All zone cores of one state matrix at one time, as :func:`load_patches` returns them."""

    t: float  #: Simulation time [ps].
    patches: tuple  #: :class:`Patch` entries in zone-list order.

    def level(self, level: int) -> list:
        """The patches of one refinement level."""
        return [p for p in self.patches if p.level == level]

    def sample(self, x, y, fill: complex = np.nan) -> np.ndarray:
        """Compose the patches onto the grid ``y`` (rows) by ``x`` (columns).

        Each grid point takes the value of the cell of the finest patch that
        contains it (nearest cell, no interpolation); points outside every patch
        get ``fill``.  Coordinates are physical positions in micrometres.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.full((y.size, x.size), fill, dtype=np.complex128)
        for patch in sorted(self.patches, key=lambda p: p.level):
            rows, cols = patch.data.shape
            ci = np.floor((x - patch.x_origin) / patch.dx + 0.5).astype(np.int64)
            ri = np.floor((y - patch.y_origin) / patch.dy + 0.5).astype(np.int64)
            cin = (ci >= 0) & (ci < cols)
            rin = (ri >= 0) & (ri < rows)
            if cin.any() and rin.any():
                out[np.ix_(rin, cin)] = patch.data[np.ix_(ri[rin], ci[cin])]
        return out


_PATCH_META_COLUMNS = ("level", "zone", "bx0", "by0", "bx1", "by1", "gx0", "gy0", "w", "h", "x_origin", "y_origin", "dx", "dy")


def _patch_from_meta(row: dict, data: np.ndarray) -> Patch:
    return Patch(
        level=int(row["level"]),
        zone=int(row["zone"]),
        base_rect=(int(row["bx0"]), int(row["by0"]), int(row["bx1"]), int(row["by1"])),
        cell_origin=(int(row["gx0"]), int(row["gy0"])),
        x_origin=float(row["x_origin"]),
        y_origin=float(row["y_origin"]),
        dx=float(row["dx"]),
        dy=float(row["dy"]),
        data=data,
    )


def _load_patches_npz(path: Path) -> Patches:
    with np.load(path, allow_pickle=False) as archive:
        meta = archive["meta"]
        t = float(archive["t"].reshape(-1)[0])
        patches = []
        for values in meta:
            row = dict(zip(_PATCH_META_COLUMNS, values))
            patches.append(_patch_from_meta(row, np.array(archive["level%d_zone%d" % (row["level"], row["zone"])])))
    return Patches(t=t, patches=tuple(patches))


def _load_patches_txt(path: Path) -> Patches:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    patches = []
    t = 0.0
    position = 0
    while position < len(lines):
        header = lines[position].split()
        if not header:
            position += 1
            continue
        if header[:2] != ["#", "SIZE"]:
            raise ValueError("patch file '%s': expected a '# SIZE' header, got %r" % (path, lines[position][:60]))
        cols, rows = int(header[2]), int(header[3])
        fields = {key: float(value) for key, value in zip(header[4::2], header[5::2]) if key.isupper()}
        meta = {
            "level": fields["LEVEL"],
            "zone": fields["ZONE"],
            "bx0": fields["BX0"],
            "by0": fields["BY0"],
            "bx1": fields["BX1"],
            "by1": fields["BY1"],
            "gx0": fields["GX0"],
            "gy0": fields["GY0"],
            "x_origin": fields["XORIGIN"],
            "y_origin": fields["YORIGIN"],
            "dx": fields["DX"],
            "dy": fields["DY"],
        }
        t = fields["TIME"]
        body = lines[position + 1 : position + 1 + 2 * rows]
        if len(body) < 2 * rows:
            raise ValueError("patch file '%s' is truncated" % path)
        values = np.array([[float(v) for v in line.split()] for line in body], dtype=np.float64)
        data = values[:rows].reshape(rows, cols) + 1j * values[rows:].reshape(rows, cols)
        patches.append(_patch_from_meta(meta, data))
        position += 1 + 2 * rows
    return Patches(t=t, patches=tuple(patches))


def load_patches(path: PathLike) -> Patches:
    """Read the refinement-zone patch file of a matrix (``<name>.patches.npz`` or ``<name>.patches.txt``).

    A run with refinement zones writes one such file next to every state matrix
    it writes in full (initial, interval, history, final, ``at``), holding the
    core of every zone at its own resolution.  The result lists the zones with
    their level, base-cell rectangle, physical origin, spacing and complex data;
    :meth:`Patches.sample` composes them onto a plotting grid.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError("patch file not found: %s" % target)
    suffix = target.suffix.lower()
    if suffix == ".npz":
        return _load_patches_npz(target)
    if suffix == ".txt":
        return _load_patches_txt(target)
    raise ValueError("unsupported patch file '%s' (expected .npz or .txt)" % target)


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
