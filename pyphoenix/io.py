"""Matrix, table and analysis-CSV readers/writers for PHOENIX output.

This module is the single Python home for PHOENIX's on-disk formats:

* **matrices** — ``.txt`` (the ``# SIZE …`` text form), ``.npy`` (NumPy v1.0)
  and ``.ash`` (PHOENIX's re-tagged NumPy container). The text header carries
  geometry/time metadata (``LX/LY/DX/DY/TIME`` and optional ``OSC``), which
  :class:`MatrixMeta` exposes instead of discarding it.
* **tables** — whitespace or comma separated columns with a header line
  (``scalar.txt``, ``times.txt``).
* **analysis CSVs** — the ``analysis/*.csv`` files written by the headless
  ``--trackPoint`` / ``--trackCut`` / ``--matrixStats`` tooling.

Both the canonical PHOENIX header (``LX/LY/DX/DY/TIME/OSC``) and the legacy
positional header written by older example notebooks
(``# SIZE <cols> <rows> <xmax> <xmax> <dx> <dx> …``) are accepted; only the
canonical form is written going forward (decision D-PY-9).
"""

from __future__ import annotations

import csv
import io as _io
import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from pyphoenix.project import _ash_to_npy, _npy_to_ash, _write_npy

__all__ = [
    "MatrixMeta",
    "read_matrix",
    "read_matrix_meta",
    "save_matrix",
    "read_table",
    "read_analysis",
    "MATRIX_EXTS",
    "ANALYSIS_KINDS",
]

MATRIX_EXTS = (".txt", ".npy", ".ash")

# Analysis CSV kinds, keyed by the filename suffix they are written with.
ANALYSIS_KINDS = (
    ("_series.csv", "series"),
    ("_spectrum.csv", "spectrum"),
    ("_peaks.csv", "peaks"),
    ("_kymograph.csv", "kymograph"),
    ("_kfft.csv", "kfft"),
    ("_tfft.csv", "tfft"),
    ("_stats.csv", "stats"),
)


@dataclass
class MatrixMeta:
    """Geometry/time metadata parsed from a matrix's header (or inferred)."""

    cols: int = 0
    rows: int = 0
    lx: float = 0.0
    ly: float = 0.0
    dx: float = 1.0
    dy: float = 1.0
    time: float = 0.0
    t0: float = 0.0
    freq: float = 0.0
    sigma: float = 0.0
    is_complex: bool = False
    is_fft: bool = False
    dtype: str = ""
    raw_header: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def x(self) -> np.ndarray:
        """Cell-centre x coordinates implied by the header."""
        if self.cols <= 0:
            return np.array([])
        return np.linspace(-self.lx / 2, self.lx / 2, self.cols, endpoint=False)

    @property
    def y(self) -> np.ndarray:
        if self.rows <= 0:
            return np.array([])
        return np.linspace(-self.ly / 2, self.ly / 2, self.rows, endpoint=False)


# --- header parsing ---------------------------------------------------------

_CANONICAL_KEYS = ("LX", "LY", "DX", "DY", "TIME", "OSC", "T0", "FREQ", "SIGMA", "FFT")


def _parse_header_line(line: str, name_hint: str = "") -> MatrixMeta:
    meta = MatrixMeta(raw_header=line.rstrip("\r\n"))
    toks = meta.raw_header.replace(",", " ").split()
    if len(toks) < 4 or toks[0] != "#" or toks[1] != "SIZE":
        return meta
    try:
        meta.cols = int(float(toks[2]))
        meta.rows = int(float(toks[3]))
    except (ValueError, IndexError):
        return meta

    rest = toks[4:]
    body = [t for t in rest if t not in ("::", "PHOENIX_", "MATRIX", "::")]
    canonical = any(t in _CANONICAL_KEYS for t in body)

    if canonical:
        i = 0
        while i < len(body):
            key = body[i]
            if key in ("LX", "LY", "DX", "DY", "TIME", "T0", "FREQ", "SIGMA") and i + 1 < len(body):
                try:
                    value = float(body[i + 1])
                except ValueError:
                    i += 1
                    continue
                setattr(meta, {
                    "LX": "lx", "LY": "ly", "DX": "dx", "DY": "dy",
                    "TIME": "time", "T0": "t0", "FREQ": "freq", "SIGMA": "sigma",
                }[key], value)
                i += 2
                continue
            if key == "OSC":
                i += 1
                while i + 1 < len(body) and body[i] in ("T0", "FREQ", "SIGMA"):
                    try:
                        setattr(meta, {"T0": "t0", "FREQ": "freq", "SIGMA": "sigma"}[body[i]],
                                float(body[i + 1]))
                    except ValueError:
                        pass
                    i += 2
                continue
            if key == "FFT":
                meta.is_fft = True
            i += 1
    else:
        # Legacy positional header: SIZE <c> <r> <xmax> <ymax> <dx> <dy> <tag...>
        nums: list[float] = []
        for t in body:
            try:
                nums.append(float(t))
            except ValueError:
                break
        if len(nums) >= 4:
            meta.lx, meta.ly, meta.dx, meta.dy = nums[0], nums[1], nums[2], nums[3]

    # FFT-space files keep a normal header but with reciprocal units: the
    # reported "length" is -N_c/N_c = -1 and dx = 2/N_c, so |LX| = cols*dx/2.
    if meta.dx and meta.cols and meta.lx < 0 and abs(meta.lx) * 2.0 >= meta.cols * meta.dx - 1e-6:
        meta.is_fft = True
    if "fft" in os.path.basename(name_hint).lower():
        meta.is_fft = True
    return meta


# --- matrix reading ---------------------------------------------------------

def _decode_txt(text: str, name_hint: str = "") -> tuple[np.ndarray, MatrixMeta]:
    lines = text.splitlines()
    header = lines[0] if lines else ""
    meta = _parse_header_line(header, name_hint)
    values: list[float] = []
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        values.extend(float(x) for x in line.split())
    if meta.cols > 0 and meta.rows > 0:
        n = meta.cols * meta.rows
        if len(values) < n:
            raise ValueError("text matrix is truncated")
        re_block = np.asarray(values[:n], dtype=np.float64).reshape(meta.rows, meta.cols)
        if len(values) >= 2 * n:
            im_block = np.asarray(values[n : 2 * n], dtype=np.float64).reshape(meta.rows, meta.cols)
            arr = re_block + 1j * im_block
            meta.is_complex = True
        else:
            arr = re_block
    else:
        if not values:
            raise ValueError("text matrix has no values")
        arr = np.asarray(values, dtype=np.float64).reshape(1, -1)
        meta.rows, meta.cols = arr.shape
    meta.dtype = str(arr.dtype)
    return np.ascontiguousarray(arr), meta


def read_matrix_meta(file) -> tuple[np.ndarray, MatrixMeta]:
    """Read a PHOENIX matrix file, returning ``(array, MatrixMeta)``."""
    ext = os.path.splitext(file)[1].lower()
    if ext == ".npy":
        arr = np.ascontiguousarray(np.load(file, allow_pickle=False))
        meta = MatrixMeta(rows=arr.shape[0], cols=arr.shape[1] if arr.ndim > 1 else 1,
                          dtype=str(arr.dtype), is_complex=np.iscomplexobj(arr))
        if "fft" in os.path.basename(file).lower():
            meta.is_fft = True
        return arr, meta
    if ext == ".ash":
        with open(file, "rb") as handle:
            payload = _ash_to_npy(handle.read())
        arr = np.ascontiguousarray(np.load(_io.BytesIO(payload), allow_pickle=False))
        meta = MatrixMeta(rows=arr.shape[0], cols=arr.shape[1] if arr.ndim > 1 else 1,
                          dtype=str(arr.dtype), is_complex=np.iscomplexobj(arr))
        if "fft" in os.path.basename(file).lower():
            meta.is_fft = True
        return arr, meta
    if ext == ".txt":
        with open(file, "r", errors="replace") as handle:
            text = handle.read()
        return _decode_txt(text, name_hint=file)
    raise ValueError("unsupported matrix file '%s'" % file)


def read_matrix(file) -> np.ndarray:
    """Read a PHOENIX matrix file and return only the array."""
    return read_matrix_meta(file)[0]


# --- matrix writing ---------------------------------------------------------

def _txt_bytes(arr: np.ndarray, header: str) -> bytes:
    rows, cols = arr.shape
    out = [header]
    blocks = [arr.real, arr.imag] if np.iscomplexobj(arr) else [arr]
    for block in blocks:
        for r in range(rows):
            out.append(" ".join(repr(float(v)) for v in block[r]) + " ")
    return ("\n".join(out) + "\n").encode("ascii")


def save_matrix(
    array: np.ndarray,
    file,
    *,
    dx: float = 1.0,
    dy: float = 1.0,
    lx: Optional[float] = None,
    ly: Optional[float] = None,
    time: float = 0.0,
    header_extra: str = "",
    fmt: Optional[str] = None,
) -> str:
    """Write *array* to *file* in PHOENIX's canonical matrix form.

    The header is ``# SIZE <cols> <rows> LX <lx> LY <ly> DX <dx> DY <dy> TIME
    <t>[ <header_extra>] :: PHOENIX_ MATRIX``; complex arrays are written as a
    real block followed by an imaginary block (row-major). ``.npy``/``.ash``
    targets write the corresponding binary container instead.
    """
    arr = np.ascontiguousarray(array)
    if arr.ndim != 2:
        raise ValueError("save_matrix expects a 2-D array, got shape %s" % (arr.shape,))
    rows, cols = arr.shape
    lx = cols * dx if lx is None else lx
    ly = rows * dy if ly is None else ly
    fmt = (fmt or os.path.splitext(str(file))[1].lstrip(".") or "txt").lower()
    if fmt in ("numpy",):
        fmt = "npy"
    if fmt in ("phoenix",):
        fmt = "ash"

    if fmt == "npy":
        with open(file, "wb") as handle:
            handle.write(_write_npy(arr))
        return str(file)
    if fmt == "ash":
        with open(file, "wb") as handle:
            handle.write(_npy_to_ash(_write_npy(arr)))
        return str(file)
    if fmt != "txt":
        raise ValueError("unsupported matrix format '%s'" % fmt)

    header = "# SIZE %d %d LX %s LY %s DX %s DY %s TIME %s" % (
        cols, rows, repr(float(lx)), repr(float(ly)), repr(float(dx)), repr(float(dy)),
        repr(float(time)))
    if header_extra:
        header += " " + header_extra
    header += " :: PHOENIX_ MATRIX"
    with open(file, "wb") as handle:
        handle.write(_txt_bytes(arr, header))
    return str(file)


# --- tables -----------------------------------------------------------------

def _header_index(lines: list[str]) -> int:
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return i
    return -1


def read_table(file, delimiter: Optional[str] = None) -> dict[str, np.ndarray]:
    """Read a headerful table into ``{column_name: ndarray}``.

    Comma vs whitespace is auto-detected from the header line unless
    *delimiter* is given explicitly. Comment lines (``#``) are skipped.
    """
    with open(file, "r", errors="replace") as handle:
        lines = handle.read().splitlines()
    header_at = _header_index(lines)
    if header_at < 0:
        raise ValueError("empty table file '%s'" % file)
    header_line = lines[header_at].strip()
    if delimiter is None:
        delimiter = "," if "," in header_line else None
    header = header_line.lstrip("#").strip().split(delimiter)
    header = [h.strip() for h in header if h.strip()]
    body = lines[header_at + 1 :]
    if delimiter is None:
        values = np.loadtxt(body, ndmin=2)
    else:
        values = np.loadtxt(body, delimiter=delimiter, ndmin=2)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    columns: dict[str, np.ndarray] = {}
    for i, name in enumerate(header):
        if i < values.shape[1]:
            columns[name] = values[:, i]
    return columns


# --- analysis CSVs ----------------------------------------------------------

def _csv_columns(file, delimiter: str = ",") -> dict[str, list[str]]:
    with open(file, "r", errors="replace") as handle:
        rows = [row for row in csv.reader(handle, delimiter=delimiter)]
    rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("empty CSV '%s'" % file)
    header = [h.strip() for h in rows[0]]
    columns: dict[str, list[str]] = {name: [] for name in header}
    for row in rows[1:]:
        for i, name in enumerate(header):
            columns[name].append(row[i].strip() if i < len(row) else "")
    return columns


def _as_float(values: list[str]) -> Optional[np.ndarray]:
    try:
        return np.asarray([float(v) for v in values], dtype=np.float64)
    except (ValueError, TypeError):
        return None


def _numeric(columns: dict[str, list[str]], *names: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in names:
        col = columns.get(name)
        if col is None:
            continue
        arr = _as_float(col)
        out[name] = arr if arr is not None else np.asarray(col, dtype=object)
    return out


def _kind_of(file) -> Optional[str]:
    name = os.path.basename(str(file)).lower()
    for suffix, kind in ANALYSIS_KINDS:
        if name.endswith(suffix):
            return kind
    return None


def _read_analysis_file(file, kind: Optional[str] = None):
    kind = kind or _kind_of(file)
    if kind is None:
        raise ValueError("cannot infer analysis kind from '%s'" % file)
    columns = _csv_columns(file)

    if kind == "series":
        return _numeric(columns, "time_ps", "abs", "re", "im", "arg")
    if kind == "spectrum":
        return _numeric(columns, "freq_1ps", "mag", "phase")
    if kind == "peaks":
        return _numeric(columns, "track", "t", "freq_1ps", "amplitude",
                        "fwhm_1ps", "q", "rel_power")
    if kind == "stats":
        return _numeric(columns, "time_ps", "max_abs", "max_abs2", "min_re",
                        "max_re", "min_im", "max_im", "mean_abs")
    if kind == "kymograph":
        times = _as_float(columns.get("time_ps", []))
        x_keys = [k for k in columns if re.fullmatch(r"x_\d+", k)]
        x_keys.sort(key=lambda k: int(k.split("_")[1]))
        data = np.column_stack([_as_float(columns[k]) for k in x_keys]) if x_keys else np.empty((0, 0))
        return {"time_ps": times, "x": np.arange(len(x_keys)), "data": data}
    if kind == "kfft":
        frame = _as_float(columns.get("frame", []))
        tab = _numeric(columns, "k_1um", "mag", "phase")
        rows = len(frame)
        n_frames = int(frame.max()) + 1 if rows else 0
        n_k = rows // n_frames if n_frames else 0
        out = {"frame": frame}
        for key in ("k_1um", "mag", "phase"):
            if key in tab:
                out[key] = tab[key].reshape(n_frames, n_k) if n_k else tab[key]
        return out
    if kind == "tfft":
        freq = _as_float(columns.get("freq_1ps", []))
        xs = _as_float(columns.get("x", []))
        n_x = int(xs.max()) + 1 if xs is not None and len(xs) else 0
        rows = len(freq)
        n_freq = rows // n_x if n_x else 0
        out = {"x": np.arange(n_x)}
        if n_freq:
            out["freq_1ps"] = freq[::n_x][:n_freq]
            for key in ("mag", "phase"):
                tab = _numeric(columns, key)
                if key in tab:
                    out[key] = tab[key].reshape(n_freq, n_x)
        return out
    raise ValueError("unsupported analysis kind '%s'" % kind)


def read_analysis(file_or_dir, kind: Optional[str] = None):
    """Read one analysis CSV, or scan a directory into ``{stem: parsed}``.

    ``kind`` is inferred from the filename suffix (``_series.csv``,
    ``_spectrum.csv``, ``_peaks.csv``, ``_kymograph.csv``, ``_kfft.csv``,
    ``_tfft.csv``, ``_stats.csv``) when not given.
    """
    if os.path.isdir(file_or_dir):
        out = {}
        for name in sorted(os.listdir(file_or_dir)):
            if not name.lower().endswith(".csv"):
                continue
            stem = os.path.splitext(name)[0]
            out[stem] = _read_analysis_file(os.path.join(file_or_dir, name))
        return out
    return _read_analysis_file(file_or_dir, kind=kind)
