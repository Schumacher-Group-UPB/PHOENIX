"""Chunked, memory-friendly access to PHOENIX's ``timeoutput/`` frame series.

A :class:`History` discovers the per-frame matrix files written by
``--historyMatrix``, orders them by simulation time and exposes them as a
``(n_t, n_y, n_x)`` stack without forcing it into RAM: by default the stack is
materialised to an on-disk ``.npy`` memmap. A dask-backed view is available when
the optional ``[dask]`` extra is installed.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from typing import Optional, Sequence, Tuple

import numpy as np

from pyphoenix.analysis.field import Field
from pyphoenix.io import MATRIX_EXTS, read_matrix, read_matrix_meta

__all__ = ["History"]


def _parse_frame(name: str) -> Tuple[str, Optional[float]]:
    """Split a frame filename into ``(prefix, time)``; time may be ``None``."""
    stem, ext = os.path.splitext(os.path.basename(name))
    if ext.lower() not in MATRIX_EXTS:
        return stem, None
    if "_" not in stem:
        return stem, None
    head, tail = stem.rsplit("_", 1)
    try:
        return head, float(tail)
    except ValueError:
        return stem, None


def _resolve_root(path: str) -> str:
    path = os.path.abspath(path)
    if os.path.isdir(os.path.join(path, "timeoutput")):
        return os.path.join(path, "timeoutput")
    if os.path.isdir(path):
        return path
    raise FileNotFoundError("no timeoutput directory at %s" % path)


class History:
    """A time series of 2-D PHOENIX matrices."""

    def __init__(self, path: str, chunk: int = 256, mmap: bool = True,
                 matrix: Optional[str] = None, cache_dir: Optional[str] = None):
        self.path = _resolve_root(path)
        self.chunk = int(chunk)
        self.mmap = bool(mmap)
        self.cache_dir = cache_dir
        self._array: Optional[np.ndarray] = None
        self._files: list[str] = []
        self._times: Optional[np.ndarray] = None
        self._shape: Optional[Tuple[int, int, int]] = None
        self._template: Optional[Field] = None
        self.matrix = matrix or ""
        self._discover(matrix)

    # --- discovery ------------------------------------------------------

    def _discover(self, matrix: Optional[str]) -> None:
        names = [n for n in sorted(os.listdir(self.path))
                 if os.path.splitext(n)[1].lower() in MATRIX_EXTS]
        entries = [(n,) + _parse_frame(n) for n in names]
        if matrix:
            entries = [e for e in entries if e[1] == matrix or e[0].startswith(matrix)]
        if not entries:
            raise FileNotFoundError("no matrix frames matching %r in %s"
                                    % (matrix or "*", self.path))
        prefixes: dict[str, int] = {}
        for _name, prefix, _t in entries:
            prefixes[prefix] = prefixes.get(prefix, 0) + 1
        self.matrix = matrix or max(prefixes, key=lambda p: (prefixes[p], p))
        entries = [e for e in entries if e[1] == self.matrix or e[0].startswith(self.matrix)]
        entries.sort(key=lambda e: (e[2] if e[2] is not None else np.inf, e[0]))
        self._files = [os.path.join(self.path, e[0]) for e in entries]
        times = [e[2] for e in entries]
        self._times = np.asarray([t if t is not None else np.nan for t in times],
                                 dtype=np.float64)

    def _ensure_times(self) -> None:
        if self._times is not None and np.all(np.isfinite(self._times)):
            return
        out = []
        for i, file in enumerate(self._files):
            t = self._times[i] if self._times is not None else np.nan
            if not np.isfinite(t):
                _arr, meta = read_matrix_meta(file)
                t = meta.time
            out.append(t)
        self._times = np.asarray(out, dtype=np.float64)

    # --- construction from memory --------------------------------------

    @classmethod
    def from_array(cls, array: np.ndarray, times=None, meta=None,
                   name: str = "", mmap: bool = False) -> "History":
        """Build an in-memory :class:`History` from a ``(n_t, n_y, n_x)`` array."""
        arr = np.asarray(array)
        if arr.ndim != 3:
            raise ValueError("History.from_array expects (n_t, n_y, n_x), got %s"
                             % (arr.shape,))
        obj = cls.__new__(cls)
        obj.path = ""
        obj.chunk = int(max(1, arr.shape[0]))
        obj.mmap = bool(mmap)
        obj.cache_dir = None
        obj._array = arr
        obj._files = []
        obj.matrix = name
        if times is None:
            obj._times = np.arange(arr.shape[0], dtype=np.float64)
        else:
            obj._times = np.asarray(times, dtype=np.float64)
        obj._shape = tuple(int(v) for v in arr.shape)
        obj._template = Field.from_matrix(name, arr[0], meta)
        return obj

    # --- metadata -------------------------------------------------------

    @property
    def times(self) -> np.ndarray:
        self._ensure_times()
        return self._times

    @property
    def n_frames(self) -> int:
        if self._shape is not None:
            return self._shape[0]
        return len(self._files)

    @property
    def shape(self) -> Tuple[int, int, int]:
        if self._shape is None:
            self._load_template()
        return self._shape  # type: ignore[return-value]

    def _load_template(self) -> None:
        if self._template is None:
            if self._array is not None:
                frame = self._array[0]
                self._template = Field.from_matrix(self.matrix, frame)
            else:
                self._template = Field.from_file(self._files[0], name=self.matrix)
        ny, nx = self._template.data.shape
        self._shape = (len(self._files), ny, nx)

    @property
    def dtype(self) -> np.dtype:
        if self._array is not None:
            return self._array.dtype
        return np.dtype(read_matrix(self._files[0]).dtype)

    # --- materialisation ------------------------------------------------

    def _memmap_path(self) -> str:
        if self.cache_dir:
            cache = self.cache_dir
        else:
            env = os.environ.get("PHOENIX_CACHE_DIR")
            base = os.path.join(env, "history") if env else \
                os.path.join(tempfile.gettempdir(), "pyphoenix_history")
            cache = base
        os.makedirs(cache, exist_ok=True)
        sig = "|".join("%s:%d:%.6f" % (os.path.basename(f), os.path.getsize(f),
                                       os.path.getmtime(f)) for f in self._files)
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        return os.path.join(cache, "%s_%s.npy" % (self.matrix or "frames", digest))

    def _materialise(self) -> None:
        nt, ny, nx = self.shape
        first = read_matrix(self._files[0])
        dtype = np.complex128 if np.iscomplexobj(first) else np.float64
        if self.mmap:
            path = self._memmap_path()
            try:
                arr = np.lib.format.open_memmap(path, mode="r+")
                if arr.shape != (nt, ny, nx) or arr.dtype != dtype:
                    arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                                    shape=(nt, ny, nx))
            except (OSError, ValueError):
                arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                                shape=(nt, ny, nx))
        else:
            arr = np.empty((nt, ny, nx), dtype=dtype)
        for i, file in enumerate(self._files):
            frame = read_matrix(file)
            if frame.shape != (ny, nx):
                raise ValueError("frame %s shape %s disagrees with %s"
                                 % (file, frame.shape, (ny, nx)))
            arr[i] = frame
        if self.mmap:
            arr.flush()
        self._array = arr

    def to_array(self) -> np.ndarray:
        """Return the full ``(n_t, n_y, n_x)`` stack (materialising it once)."""
        if self._array is None:
            self._materialise()
        return self._array

    def close(self) -> None:
        """Release the on-disk memmap handle (safe to call more than once).

        Later access re-materialises the stack from the frame files.
        """
        arr = self._array
        mmap = getattr(arr, "_mmap", None)
        if mmap is not None and not mmap.closed:
            try:
                arr.flush()
            except Exception:
                pass
            try:
                mmap.close()
            except Exception:
                pass
        self._array = None

    def __array__(self, dtype=None) -> np.ndarray:
        arr = self.to_array()
        return arr.astype(dtype) if dtype is not None else arr

    # --- element access -------------------------------------------------

    def field(self, i: int) -> Field:
        """The *i*-th frame as a :class:`Field` (time taken from :attr:`times`)."""
        data = self.to_array()[i]
        t = float(self.times[i])
        return Field(data=data, meta=self._template.meta, name=self.matrix, t=t,
                     x=self._template.x, y=self._template.y)

    def __getitem__(self, i):
        if isinstance(i, slice):
            idx = range(*i.indices(self.n_frames))
            return [self.field(j) for j in idx]
        if i < 0:
            i += self.n_frames
        return self.field(int(i))

    def __len__(self) -> int:
        return self.n_frames

    # --- slicing / resampling ------------------------------------------

    def _subset(self, indices: Sequence[int], times: Optional[np.ndarray] = None) -> "History":
        arr = self.to_array()[list(indices)]
        t = self.times[list(indices)] if times is None else times
        return History.from_array(arr, times=t, meta=self._template.meta,
                                  name=self.matrix, mmap=self.mmap)

    def select(self, t_range: Tuple[float, float]) -> "History":
        """Restrict to the inclusive time window *t_range*."""
        lo, hi = float(t_range[0]), float(t_range[1])
        idx = np.nonzero((self.times >= lo) & (self.times <= hi))[0]
        if idx.size == 0:
            raise ValueError("no frames in time window %s" % (t_range,))
        return self._subset(idx)

    def downsample(self, n: int) -> "History":
        """Keep every *n*-th frame."""
        n = int(n)
        if n < 1:
            raise ValueError("downsample factor must be >= 1")
        return self._subset(list(range(0, self.n_frames, n)))

    def block_mean(self, n: int) -> "History":
        """Average consecutive blocks of *n* frames."""
        n = int(n)
        if n < 1:
            raise ValueError("block size must be >= 1")
        nt = self.n_frames
        usable = (nt // n) * n
        if usable == 0:
            raise ValueError("block size %d exceeds %d frames" % (n, nt))
        arr = self.to_array()[:usable].reshape(nt // n, n, *self.shape[1:]).mean(axis=1)
        times = self.times[:usable].reshape(nt // n, n).mean(axis=1)
        return History.from_array(arr, times=times, meta=self._template.meta,
                                  name=self.matrix, mmap=self.mmap)

    # --- optional dask --------------------------------------------------

    def to_dask(self):
        """A chunked :class:`dask.array.Array` view (requires the ``[dask]`` extra)."""
        try:
            import dask.array as da
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("dask is required for History.to_dask(); "
                              "install pyphoenix[dask]") from exc
        nt, ny, nx = self.shape
        return da.from_array(self.to_array(), chunks=(min(self.chunk, nt), ny, nx))

    def __repr__(self) -> str:
        return ("History(matrix=%r, frames=%d, shape=%s, mmap=%s)"
                % (self.matrix, self.n_frames, self.shape, self.mmap))
