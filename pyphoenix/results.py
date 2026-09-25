"""Locate and load PHOENIX run outputs.

PHOENIX writes its matrices and time series into the run's ``--path``. A GUI run
(``pyphoenix(headless=False)``) nests every launch in a ``<--path>/run_NNN/``
folder, while a headless run writes straight into ``--path``. The helpers here
paper over that difference: :func:`latest_dir` returns the newest ``run_NNN``
when one exists, and :func:`load` performs a best-effort lookup of a requested
result (``"wavefunction"`` -> ``wavefunction`` -> ``wavefunction_*`` ->
``*wavefunction*``), raising a helpful error when nothing matches.

Matrix ``.txt`` files carry a ``# SIZE <cols> <rows> ... :: PHOENIX_ MATRIX``
header followed by a real block and (for complex matrices) an imaginary block;
those are returned as a reconstructed ``(rows, cols)`` array. Headerless-``#``
``.txt`` files (e.g. ``scalar.txt``, ``times.txt``) are returned as a dict of
columns keyed by the header names.
"""

from __future__ import annotations

import io
import os
import re
import time
from fnmatch import fnmatch

import numpy as np

from pyphoenix.project import _ash_to_npy, _parse_txt_matrix, load_phoenix

_MATRIX_EXTS = (".txt", ".npy", ".ash")
_METADATA_EXTS = (".phoenix",)
_RUN_RE = re.compile(r"^run_(\d+)$")
_GLOB_CHARS = "*?["


# --- path / listing helpers -------------------------------------------------

def latest_dir(path):
    """Return the newest ``run_NNN/`` directory under *path*, else *path*.

    Every GUI launch gets its own ``run_NNN/`` output folder; headless launches
    write directly into ``--path``. This resolves both to "where the latest
    results are".
    """
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return path
    try:
        entries = os.listdir(path)
    except OSError:
        return path
    best, best_n = None, -1
    for name in entries:
        m = _RUN_RE.match(name)
        if not m:
            continue
        full = os.path.join(path, name)
        if not os.path.isdir(full):
            continue
        n = int(m.group(1))
        if n > best_n:
            best_n, best = n, full
    return best if best is not None else path


def _iter_files(root, recursive=False):
    if os.path.isfile(root):
        yield root
        return
    if not os.path.isdir(root):
        return
    if recursive:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                yield os.path.join(dirpath, name)
    else:
        for name in sorted(os.listdir(root)):
            full = os.path.join(root, name)
            if os.path.isfile(full):
                yield full


def list_results(path, recursive=False):
    """Return ``[(rel_path, size_bytes, mtime)]`` for the latest result dir.

    Subdirectories are listed too (with a trailing separator and size ``0``)
    when ``recursive`` is false, so a GUI run's folder layout is visible.
    """
    root = latest_dir(path)
    out = []
    if os.path.isfile(root):
        st = os.stat(root)
        return [(os.path.basename(root), st.st_size, st.st_mtime)]
    if not os.path.isdir(root):
        return out
    if not recursive:
        for name in sorted(os.listdir(root)):
            full = os.path.join(root, name)
            if os.path.isdir(full):
                out.append((name + os.sep, 0, os.stat(full).st_mtime))
    for full in sorted(_iter_files(root, recursive=recursive)):
        st = os.stat(full)
        out.append((os.path.relpath(full, root), st.st_size, st.st_mtime))
    return out


def print_results(path, recursive=False):
    """Pretty-print :func:`list_results` and return the same list."""
    root = latest_dir(path)
    entries = list_results(path, recursive=recursive)
    print("PHOENIX results in", root)
    if not entries:
        print("  (no files)")
        return entries
    width = max(len(rel) for rel, _s, _m in entries)
    for rel, size, mtime in entries:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))
        amount = "<dir>" if rel.endswith(os.sep) else _human(size)
        print("  {:<{w}}  {:>10}  {}".format(rel, amount, when, w=width))
    return entries


def _human(n):
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return "%.1f%s" % (value, unit) if unit != "B" else "%dB" % int(value)
        value /= 1024.0


# --- name resolution --------------------------------------------------------

def _strip_ext(name):
    stem, ext = os.path.splitext(name)
    return stem if ext.lower() in _MATRIX_EXTS + _METADATA_EXTS else name


def _file_stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _no_match_msg(root, query, files):
    available = ", ".join(sorted({_file_stem(f) for f in files})) or "(none)"
    return ("no PHOENIX result matching '%s' in %s; tried exact, prefix '<name>_*' "
            "and substring '*<name>*'. Available: %s" % (query, root, available))


def find(path, query, exact=False):
    """Best-effort resolution of *query* to one file under *path*.

    Priority (unless ``exact``): exact stem, then ``<query>_*`` (prefix), then
    ``*<query>*`` (substring). A full/relative path that exists wins outright.
    Raises ``FileNotFoundError`` listing the candidates when nothing matches.
    """
    root = latest_dir(path)
    files = list(_iter_files(root, recursive=True))

    for candidate in (str(query), os.path.join(root, str(query))):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)

    q = str(query)
    has_glob = any(ch in q for ch in _GLOB_CHARS)
    q_key = (q if has_glob else _strip_ext(os.path.basename(q))).lower()

    scored = []
    for full in files:
        name = os.path.basename(full).lower()
        stem = _file_stem(full).lower()
        if has_glob:
            if fnmatch(name, q.lower()) or fnmatch(stem, q.lower()):
                rank = 0
            else:
                continue
        else:
            if exact:
                if stem != q_key and name != q_key:
                    continue
                rank = 0
            elif stem == q_key:
                rank = 0
            elif stem.startswith(q_key):
                rank = 1
            elif q_key in stem or q_key in name:
                rank = 2
            else:
                continue
        # Prefer the `_plus` component on ties (the primary branch), then newest.
        plus_pref = 0 if stem.endswith("_plus") else 1
        scored.append((rank, plus_pref, -os.path.getmtime(full), full))

    if not scored:
        raise FileNotFoundError(_no_match_msg(root, query, files))
    scored.sort()
    return scored[0][-1]


def latest_file(path, pattern=None):
    """Newest file under *path* (optionally matching *pattern* as glob/substring)."""
    root = latest_dir(path)
    files = list(_iter_files(root, recursive=True))
    if pattern:
        p = str(pattern).lower()
        files = [f for f in files
                 if fnmatch(os.path.basename(f).lower(), p)
                 or p in os.path.basename(f).lower()
                 or p in _file_stem(f).lower()]
    if not files:
        raise FileNotFoundError(_no_match_msg(root, pattern or "*",
                                              list(_iter_files(root, recursive=True))))
    return max(files, key=os.path.getmtime)


# --- parsers ----------------------------------------------------------------

def read_matrix(file):
    """Read a PHOENIX matrix file (``.txt`` / ``.npy`` / ``.ash``)."""
    ext = os.path.splitext(file)[1].lower()
    if ext == ".npy":
        return np.ascontiguousarray(np.load(file, allow_pickle=False))
    if ext == ".ash":
        with open(file, "rb") as handle:
            payload = _ash_to_npy(handle.read())
        return np.ascontiguousarray(np.load(io.BytesIO(payload), allow_pickle=False))
    if ext == ".txt":
        with open(file, "r", errors="replace") as handle:
            return np.ascontiguousarray(_parse_txt_matrix(handle.read()))
    raise ValueError("unsupported matrix file '%s'" % file)


def read_table(file):
    """Read a headerful whitespace table into ``{column_name: ndarray}``."""
    with open(file, "r", errors="replace") as handle:
        lines = handle.read().splitlines()
    header, header_at = None, 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        header, header_at = stripped.lstrip("#").split(), i
        break
    if header is None:
        raise ValueError("empty table file '%s'" % file)
    values = np.loadtxt(lines[header_at + 1:], ndmin=2)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    columns = {}
    for i, name in enumerate(header):
        if i < values.shape[1]:
            columns[name] = values[:, i]
    return columns


def _parse(file):
    ext = os.path.splitext(file)[1].lower()
    if ext in _METADATA_EXTS:
        return load_phoenix(file)
    if ext in (".npy", ".ash"):
        return read_matrix(file)
    if ext == ".txt":
        with open(file, "r", errors="replace") as handle:
            first = handle.readline()
        return read_matrix(file) if "SIZE" in first else read_table(file)
    try:
        return read_matrix(file)
    except Exception:
        return read_table(file)


# --- public loading API -----------------------------------------------------

def load(path, query=None, exact=False):
    """Load a result from *path*.

    ``query`` may be a bare stem (``"wavefunction"`` -> best-effort match), a
    filename/glob, or a path to a file. With ``query=None`` the newest file is
    loaded. Returns an ndarray for matrices, a ``{column: ndarray}`` dict for
    tables, or a :class:`~pyphoenix.project.PhoenixProject` for ``.phoenix``.
    """
    root = latest_dir(path)
    if query is None:
        file = latest_file(root)
    else:
        file = find(root, query, exact=exact)
    return _parse(file)


def load_all(path, query, exact=False):
    """Load every result matching *query* as ``{file_stem: parsed}``.

    Use this for systems with more than one component per name, e.g. gptetm's
    ``wavefunction_plus`` / ``wavefunction_minus``.
    """
    root = latest_dir(path)
    files = list(_iter_files(root, recursive=True))
    q = str(query).lower()
    matches = []
    for full in files:
        stem = _file_stem(full).lower()
        name = os.path.basename(full).lower()
        if exact:
            if stem != q and name != q:
                continue
        elif not (stem == q or stem.startswith(q) or q in stem or q in name):
            continue
        matches.append(full)
    if not matches:
        raise FileNotFoundError(_no_match_msg(root, query, files))
    return {_file_stem(full): _parse(full) for full in sorted(matches)}
