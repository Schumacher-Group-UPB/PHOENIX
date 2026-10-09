"""Read and write PHOENIX ``.phoenix`` project archives from Python.

The ``.phoenix`` container is a Zip archive with a fixed internal layout
(``manifest.json``, ``config.runstring``, optional ``state.json`` /
``provenance.json`` / GUI-only members, and the physical matrices under
``matrices/``). The matrix container is the run's ``--outputFileType``, recorded
in the manifest as ``matrix_format``: ``npy`` (NumPy v1.0), ``ash`` (the same
layout under PHOENIX's ``\\x93PHOENIX`` magic) or ``txt`` (the PHOENIX text form).
Older schema-1 files omit the field and are always ``npy``. This module mirrors
the C++ reader/writer in ``source/system/phoenix_project.cpp`` so Python and the
solver CLI can round-trip the same file.

Only standard-library plus numpy are required; the archive uses ``zipfile`` and
``.npy`` byte payloads (``.ash`` is re-tagged to ``.npy`` for numpy, ``.txt`` is
parsed directly).
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import zipfile
from datetime import datetime, timezone

import numpy as np
from numpy.lib import format as _npyfmt

__all__ = ["PhoenixProject", "load_phoenix", "hash_system"]

# Keep in sync with pyproject.toml [project].version.
_PHOENIX_VERSION = "0.6.0"
_SCHEMA_VERSION = 2
# The three save profiles. Public so the subprocess wrapper can reuse it.
PROFILES = ("config-only", "config+state", "full")
# Matrix container formats the solver writes. `.mat` is deliberately unsupported.
_MATRIX_FORMATS = ("npy", "ash", "txt")
_MATRIX_EXTS = (".npy", ".ash", ".txt")

_MANIFEST = "manifest.json"
_CONFIG = "config.runstring"
_STATE = "state.json"
_PROVENANCE = "provenance.json"
_TIMELINE = "timeline.json"
_LAYOUT = "layout.ini"
_PANELS = "panels.json"
_MATRICES_DIR = "matrices/"
_SNAPSHOTS_DIR = "snapshots/"
# The raw system-definition text is embedded in every profile.
_SYSTEM_DEF = "system.definition"


def _fnv1a64(text: str) -> int:
    """FNV-1a 64-bit over the UTF-8 bytes of ``text`` (matches dsl/hash.hpp)."""
    h = 14695981039346656037
    for c in text.encode("utf-8"):
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def hash_system(text: str) -> str:
    """FNV-1a hex digest of a system-definition text (C++ ``hashSystem``)."""
    return "%016x" % _fnv1a64(text)


# --- small helpers ----------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    """Best-effort short git HEAD for provenance, or ``"unknown"``."""
    try:
        d = os.path.abspath(os.path.dirname(__file__))
        while True:
            if os.path.isdir(os.path.join(d, ".git")):
                out = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=d, capture_output=True, text=True, timeout=5,
                )
                return out.stdout.strip() if out.returncode == 0 else "unknown"
            parent = os.path.dirname(d)
            if parent == d:
                return "unknown"
            d = parent
    except Exception:
        return "unknown"


def _read_npy(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    arr = np.load(io.BytesIO(zf.read(member)), allow_pickle=False)
    return np.ascontiguousarray(arr)


def _write_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    _npyfmt.write_array(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def _npy_to_ash(payload: bytes) -> bytes:
    """Re-tag a NumPy v1 payload as PHOENIX's `.ash` container (same layout)."""
    if payload[:6] != b"\x93NUMPY":
        raise ValueError("not a NumPy v1 payload")
    return b"\x93PHOENIX" + payload[6:]


def _ash_to_npy(payload: bytes) -> bytes:
    """Re-tag a PHOENIX `.ash` payload as a NumPy v1 payload so numpy can read it."""
    if payload[:8] != b"\x93PHOENIX":
        raise ValueError("not a PHOENIX .ash payload")
    return b"\x93NUMPY" + payload[8:]


def _parse_txt_matrix(text: str) -> np.ndarray:
    """Parse the solver's text form (`# SIZE <cols> <rows>` + real [+ imag] blocks)."""
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty text matrix")
    head = lines[0].split()
    if len(head) < 4 or head[0] != "#" or head[1] != "SIZE":
        vals = [float(x) for x in text.split()]
        if not vals:
            raise ValueError("text matrix has no values")
        return np.asarray(vals, dtype=np.float64).reshape(1, -1)
    cols, rows = int(head[2]), int(head[3])
    values: list[float] = []
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        values.extend(float(x) for x in line.split())
    n = cols * rows
    if len(values) < n:
        raise ValueError("text matrix is truncated")
    re = np.asarray(values[:n], dtype=np.float64).reshape(rows, cols)
    if len(values) >= 2 * n:
        im = np.asarray(values[n:2 * n], dtype=np.float64).reshape(rows, cols)
        return re + 1j * im
    return re


def _txt_bytes(arr: np.ndarray) -> bytes:
    """Serialise an array to the solver's text form."""
    arr = np.asarray(arr)
    rows, cols = arr.shape
    out = ["# SIZE %d %d :: PHOENIX_ MATRIX" % (cols, rows)]
    blocks = [arr.real, arr.imag] if np.iscomplexobj(arr) else [arr]
    for block in blocks:
        for r in range(rows):
            out.append(" ".join(repr(float(v)) for v in block[r]) + " ")
    return ("\n".join(out) + "\n").encode("ascii")


def _read_matrix(zf: zipfile.ZipFile, member: str, fmt: str) -> np.ndarray:
    """Read a matrix member in the project's container format."""
    payload = zf.read(member)
    if fmt == "ash":
        payload = _ash_to_npy(payload)
    if fmt == "txt":
        return np.ascontiguousarray(_parse_txt_matrix(payload.decode("ascii", "replace")))
    return np.ascontiguousarray(np.load(io.BytesIO(payload), allow_pickle=False))


def _write_matrix_bytes(arr: np.ndarray, fmt: str) -> bytes:
    """Serialise an array to the project's container format."""
    arr = np.ascontiguousarray(arr)
    if fmt == "txt":
        return _txt_bytes(arr)
    npy = _write_npy(arr)
    return _npy_to_ash(npy) if fmt == "ash" else npy


def _read_json_member(zf: zipfile.ZipFile, member: str):
    if member not in zf.namelist():
        return None
    return json.loads(zf.read(member).decode("utf-8"))


def _read_text_member(zf: zipfile.ZipFile, member: str):
    if member not in zf.namelist():
        return None
    return zf.read(member).decode("utf-8")


def _members_in_archive(zf: zipfile.ZipFile, prefix: str) -> list[str]:
    names = []
    for member in zf.namelist():
        if not member.startswith(prefix):
            continue
        for ext in _MATRIX_EXTS:
            if member.endswith(ext):
                names.append(member[len(prefix):-len(ext)])
                break
    return names


def _matrix_shape(matrices: dict) -> tuple[int, int]:
    """Best-guess (rows, cols) of the largest 2-D matrix, else ``(0, 0)``."""
    best = None
    for arr in matrices.values():
        if getattr(arr, "ndim", 0) < 2:
            continue
        count = arr.shape[-2] * arr.shape[-1]
        if best is None or count > best[0]:
            best = (count, arr.shape[-2], arr.shape[-1])
    return (best[1], best[2]) if best else (0, 0)


def _profile_members(profile: str) -> set[str]:
    """Top-level members a save profile is allowed to carry."""
    base = {"config", "provenance"}
    if profile == "config+state":
        base |= {"state", "matrices"}
    elif profile == "full":
        base |= {"state", "matrices", "timeline", "layout", "panels", "snapshots"}
    return base


def _build_provenance(version, git_commit, created, hostname, backend, device,
                      precision, N, L, iterator, rng_engine, rng_seed) -> dict:
    return {
        "phoenix_version": version,
        "git_commit": git_commit,
        "created": created,
        "hostname": hostname,
        "backend": backend,
        "device": device,
        "precision": precision,
        "grid": {"N": N, "L": L},
        "iterator": iterator or "",
        "rng": {"engine": rng_engine, "seed": rng_seed},
    }


def _write_snapshot(zf: zipfile.ZipFile, snap: dict, fmt: str = "npy") -> None:
    sid = snap.get("id", "")
    if not sid:
        raise ValueError("each snapshot needs an 'id'")
    params = snap.get("params")
    if params is None and snap.get("params_json"):
        params = json.loads(snap["params_json"])
    d = {
        "id": sid,
        "label": snap.get("label", ""),
        "time": snap.get("time", 0.0),
        "N_c": snap.get("N_c", 0),
        "N_r": snap.get("N_r", 0),
        "params": params or {},
        "envelopes": dict(snap.get("envelopes") or {}),
    }
    mats = snap.get("matrices") or {}
    d["matrices"] = list(mats.keys())
    ext = "." + fmt
    zf.writestr(_SNAPSHOTS_DIR + sid + ".json", json.dumps(d, indent=2))
    for name, arr in mats.items():
        zf.writestr(_SNAPSHOTS_DIR + sid + "_" + name + ext, _write_matrix_bytes(arr, fmt))


# --- PhoenixProject ---------------------------------------------------------

class PhoenixProject:
    """Read/write access to a PHOENIX ``.phoenix`` project archive.

    Reading (``PhoenixProject(path)``) validates the schema version at open and
    exposes the metadata as properties; matrices and snapshot arrays are loaded
    lazily and cached. Writing (``PhoenixProject.save(...)``) assembles the Zip
    layout for the requested ``profile`` from numpy arrays + plain dicts.
    """

    def __init__(self, path=None):
        self._path = None
        self._manifest = {}
        self._runstring = None
        self._state = None
        self._provenance = None
        self._layout_ini = None
        self._panels_json = None
        self._timeline_json = None
        self._system_definition = None
        self._matrix_format = "npy"
        self._snapshot_meta = []
        self._matrix_cache = {}
        self._snapshot_cache = {}
        if path is not None:
            self._open(path)

    # --- reading ------------------------------------------------------------

    def _open(self, path: str) -> None:
        path = os.path.abspath(path)
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if _MANIFEST not in names:
                raise ValueError(
                    f"'{path}' is not a .phoenix project (missing {_MANIFEST})")
            self._manifest = json.loads(zf.read(_MANIFEST).decode("utf-8"))
            if not isinstance(self._manifest, dict):
                raise ValueError("manifest.json is not a JSON object")
            self._validate_schema()
            # Schema-1 projects predate the field and are always `.npy`.
            self._matrix_format = self._manifest.get("matrix_format", "npy")
            self._runstring = _read_text_member(zf, _CONFIG) or ""
            self._state = _read_json_member(zf, _STATE)
            self._provenance = _read_json_member(zf, _PROVENANCE)
            self._layout_ini = _read_text_member(zf, _LAYOUT)
            self._panels_json = _read_text_member(zf, _PANELS)
            self._timeline_json = _read_text_member(zf, _TIMELINE)
            self._system_definition = _read_text_member(zf, _SYSTEM_DEF)
            self._snapshot_meta = self._load_snapshot_meta(zf)
        self._path = path

    def _validate_schema(self) -> None:
        version = self._manifest.get("schema_version", _SCHEMA_VERSION)
        if not isinstance(version, int) or version > _SCHEMA_VERSION:
            raise ValueError(
                f"project was written by a NEWER PHOENIX (manifest schema "
                f"{version} > supported {_SCHEMA_VERSION}); this pyphoenix "
                f"cannot read it gracefully.")

    def _load_snapshot_meta(self, zf: zipfile.ZipFile) -> list[dict]:
        members = self._manifest.get("members", {})
        ids = members.get("snapshots") or _members_in_archive(zf, _SNAPSHOTS_DIR)
        meta = []
        for sid in ids:
            member = _SNAPSHOTS_DIR + str(sid) + ".json"
            if member not in zf.namelist():
                continue
            d = json.loads(zf.read(member).decode("utf-8"))
            d.setdefault("id", sid)
            d.setdefault("matrices", {})
            meta.append(d)
        return meta

    def _matrix_names(self) -> list[str]:
        members = self._manifest.get("members", {})
        names = members.get("matrices")
        if names:
            return list(names)
        with zipfile.ZipFile(self._path) as zf:
            return _members_in_archive(zf, _MATRICES_DIR)

    def _ensure_matrix(self, name: str) -> np.ndarray:
        if name in self._matrix_cache:
            return self._matrix_cache[name]
        with zipfile.ZipFile(self._path) as zf:
            member = _MATRICES_DIR + name + "." + self._matrix_format
            if member not in zf.namelist():
                raise KeyError(f"matrix '{name}' not present in {self._path}")
            self._matrix_cache[name] = _read_matrix(zf, member, self._matrix_format)
        return self._matrix_cache[name]

    def _ensure_snapshot_matrix(self, sid, name: str) -> np.ndarray:
        key = (sid, name)
        if key in self._snapshot_cache:
            return self._snapshot_cache[key]
        with zipfile.ZipFile(self._path) as zf:
            member = _SNAPSHOTS_DIR + str(sid) + "_" + name + "." + self._matrix_format
            if member not in zf.namelist():
                raise KeyError(f"snapshot matrix '{sid}/{name}' not present")
            self._snapshot_cache[key] = _read_matrix(zf, member, self._matrix_format)
        return self._snapshot_cache[key]

    @property
    def manifest(self) -> dict:
        return dict(self._manifest)

    @property
    def runstring(self) -> str:
        return self._runstring or ""

    @property
    def schema_version(self) -> int:
        return self._manifest.get("schema_version", _SCHEMA_VERSION)

    @property
    def profile(self) -> str:
        return self._manifest.get("profile", "")

    @property
    def precision(self) -> str:
        return self._manifest.get("precision", "")

    @property
    def execution_mode(self) -> str:
        """Recorded execution strategy ("sequential" | "fused")."""
        return self._manifest.get("execution_mode", "sequential")

    @property
    def matrix_format(self) -> str:
        """Container the matrices/* members use ("npy"|"ash"|"txt")."""
        return self._matrix_format

    @property
    def grid(self) -> dict:
        return dict(self._manifest.get("grid", {}))

    @property
    def members(self) -> dict:
        return dict(self._manifest.get("members", {}))

    @property
    def path(self):
        return self._path

    def state(self):
        return dict(self._state) if self._state is not None else None

    def provenance(self):
        return dict(self._provenance) if self._provenance is not None else None

    @property
    def system_name(self) -> str:
        """The ``--system`` token the project was written with."""
        return self._manifest.get("system", {}).get("name", "")

    @property
    def system_hash(self) -> str:
        """FNV-1a hash of the embedded system-definition text."""
        return self._manifest.get("system", {}).get("hash", "")

    @property
    def system_definition(self):
        """The raw embedded system-file text, or ``None`` if absent."""
        return self._system_definition

    @staticmethod
    def hash_system(text: str) -> str:
        """Hash a system-definition text exactly as the C++ writer does."""
        return hash_system(text)

    def matrices(self, name: str = None):
        """Return ``{name: ndarray}``, or the single matrix ``name``.

        Arrays are returned C-contiguous with their stored dtype
        (``complex128``/``complex64`` for complex, ``float64``/``float32`` for
        real), shaped ``(N_r, N_c)`` to match the run grid.
        """
        if name is not None:
            return self._ensure_matrix(name)
        return {n: self._ensure_matrix(n) for n in self._matrix_names()}

    def snapshots(self) -> list[dict]:
        """Snapshot metadata + arrays (``matrices`` key is name -> ndarray)."""
        out = []
        for meta in self._snapshot_meta:
            d = dict(meta)
            d["matrices"] = {
                n: self._ensure_snapshot_matrix(meta.get("id"), n)
                for n in (meta.get("matrices") or [])
            }
            out.append(d)
        return out

    # --- writing ------------------------------------------------------------

    @classmethod
    def save(cls, path, *, runstring="", matrices=None, state=None,
             profile="config+state", version=None, git_commit=None,
             hostname=None, backend=None, device=None, precision=None, grid=None,
             iterator=None, execution_mode=None, rng=None, provenance_json=None,
             timeline_json=None, layout_ini=None, panels_json=None, snapshots=None,
             system_name=None, system_definition=None, system_hash=None,
             matrix_format="npy"):
        """Assemble and write a ``.phoenix`` project archive.

        ``matrices`` is ``{name: ndarray}``; ``state`` is a dict with any of
        ``t``/``dt``/``iteration``/``rng``; ``grid`` is a dict with ``N`` (width,
        height), ``L``, ``subgrids``, ``boundary``. Metadata not supplied is
        synthesised (module version, git HEAD, hostname, timestamp) so
        ``provenance.json`` always carries a run identity.
        """
        if profile not in PROFILES:
            raise ValueError(f"unknown profile '{profile}' (expected {PROFILES})")
        if matrix_format not in _MATRIX_FORMATS:
            raise ValueError(f"unknown matrix_format '{matrix_format}' (expected {_MATRIX_FORMATS})")
        members_allowed = _profile_members(profile)
        matrices = matrices or {}
        snapshots = list(snapshots or [])
        grid = grid or {}

        created = _now_iso()
        version = version or _PHOENIX_VERSION
        git_commit = git_commit or _git_commit()
        hostname = hostname or socket.gethostname() or ""
        backend = backend or ""
        device = device or ""
        precision = precision or ""

        # The embedded system definition (every profile). The
        # hash is derived when only the raw text is supplied.
        system_name = system_name or ""
        system_definition = system_definition or ""
        system_hash = system_hash or (hash_system(system_definition) if system_definition else "")
        has_system_definition = bool(system_definition)

        rng = rng or {}
        rng_engine = rng.get("engine", "")
        rng_seed = rng.get("seed", 0)
        rng_step = rng.get("step", 0)
        if state is not None:
            state_rng = state.get("rng", {})
            rng_engine = state_rng.get("engine", rng_engine)
            rng_seed = state_rng.get("seed", rng_seed)
            rng_step = state_rng.get("step", rng_step)

        N = grid.get("N")
        if N is None and matrices:
            rows, cols = _matrix_shape(matrices)
            N = [cols, rows]
        N = N or []
        L = grid.get("L", [])
        subgrids = grid.get("subgrids", [])
        boundary = grid.get("boundary", [])

        write_matrices = "matrices" in members_allowed
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "phoenix_version": version,
            "git_commit": git_commit,
            "profile": profile,
            "created": created,
            "hostname": hostname,
            "backend": backend,
            "device": device,
            "precision": precision,
            "matrix_format": matrix_format,
            "grid": {"N": N, "L": L, "subgrids": subgrids, "boundary": boundary},
            "iterator": iterator or "",
            "execution_mode": execution_mode or "sequential",
            "rng": {"engine": rng_engine, "seed": rng_seed, "step": rng_step},
            "members": {
                "config_runstring": "present",
                "state": "present" if (state is not None and "state" in members_allowed) else "absent",
                "matrices": list(matrices.keys()) if write_matrices else [],
                "provenance": "present",
                "timeline": "present" if timeline_json else "absent",
                "layout": "present" if layout_ini else "absent",
                "panels": "present" if (panels_json and "panels" in members_allowed) else "absent",
                "snapshots": [s.get("id", "") for s in snapshots] if "snapshots" in members_allowed else [],
                "system_definition": "present" if has_system_definition else "absent",
            },
            "system": {
                "name": system_name,
                "hash": system_hash,
                "definition": "present" if has_system_definition else "absent",
            },
        }

        provenance = provenance_json if provenance_json is not None else json.dumps(
            _build_provenance(version, git_commit, created, hostname, backend,
                              device, precision, N, L, iterator, rng_engine,
                              rng_seed), indent=2)

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(_MANIFEST, json.dumps(manifest, indent=2))
            zf.writestr(_CONFIG, runstring or "")
            zf.writestr(_PROVENANCE, provenance)

            # The raw system text is embedded for exact
            # provenance/reproduction, in every profile.
            if has_system_definition:
                zf.writestr(_SYSTEM_DEF, system_definition)

            if "state" in members_allowed and state is not None:
                zf.writestr(_STATE, json.dumps({
                    "t": state.get("t", 0.0),
                    "dt": state.get("dt", 0.0),
                    "iteration": state.get("iteration", 0),
                    "rng": {"engine": rng_engine, "seed": rng_seed, "step": rng_step},
                    "resume_ready": True,
                }, indent=2))

            if write_matrices:
                for name, arr in matrices.items():
                    zf.writestr(_MATRICES_DIR + name + "." + matrix_format,
                                _write_matrix_bytes(arr, matrix_format))

            if "layout" in members_allowed and layout_ini:
                zf.writestr(_LAYOUT, layout_ini)
            if "panels" in members_allowed and panels_json:
                zf.writestr(_PANELS, panels_json)
            if "timeline" in members_allowed and timeline_json:
                zf.writestr(_TIMELINE, timeline_json)
            if "snapshots" in members_allowed:
                for snap in snapshots:
                    _write_snapshot(zf, snap, matrix_format)

        return True


def load_phoenix(path: str) -> PhoenixProject:
    """Open a ``.phoenix`` project for analysis (see :class:`PhoenixProject`)."""
    return PhoenixProject(path)
