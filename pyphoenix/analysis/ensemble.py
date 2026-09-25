"""Ensemble aggregation across many runs (Monte-Carlo / parameter samples).

An :class:`Ensemble` is a tagged collection of :class:`~pyphoenix.analysis.Field`
samples. It is built from a list of :class:`~pyphoenix.runner.RunResult`s or
from fields directly, and offers the mean/variance/``g2``/TWA statistics the
example notebooks computed by hand.
"""

from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from pyphoenix.analysis.correlations import (
    g2_zero,
    quantum_coherence_zeta,
    twa_moments,
)
from pyphoenix.analysis.field import Field

__all__ = ["Ensemble"]


def _as_field(obj, name: str = "psi") -> Field:
    if isinstance(obj, Field):
        return obj
    return Field.from_matrix(name, np.asarray(obj))


class Ensemble:
    """A tagged set of :class:`Field` samples."""

    def __init__(self, runs_or_results=None, names: Optional[Sequence[str]] = None,
                 grid=None, tags=None, fields=None):
        self.samples: List[Dict[str, Field]] = []
        self.tags: List[dict] = []
        self.grid = grid
        if fields is not None:
            self._init_from_fields(fields, tags)
        elif runs_or_results is not None:
            self._init_from_runs(runs_or_results, names, tags)

    # --- construction ---------------------------------------------------

    def _init_from_fields(self, fields, tags) -> None:
        if isinstance(fields, dict):
            keys = list(fields)
            lengths = {len(v) for v in fields.values()}
            if len(lengths) != 1:
                raise ValueError("all field lists must share one length")
            n = lengths.pop()
            for i in range(n):
                self.samples.append({k: _as_field(fields[k][i], k) for k in keys})
        else:
            items = list(fields)
            for item in items:
                if isinstance(item, dict):
                    self.samples.append({k: _as_field(v, k) for k, v in item.items()})
                else:
                    f = _as_field(item)
                    self.samples.append({f.name or "psi": f})
        self._init_tags(tags, len(self.samples))

    def _init_from_runs(self, runs_or_results, names, tags) -> None:
        items = list(runs_or_results) if isinstance(runs_or_results, (list, tuple)) \
            else [runs_or_results]
        auto_tags = []
        for item in items:
            if hasattr(item, "path") and hasattr(item, "load"):
                wanted = list(names) if names else ["psi"]
                self.samples.append({name: Field.from_run(item, name) for name in wanted})
            elif isinstance(item, dict):
                self.samples.append({k: _as_field(v, k) for k, v in item.items()})
            else:
                f = _as_field(item)
                self.samples.append({f.name or "psi": f})
            auto_tags.append(dict(getattr(item, "tags", {}) or {}))
        self._init_tags(tags if tags is not None else auto_tags, len(self.samples))

    def _init_tags(self, tags, n: int) -> None:
        if tags is None:
            self.tags = [{} for _ in range(n)]
        elif isinstance(tags, dict):
            self.tags = [{k: tags[k][i] for k in tags} for i in range(n)]
        else:
            self.tags = [dict(t) for t in tags]
        if len(self.tags) != n:
            raise ValueError("tags length %d != sample count %d" % (len(self.tags), n))

    # --- introspection --------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]

    @property
    def names(self) -> List[str]:
        seen: List[str] = []
        for sample in self.samples:
            for name in sample:
                if name not in seen:
                    seen.append(name)
        return seen

    def _name(self, name: Optional[str]) -> str:
        if name is not None:
            return name
        all_names = self.names
        if not all_names:
            raise ValueError("empty ensemble")
        return all_names[0]

    def fields(self, name: Optional[str] = None) -> List[Field]:
        """The list of samples for *name* (defaults to the first name)."""
        key = self._name(name)
        return [sample[key] for sample in self.samples if key in sample]

    # --- aggregation ----------------------------------------------------

    def stack(self, name: Optional[str] = None) -> np.ndarray:
        return np.stack([f.data for f in self.fields(name)], axis=0)

    def mean(self, name: Optional[str] = None) -> Field:
        fields = self.fields(name)
        template = fields[0]
        data = np.mean(np.stack([f.data for f in fields], axis=0), axis=0)
        return Field(data=data, name=template.name, x=template.x, y=template.y)

    def variance(self, name: Optional[str] = None) -> Field:
        fields = self.fields(name)
        template = fields[0]
        stack = np.stack([f.data for f in fields], axis=0)
        mean = stack.mean(axis=0)
        data = np.mean(np.abs(stack - mean) ** 2, axis=0)
        return Field(data=data, name=template.name, x=template.x, y=template.y)

    def moments(self, name: Optional[str] = None) -> Dict[str, Field]:
        fields = self.fields(name)
        template = fields[0]
        stack = np.stack([f.data for f in fields], axis=0)
        mean = stack.mean(axis=0)
        var = np.mean(np.abs(stack - mean) ** 2, axis=0)
        out = {
            "mean": Field(data=mean, name=template.name, x=template.x, y=template.y),
            "variance": Field(data=var, name=template.name, x=template.x, y=template.y),
            "std": Field(data=np.sqrt(var), name=template.name, x=template.x, y=template.y),
        }
        return out

    # --- statistics -----------------------------------------------------

    def g2(self, name: Optional[str] = None) -> float:
        return g2_zero(self.fields(name))

    def zeta(self, name: Optional[str] = None, region=None) -> Dict[str, float]:
        n_c, delta_nc = twa_moments(self.fields(name), region=region)
        return {"n_c": n_c, "delta_nc": delta_nc,
                "zeta": quantum_coherence_zeta(n_c, delta_nc)}

    # --- selection / persistence ---------------------------------------

    def filter(self, predicate: Callable[[dict], bool]) -> "Ensemble":
        """Return the samples whose tag dict satisfies *predicate*."""
        keep = [i for i, tag in enumerate(self.tags) if predicate(tag)]
        out = Ensemble()
        out.samples = [self.samples[i] for i in keep]
        out.tags = [self.tags[i] for i in keep]
        out.grid = self.grid
        return out

    def save(self, path: str) -> str:
        if not str(path).endswith(".npz"):
            path = str(path) + ".npz"
        payload = {
            "__names__": np.array(self.names, dtype=object),
            "__tags__": np.array(json.dumps(self.tags)),
        }
        for name in self.names:
            payload[name] = self.stack(name)
        np.savez(path, **payload)
        return path

    @classmethod
    def load(cls, path: str) -> "Ensemble":
        payload = np.load(path, allow_pickle=True)
        names = [str(n) for n in payload["__names__"]]
        tags = json.loads(str(payload["__tags__"]))
        n = len(tags)
        fields = {name: [Field.from_matrix(name, payload[name][i]) for i in range(n)]
                  for name in names}
        return cls(fields=fields, tags=tags)

    def to_xarray(self):
        """An :class:`xarray.Dataset` with dims ``sample × y × x``."""
        import xarray as xr
        first = self.fields()[0]
        data_vars = {name: (("sample", "y", "x"), self.stack(name))
                     for name in self.names}
        coords = {"sample": np.arange(len(self)), "x": first.x, "y": first.y}
        return xr.Dataset(data_vars, coords=coords)

    def __repr__(self) -> str:
        return "Ensemble(%d samples, names=%s)" % (len(self), self.names)
