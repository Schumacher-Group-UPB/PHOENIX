"""Shared plumbing for the unit examples.

There is no physics in this file.  It only does the boring parts every unit
notebook needs - find the repository and the solver binary, launch a run once
and reuse it afterwards, and draw the matrices / tables / CSVs that PHOENIX
wrote - so each notebook can stay a page of physics with plots.

Conventions used by every notebook in ``examples/unit/``:

* runs live in ``examples/unit/runs/<notebook>/`` (git-ignored),
* a run is identified by its output directory name and is *reused* when its
  manifest says it completed, so re-executing a notebook never re-simulates,
* everything plotted comes from a file PHOENIX wrote - nothing is recomputed
  here except an explicitly labelled comparison transform.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

#: ``examples/unit``
UNIT = os.path.dirname(os.path.abspath(__file__))
#: the repository root
ROOT = os.path.abspath(os.path.join(UNIT, "..", ".."))
#: every unit run lands below here (git-ignored)
RUNS = os.path.join(UNIT, "runs")

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pyphoenix as px  # noqa: E402  (needs the sys.path line above)

#: the solver under test
BINARY = px.find_binary(directory=os.path.join(ROOT, "bin"))

import matplotlib  # noqa: E402

matplotlib.rcParams.update(
    {
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.alpha": 0.25,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "image.cmap": "turbo",
        "image.origin": "lower",
    }
)


# ---------------------------------------------------------------------------
# launching (once) and finding the result again
# ---------------------------------------------------------------------------


def out(name: str) -> str:
    """Output directory ``examples/unit/runs/<name>`` (created on demand)."""
    path = os.path.join(RUNS, name)
    os.makedirs(path, exist_ok=True)
    return path


def command(args) -> str:
    """The runstring as a copy-pasteable shell command."""
    return "PHOENIX " + " ".join(str(a) for a in args)


def _finished(path: str):
    """The completed Result in *path*, or ``None``."""
    try:
        result = px.results(path).latest()
    except Exception:
        return None
    return result if result.complete else None


def run(name: str, args, *, reuse: bool = True, clean: bool = False, quiet: bool = True):
    """Launch one run into ``runs/<name>`` and return its :class:`Result`.

    With ``reuse`` (the default) a run whose manifest says ``complete`` is not
    launched again - that is what makes the analysis cells restartable.  Pass
    ``clean=True`` when the runstring changed, because PHOENIX overwrites its
    own files but never deletes stale history frames.
    """
    path = out(name)
    if reuse and not clean:
        result = _finished(path)
        if result is not None:
            print("reusing finished run:", result.path)
            return result

    launch = px.run(args, binary=BINARY, path=path, quiet=quiet, clean=clean)
    launch.check()
    result = px.results(path).latest()
    print("ran:", result.name, "->", result.path)
    return result


def batch(name: str, arg_lists, *, reuse: bool = True, clean: bool = False, quiet: bool = True):
    """Launch several runstrings through ``--runs`` (one process, shared JIT cache).

    Returns the :class:`pyphoenix.Results` view of ``runs/<name>/``.
    """
    root = out(name)
    if reuse and not clean:
        done = px.results(root) if os.path.isdir(root) else None
        if done and len(done) == len(arg_lists) and all(r.complete for r in done):
            print("reusing finished batch:", root)
            return done

    px.run_batch(
        arg_lists,
        binary=BINARY,
        root=root,
        name="run",
        skip_existing=reuse,
        clean=clean,
        quiet=quiet,
        progress=False,
    )
    return px.results(root)


# ---------------------------------------------------------------------------
# axes and matrices
# ---------------------------------------------------------------------------


def extent(length) -> tuple:
    """``imshow`` extent for one or two lengths (``--L``)."""
    if np.isscalar(length):
        lx = ly = float(length)
    else:
        lx, ly = (float(v) for v in length)
    return (-lx / 2, lx / 2, -ly / 2, ly / 2)


def axis(length, count: int) -> np.ndarray:
    """1-D coordinate axis for ``--L length`` on ``count`` points.

    PHOENIX places its points *inclusively* from ``-L/2`` to ``+L/2``, so the
    spacing is ``dx = L/(N-1)`` (not ``L/N``).
    """
    return np.linspace(-length / 2, length / 2, count)


def k_axis(length, count: int) -> np.ndarray:
    """1-D FFT-shifted wave-vector axis matching a PHOENIX ``*_fft`` matrix.

    The FFT treats the sampled axis as periodic with length ``N * dx`` and
    ``dx = L/(N-1)``, so the bin spacing is ``length/(count-1)`` - not
    ``length/count``.
    """
    return 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(count, d=length / (count - 1)))


def k_extent(length, count: int) -> tuple:
    k = k_axis(length, count)
    return (k[0], k[-1], k[0], k[-1])


def get(result, name: str):
    """``result.load(name)`` or ``None`` when the matrix was not written."""
    try:
        return result.load(name)
    except (FileNotFoundError, ValueError, KeyError):
        return None


def scalar(result) -> dict:
    """``scalar.txt`` as ``{column: ndarray}`` (empty when absent)."""
    try:
        return result.load_table("scalar.txt")
    except (FileNotFoundError, ValueError):
        return {}


def times(result) -> dict:
    """``times.txt`` as ``{column: ndarray}`` (empty when absent)."""
    try:
        return result.load_table("times.txt")
    except (FileNotFoundError, ValueError):
        return {}


def analysis(result) -> dict:
    """Every CSV in ``analysis/`` as ``{stem: {column: ndarray}}``."""
    try:
        return result.load_analysis()
    except (FileNotFoundError, ValueError):
        return {}


def interval_times(result) -> tuple:
    """``(sample_index, microseconds)`` per output sample from ``times.txt``.

    ``times.txt`` has one row per **output sample**, not per solver iteration:
    ``Main-Loop`` is the wall time of that sample's interval.  With
    ``--output <WHAT> every <n> it`` each row is exactly ``n`` steps, so
    ``microseconds / n`` is the time per step and ``sample_index * n`` is the
    step number.
    """
    table = times(result)
    if not table:
        return np.empty(0), np.empty(0)
    key = "Main-Loop" if "Main-Loop" in table else list(table)[-1]
    index = table.get("iteration", np.arange(len(table[key])))
    return index, table[key] * 1e6


#: Historical name for :func:`interval_times` (it never was per iteration).
iterations_per_us = interval_times


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def density(ax, psi, length, title="|psi|^2", **kwargs):
    """``|psi|^2`` in physical coordinates."""
    data = np.abs(psi) ** 2
    image = ax.imshow(data, extent=extent(length), **kwargs)
    ax.set(xlabel="x [mum]", ylabel="y [mum]", title=title)
    return image


def phase(ax, psi, length, title="arg psi", floor: float = 1e-3, **kwargs):
    """Phase in ``(-pi, pi]``, masked where the amplitude is negligible."""
    data = np.angle(psi)
    peak = float(np.abs(psi).max()) or 1.0
    data = np.ma.masked_where(np.abs(psi) < floor * peak, data)
    kwargs.setdefault("cmap", "twilight")
    image = ax.imshow(data, extent=extent(length), vmin=-np.pi, vmax=np.pi, **kwargs)
    ax.set(xlabel="x [mum]", ylabel="y [mum]", title=title)
    return image


def kspace(ax, field, length, title="|FFT|^2", native: bool = True, shift: bool = False, **kwargs):
    """k-space of a native ``*_fft`` matrix (``native=True``) or of a real-space field.

    PHOENIX stores ``*_fft`` (and ``fft_mask``) **shifted**: the DC bin sits at
    ``[N//2, N//2]``, already in the order :func:`k_extent` expects.  So for a
    new file leave ``shift=False`` (the default, meaning "already shifted").
    Only a file written by an old, unshifted PHOENIX needs ``shift=True``, which
    applies ``np.fft.fftshift`` before the magnitude is formed.
    """
    if native:
        data = np.abs(np.fft.fftshift(field) if shift else field) ** 2
    else:
        data = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
        title = title + " (numpy FFT)"
    image = ax.imshow(data, extent=k_extent(length, field.shape[0]), **kwargs)
    ax.set(xlabel="kx [1/mum]", ylabel="ky [1/mum]", title=title)
    return image


def waterfall(ax, result, name: str, axis: str = "x", reduce: str = "mean", title=None):
    """Space-time image of ``--historyMatrix`` frames: one spatial axis vs time."""
    frames = result.history(name)
    stamps = result.history_times(name)
    if not frames:
        ax.text(0.5, 0.5, "no history frames", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return None
    stack = [np.abs(frame) ** 2 for frame in frames]
    reducer = np.mean if reduce == "mean" else np.max
    image = reducer(np.stack(stack), axis=2 if axis == "x" else 1)
    image = np.asarray(image)
    if image.ndim == 2 and image.shape[0] == len(stack):
        image = image.T
    times = [float(t or 0.0) for t in stamps]
    ax.imshow(
        image,
        aspect="auto",
        extent=(times[0], times[-1], 0, image.shape[0]),
    )
    ax.set(xlabel="t [ps]", ylabel="cell", title=title or f"{name}: history ({reduce} over {'y' if axis == 'x' else 'x'})")
    return image


def metadata(result, ax=None):
    """Print the run identity, and draw it as a text card when *ax* is given."""
    manifest = getattr(result, "manifest", {}) or {}
    keys = [
        ("run", result.name),
        ("system", result.system),
        ("iterator", manifest.get("iterator")),
        ("precision", result.precision),
        ("backend", result.backend),
        ("grid", str(manifest.get("grid", {}).get("N"))),
        ("subgrids", str(manifest.get("grid", {}).get("subgrids"))),
        ("boundary", str(manifest.get("grid", {}).get("boundary"))),
        ("seed", result.seed),
        ("device", (manifest.get("device") or {}).get("name")),
        ("version", manifest.get("phoenix_version")),
    ]
    lines = [f"{key:10s} {value}" for key, value in keys if value not in (None, "None", "")]
    text = "\n".join(lines)
    print(text)
    if ax is not None:
        ax.set_axis_off()
        ax.text(0.0, 1.0, text, va="top", ha="left", family="monospace", fontsize=8,
                transform=ax.transAxes)
    return text


def files(result) -> list:
    """Every file the run wrote, relative to the run directory (sorted)."""
    root = str(result.path)
    found = []
    for base, _dirs, names in os.walk(root):
        for name in names:
            found.append(os.path.relpath(os.path.join(base, name), root).replace("\\", "/"))
    return sorted(found)


def table(rows, header):
    """Print a small fixed-width table (used by the notebooks for summaries)."""
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(header))
    print(line)
    print("-" * len(line))
    for row in rows:
        print("  ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)))


def manifest(result) -> dict:
    """The raw ``manifest.json`` of a run."""
    with open(os.path.join(result.path, "manifest.json"), encoding="utf-8") as handle:
        return json.load(handle)
