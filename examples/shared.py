"""Shared plumbing for the example notebooks.

There is no physics in this file.  It only does the boring parts every notebook
needs - find the repository and the solver binaries, launch runs headlessly or
in the GUI, remember what was launched, and draw the matrices / tables / CSVs
that PHOENIX wrote - so each notebook can stay a page of physics with plots.

The same module also provides :class:`Settings`, the global settings cell used
by ``examples/reproductions/``: ipywidgets checkboxes for quick/full mode,
GUI visualization, runstring printing/export and reuse, plus a printed
summary.  Notebooks keep their physics constants and call :meth:`Settings.run`
/ :meth:`Settings.batch` instead of :func:`pyphoenix.run` directly.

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
import re
import sys

import numpy as np

#: ``examples/``
EXAMPLES = os.path.dirname(os.path.abspath(__file__))
#: the repository root
ROOT = os.path.abspath(os.path.join(EXAMPLES, ".."))
#: default run root; the unit notebooks point this at ``examples/unit/runs``
RUNS = None

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pyphoenix as px  # noqa: E402  (needs the sys.path line above)

#: the SFML/GUI build, for ``visualize=True``
try:
    BINARY_GUI = px.find_binary(directory=os.path.join(ROOT, "bin"), prefer="gui")
except px.BinaryNotFoundError:  # pragma: no cover - empty checkout
    BINARY_GUI = px.find_binary(directory=os.path.join(ROOT, "bin"))
#: the notebook solver; the GUI build also runs ``-headless``, so preferring it
#: keeps headless and visualized launches on the same binary/version
BINARY = BINARY_GUI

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


def out(name: str, root: str | None = None) -> str:
    """Output directory ``<root>/<name>`` (created on demand).

    ``root`` defaults to the module-level :data:`RUNS` (set by the unit
    notebooks to ``examples/unit/runs``) and then to the current directory.
    """
    base = root if root is not None else (RUNS if RUNS is not None else os.getcwd())
    path = os.path.join(base, name)
    os.makedirs(path, exist_ok=True)
    return path


def command(args) -> str:
    """The runstring as a copy-pasteable shell command (unit notebooks)."""
    return "PHOENIX " + " ".join(str(a) for a in args)


def runstring(args, *, path: str | None = None, gui: bool = False,
              binary: str | None = None) -> str:
    """The exact shell command :func:`run` would launch, including ``-headless``."""
    return px.runstring(args, binary=binary or (BINARY_GUI if gui else BINARY),
                        path=path, gui=gui)


#: Bare switches that only say how to run, not what the run computes.
_MODE_FLAGS = {"-headless", "-start", "-norender", "-nosfml"}
_MODE_PAIRS = {"--path", "--workspace", "--outputPath"}


def identity_args(args) -> list[str]:
    """Strip execution-mode flags so a run can be matched across GUI/headless.

    A cached run is reused when the physics part of its argv is unchanged.
    Switching ``visualize`` on therefore does not invalidate every result, and
    a relative ``--path`` compares equal to its recorded absolute spelling.
    """
    out: list[str] = []
    index = 0
    tokens = [str(token) for token in args]
    while index < len(tokens):
        token = tokens[index]
        if token in _MODE_FLAGS:
            index += 1
            continue
        if token in _MODE_PAIRS:
            index += 2
            continue
        if any(token.startswith(flag + "=") for flag in _MODE_PAIRS):
            index += 1
            continue
        if token == "--output" and index + 2 < len(tokens) and tokens[index + 1] == "type":
            index += 3
            continue
        if token == "--process" and index + 3 < len(tokens) and tokens[index + 1] == "output" and tokens[index + 2] == "type":
            index += 4
            continue
        out.append(token)
        index += 1
    return out


def _finished(path: str):
    """The completed Result in *path* (or its newest child), or ``None``."""
    try:
        result = px.results(path).latest()
    except Exception:
        return None
    return result if result.complete else None


def finished(path: str, args=None):
    """The cached result for *path*, when its runstring matches *args*."""
    result = _finished(path)
    if result is None:
        return None
    if args is not None and result.args:
        if identity_args(result.args) != identity_args(args):
            return None
    return result


def _absolute(path: str, cwd: str | None) -> str:
    if os.path.isabs(path) or cwd is None:
        return path
    return os.path.join(cwd, path)


def run(
    name: str,
    args,
    *,
    reuse: bool = True,
    clean: bool = False,
    quiet: bool = True,
    gui: bool = False,
    path: str | None = None,
    cwd: str | None = None,
    binary: str | None = None,
):
    """Launch one run into ``<path or cwd/name>`` and return its :class:`Result`.

    With ``reuse`` (the default) a run whose recorded runstring matches and
    whose manifest says ``complete`` is not launched again - that is what makes
    the analysis cells restartable.  ``gui=True`` runs it interactively and the
    returned path is the ``run_NNN`` directory PHOENIX created.
    """
    target = _absolute(path, cwd) if path is not None else out(name, root=cwd)
    prepared = px.prepare(args, path=target, gui=gui)
    if reuse:
        result = finished(target, prepared)
        if result is not None:
            print("reusing finished run:", result.path)
            return result

    launch = px.run(
        args,
        binary=binary or (BINARY_GUI if gui else BINARY),
        cwd=cwd,
        path=target,
        quiet=quiet,
        clean=clean,
        gui=gui,
    )
    launch.check()
    result = px.results(launch.path).latest()
    print("ran:", result.name, "->", result.path)
    return result


def batch(
    name: str,
    arg_lists,
    *,
    reuse: bool = True,
    clean: bool = False,
    quiet: bool = True,
    gui=False,
    root: str | None = None,
    cwd: str | None = None,
    binary: str | None = None,
    progress: bool = False,
):
    """Launch several runstrings through ``--runs`` (one process, shared JIT cache).

    Returns the :class:`pyphoenix.Results` view of the batch root.  ``gui=True``
    (or a list of indices) renders the selected runs in the GUI; see
    :func:`pyphoenix.run_batch`.
    """
    root = root if root is not None else out(name, root=cwd)
    px.run_batch(
        arg_lists,
        binary=binary or (BINARY_GUI if gui else BINARY),
        root=root,
        cwd=cwd,
        name=name,
        skip_existing=reuse,
        clean=clean,
        quiet=quiet,
        progress=progress,
        gui=gui,
    )
    return px.results(root)


# ---------------------------------------------------------------------------
# interactive settings (ipywidgets) and runstring reporting
# ---------------------------------------------------------------------------


def _parse_indices(text) -> list[int]:
    if isinstance(text, (list, tuple, set)):
        return [int(value) for value in text]
    return [int(part) for part in re.split(r"[,\s]+", str(text).strip()) if part]


class Settings:
    """The global settings cell of a notebook.

    Declare the notebook's controls once, call :meth:`show` to render them as
    ipywidgets checkboxes/dropdowns, then :meth:`apply` to copy the current
    widget values into attributes (``settings.quick``, ``settings.fig2`` ...).
    A short second cell can call ``apply()`` again after the user toggles
    something, so the derived values are recomputed without re-running the
    physics constants.

    The standard controls are:

    ``quick``              fast/short campaign instead of the full samples
    ``visualize``          show runs in the PHOENIX GUI
    ``visualize_scope``    ``all`` or ``selected`` indices (batch notebooks)
    ``visualize_runs``     comma-separated indices for ``selected``
    ``visualize_limit``    how many per-run launches may open a window
    ``print_runstrings``   echo every command before launching it
    ``export_runstrings``  write them to ``runstrings.txt``
    ``reuse`` / ``clean``  reuse finished runs / wipe changed directories

    Notebook-specific toggles are added with :meth:`toggle` (or :meth:`choice`
    / :meth:`integer`).
    """

    def __init__(self, title: str, *, quick: bool = False, reuse: bool = True,
                 clean: bool = False, visualize_limit: int = 1):
        self.title = title
        self._specs: list[dict] = []
        self._widgets: dict[str, object] = {}
        self._runstrings: list[tuple[str, str]] = []
        self._gui_launches = 0

        self.toggle("quick", "Quick mode (fast / fewer samples)", quick)
        self.toggle("visualize", "Show runs in the PHOENIX GUI", False)
        self.choice("visualize_scope", "GUI runs", ["selected", "all"], "selected")
        self.text("visualize_runs", "GUI indices (comma separated)", "0")
        self.integer("visualize_limit", "GUI windows for per-run notebooks",
                     visualize_limit, 0, 999)
        self.toggle("print_runstrings", "Print runstrings", False)
        self.toggle("export_runstrings", "Export runstrings to runstrings.txt", False)
        self.toggle("reuse", "Reuse finished runs", reuse)
        self.toggle("clean", "Clean changed runs", clean)
        self.apply()

    # -- declaration -----------------------------------------------------

    def add(self, key: str, label: str, kind: str, default,
            *, options=None, minimum: int = 0, maximum: int = 999, help: str = ""):
        self._specs.append(
            {
                "key": key,
                "label": label,
                "kind": kind,
                "default": default,
                "options": list(options or []),
                "minimum": minimum,
                "maximum": maximum,
                "help": help,
            }
        )
        setattr(self, key, default)
        return self

    def toggle(self, key: str, label: str, default: bool = False, *, help: str = ""):
        return self.add(key, label, "bool", bool(default), help=help)

    def choice(self, key: str, label: str, options, default, *, help: str = ""):
        return self.add(key, label, "choice", default, options=options, help=help)

    def integer(self, key: str, label: str, default: int,
                minimum: int = 0, maximum: int = 999, *, help: str = ""):
        return self.add(key, label, "int", int(default), minimum=minimum,
                        maximum=maximum, help=help)

    def text(self, key: str, label: str, default: str, *, help: str = ""):
        return self.add(key, label, "text", str(default), help=help)

    # -- widgets ---------------------------------------------------------

    def show(self):
        """Render the controls (ipywidgets); falls back to the printed defaults."""
        try:
            import ipywidgets as widgets
            from IPython.display import clear_output, display
        except ImportError:  # pragma: no cover - minimal environments
            print("ipywidgets/IPython not available - using the printed defaults.")
            self.summary()
            return self

        clear_output(wait=False)
        rows: list = [widgets.HTML("<b>%s - global settings</b>" % self.title)]

        for spec in self._specs:
            key, kind, default = spec["key"], spec["kind"], spec["default"]
            description = spec["label"]
            if kind == "bool":
                widget = widgets.Checkbox(value=bool(default), description=description,
                                          indent=False, layout=widgets.Layout(width="auto"))
            elif kind == "choice":
                widget = widgets.Dropdown(options=spec["options"], value=default,
                                          description=description,
                                          layout=widgets.Layout(width="auto"))
            elif kind == "int":
                widget = widgets.BoundedIntText(value=int(default),
                                                min=spec["minimum"], max=spec["maximum"],
                                                description=description,
                                                layout=widgets.Layout(width="auto"))
            else:
                widget = widgets.Text(value=str(default), description=description,
                                      layout=widgets.Layout(width="auto"))
            if spec["help"]:
                widget.tooltip = spec["help"]
            self._widgets[key] = widget
            rows.append(widget)

        def _gate(_change=None):
            enabled = bool(self._widgets["visualize"].value)
            for key in ("visualize_scope", "visualize_runs", "visualize_limit"):
                self._widgets[key].disabled = not enabled

        self._widgets["visualize"].observe(_gate, names="value")
        _gate()
        display(widgets.VBox(rows))
        return self

    def apply(self):
        """Copy the current widget values into attributes and return ``self``."""
        for spec in self._specs:
            widget = self._widgets.get(spec["key"])
            value = getattr(widget, "value", spec["default"]) if widget is not None \
                else spec["default"]
            if spec["kind"] == "int":
                value = int(value)
            elif spec["kind"] == "bool":
                value = bool(value)
            elif spec["kind"] == "text":
                value = str(value)
            setattr(self, spec["key"], value)
        return self

    # -- summary ---------------------------------------------------------

    def summary(self, *, runs=None, extra=None) -> None:
        """Print the active settings and, when given, the planned run count."""
        rows = [
            ("notebook", self.title),
            ("mode", "quick (fast / fewer samples)" if self.quick else "full"),
            ("visualize", "on" if self.visualize else "off"),
        ]
        if self.visualize:
            if self.visualize_scope == "all":
                rows.append(("gui runs", "all"))
            else:
                rows.append(("gui runs", "selected: %s" % self.visualize_runs))
            rows.append(("gui per-run limit", str(self.visualize_limit)))
        rows += [
            ("reuse finished", "on" if self.reuse else "off"),
            ("clean changed", "on" if self.clean else "off"),
            ("print runstrings", "on" if self.print_runstrings else "off"),
            ("export runstrings", "on" if self.export_runstrings else "off"),
        ]
        if runs is not None:
            rows.append(("resulting runs", str(runs)))
        for spec in self._specs:
            if spec["key"] in {
                "quick", "visualize", "visualize_scope", "visualize_runs",
                "visualize_limit", "print_runstrings", "export_runstrings",
                "reuse", "clean",
            }:
                continue
            rows.append((spec["key"], str(getattr(self, spec["key"], spec["default"]))))
        if extra:
            rows.extend(extra)
        table(rows, ("setting", "value"))

    # -- run planning ----------------------------------------------------

    def gui_indices(self, count: int) -> list[int]:
        """Batch indices to render (``[]`` when visualization is off)."""
        if not self.visualize:
            return []
        if self.visualize_scope == "all":
            return list(range(count))
        try:
            wanted = _parse_indices(self.visualize_runs)
        except ValueError:
            print("visualize_runs: not a list of indices - GUI disabled")
            return []
        selected = sorted({index for index in wanted if 0 <= index < count})
        ignored = sorted({index for index in wanted if index < 0 or index >= count})
        if ignored:
            print("visualize_runs: ignoring out-of-range indices", ignored)
        return selected

    def wants_gui(self) -> bool:
        """True for the next per-run launch while the GUI window budget lasts."""
        if not self.visualize:
            return False
        if self._gui_launches >= int(self.visualize_limit):
            return False
        self._gui_launches += 1
        return True

    # -- runstrings ------------------------------------------------------

    def record(self, label: str, args, *, path: str | None = None, gui: bool = False) -> str:
        """Remember/print/export one runstring and return its text."""
        text = px.runstring(
            args,
            binary=(BINARY_GUI if gui else BINARY),
            path=path,
            gui=gui,
        )
        self._runstrings.append((label, text))
        if self.print_runstrings:
            print("%-12s %s" % (label, text))
        return text

    def write_runstrings(self, path: str) -> str | None:
        """Write every remembered runstring to *path* when export is enabled."""
        if not self.export_runstrings:
            return None
        target = os.path.abspath(path)
        lines = ["# %s - runstrings" % self.title, ""]
        for label, text in self._runstrings:
            lines.append("# %s" % label)
            lines.append(text)
            lines.append("")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        print("runstrings ->", target)
        return target

    # -- launching -------------------------------------------------------

    def run(self, label: str, args, *, path: str, cwd: str | None = None,
            quiet: bool = True, binary: str | None = None, allow_gui: bool = True):
        """Launch one run, honouring the standard settings.

        The runstring is recorded before the launch; a cached run records the
        headless variant (nothing opens) and a fresh one records the mode that
        actually executes.
        """
        target = _absolute(path, cwd)
        prepared = px.prepare(args, path=target, gui=False)
        cached = finished(target, prepared) if self.reuse else None
        gui = bool(allow_gui and cached is None and self.wants_gui())
        self.record(label, args, path=target, gui=gui)
        self.write_runstrings(os.path.join(cwd or ".", "runstrings.txt"))
        return run(
            label,
            args,
            path=target,
            cwd=cwd,
            reuse=self.reuse,
            clean=self.clean,
            quiet=quiet,
            gui=gui,
            binary=binary or (BINARY_GUI if gui else BINARY),
        )

    def batch(self, name: str, arg_lists, *, root: str, cwd: str | None = None,
              quiet: bool = True, binary: str | None = None):
        """Launch a ``--runs`` batch, honouring the standard settings."""
        arg_lists = list(arg_lists)
        indices = self.gui_indices(len(arg_lists))
        root_abs = os.path.abspath(os.path.join(cwd or ".", root)) \
            if not os.path.isabs(root) else root
        for index, args in enumerate(arg_lists):
            gui = bool(indices) and (len(indices) == len(arg_lists) or index in indices)
            self.record(
                "%s_%03d" % (name, index),
                args,
                path=os.path.join(root_abs, "%s_%03d" % (name, index)),
                gui=gui,
            )
        self.write_runstrings(os.path.join(cwd or ".", "runstrings.txt"))

        if indices and len(indices) == len(arg_lists):
            gui = True
        elif indices:
            gui = indices
        else:
            gui = False
        return batch(
            name,
            arg_lists,
            root=root,
            cwd=cwd,
            reuse=self.reuse,
            clean=self.clean,
            quiet=quiet,
            gui=gui,
            binary=binary or (BINARY_GUI if gui else BINARY),
        )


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
    ``--process output <WHAT> every <n> it`` each row is exactly ``n`` steps, so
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
    """Space-time image of ``--process output matrices`` frames: one spatial axis vs time."""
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
    stamps = [float(t or 0.0) for t in stamps]
    ax.imshow(
        image,
        aspect="auto",
        extent=(stamps[0], stamps[-1], 0, image.shape[0]),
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
