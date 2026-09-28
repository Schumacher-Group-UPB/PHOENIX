"""Plot-only helpers shared by the PHOENIX example notebooks.

This module contains **presentation** code and nothing else: no PHOENIX file
I/O, no physics. Everything that reads or computes belongs to :mod:`pyphoenix`
(``px.RunResult.field``/``history``/``analysis``); everything that draws belongs
here, so the notebooks do not each carry their own colormap/layout boilerplate.

``matplotlib`` is imported lazily so the module can be imported in a headless
context (e.g. from a test) without pulling in a backend.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "matrix_extent",
    "plot_matrix",
    "plot_complex",
    "plot_field_grid",
    "animate_frames",
    "symmetry_panel",
]

_COMPONENTS = {
    "density": lambda a: np.abs(a) ** 2,
    "abs2": lambda a: np.abs(a) ** 2,
    "abs": np.abs,
    "amplitude": np.abs,
    "real": np.real,
    "imag": np.imag,
    "phase": np.angle,
    "argument": np.angle,
}


def _as_array(data) -> np.ndarray:
    """Return the ndarray behind *data* (unwrap a :class:`Field`'s ``.data``)."""
    inner = getattr(data, "data", None)
    if isinstance(inner, np.ndarray):
        return inner
    return np.asarray(data)


def _component(data, component: str) -> np.ndarray:
    try:
        return _COMPONENTS[component](_as_array(data))
    except KeyError:
        raise ValueError("unknown component %r (expected one of %s)"
                         % (component, ", ".join(sorted(_COMPONENTS))))


def matrix_extent(field) -> tuple[float, float, float, float]:
    """Physical ``(xmin, xmax, ymin, ymax)`` of a :class:`pyphoenix.analysis.Field`.

    Falls back to array-shape bounds for a bare ndarray.
    """
    extent = getattr(field, "extent", None)
    if extent is not None:
        return tuple(float(v) for v in extent)
    arr = np.asarray(field)
    ny, nx = arr.shape[-2:]
    return (0.0, float(nx), 0.0, float(ny))


def plot_matrix(ax, data, *, extent=None, component: str = "density",
                cmap: str = "turbo", title: Optional[str] = None,
                colorbar: bool = True, fig=None, vmin=None, vmax=None,
                origin: str = "lower", **imshow_kwargs):
    """Draw one matrix with a density/phase/… colormap and return the artist."""
    values = _component(data, component)
    if component in ("phase", "argument"):
        cmap = "twilight" if cmap == "turbo" else cmap
    image = ax.imshow(values, origin=origin, extent=extent, cmap=cmap,
                      aspect="equal", vmin=vmin, vmax=vmax, **imshow_kwargs)
    if title:
        ax.set_title(title)
    if colorbar:
        owner = fig if fig is not None else ax.figure
        owner.colorbar(image, ax=ax, shrink=0.6, aspect=12)
    return image


def plot_complex(field, *, components: Sequence[str] = ("density", "phase"),
                 titles: Optional[Sequence[str]] = None, cmaps: Optional[Sequence[str]] = None,
                 figsize=None, title: Optional[str] = None):
    """A row of panels for one complex field (default: density + phase)."""
    import matplotlib.pyplot as plt
    n = len(components)
    fig, axes = plt.subplots(1, n, figsize=figsize or (5.0 * n, 5.0), squeeze=False)
    axes = axes[0]
    extent = matrix_extent(field)
    cmaps = list(cmaps) if cmaps else ["turbo"] * n
    for ax, component, cmap, panel_title in zip(
            axes, components, cmaps,
            titles or [c.title() for c in components]):
        plot_matrix(ax, field, extent=extent, component=component, cmap=cmap,
                    title=panel_title, fig=fig)
    if title:
        fig.suptitle(title)
    return fig, axes


def plot_field_grid(fields: Iterable, *, components: Sequence[str] = ("density",),
                    titles: Optional[Sequence[str]] = None, cmaps=None,
                    figsize=None):
    """A ``(len(fields) × len(components))`` grid of panels.

    *fields* may be :class:`pyphoenix.analysis.Field` objects or plain arrays;
    each row is one field, each column one component.
    """
    import matplotlib.pyplot as plt
    fields = list(fields)
    components = list(components)
    cmaps = list(cmaps) if cmaps else ["turbo"] * len(components)
    nrows, ncols = len(fields), len(components)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=figsize or (4.5 * ncols, 4.5 * nrows),
                             squeeze=False)
    for r, field in enumerate(fields):
        extent = matrix_extent(field)
        row_title = titles[r] if titles else None
        for c, (component, cmap) in enumerate(zip(components, cmaps)):
            plot_matrix(axes[r][c], field, extent=extent, component=component,
                        cmap=cmap, title=(row_title if c == 0 else None), fig=fig)
    return fig, axes


def animate_frames(frames, times, path, *, extent=None, component: str = "real",
                   vmin=None, vmax=None, fps: int = 15, title: str = "PHOENIX",
                   cmap: str = "turbo"):
    """Write an mp4/gif of *frames* (an iterable of 2-D arrays).

    Returns the output path. ``matplotlib.animation`` is imported lazily.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    frames = [np.asarray(f) for f in frames]
    if not frames:
        raise ValueError("no frames to animate")
    values = [_component(f, component) for f in frames]
    if vmin is None:
        vmin = float(np.min([v.min() for v in values]))
    if vmax is None:
        vmax = float(np.max([v.max() for v in values]))

    fig, ax = plt.subplots()
    image = ax.imshow(values[0], origin="lower", extent=extent, cmap=cmap,
                      aspect="equal", vmin=vmin, vmax=vmax)
    fig.colorbar(image, ax=ax, shrink=0.7, aspect=12)
    time_label = ax.set_title("%s t=%.3f" % (title, float(times[0])))

    def update(i):
        image.set_data(values[i])
        time_label.set_text("%s t=%.3f" % (title, float(times[i])))
        return (image,)

    anim = FuncAnimation(fig, update, frames=len(values), interval=1000 / max(1, fps))
    anim.save(str(path), fps=fps)
    plt.close(fig)
    return str(path)


def symmetry_panel(ax, plus, minus, *, window: float, levels_density: int = 30,
                   levels_phase: int = 50, cmap: str = "turbo"):
    """One example-3 cell: |ψ₊|², |ψ₋|², arg ψ₊, arg ψ₋ in the four quadrants.

    *plus*/*minus* must have ``.x``/``.y`` axes (a :class:`Field`); only the
    ``|x|,|y| < window`` patch is drawn, stacked as in the published figure.
    """
    x = np.asarray(plus.x)
    y = np.asarray(plus.y)
    X, Y = np.meshgrid(x, y)
    mask = (np.abs(X) < window) & (np.abs(Y) < window)
    px_, py_ = X[mask], Y[mask]
    p_plus = plus.data[mask]
    p_minus = minus.data[mask]

    ax.tricontourf(px_, py_, np.abs(p_plus) ** 2, levels=levels_density, cmap=cmap)
    ax.tricontourf(px_ + 2 * window, py_, np.abs(p_minus) ** 2,
                   levels=levels_density, cmap=cmap)
    ax.tricontourf(px_, py_ - 2 * window, np.angle(p_plus),
                   levels=levels_phase, cmap="Grays")
    ax.tricontourf(px_ + 2 * window, py_ - 2 * window, np.angle(p_minus),
                   levels=levels_phase, cmap="Grays")
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
