#!/usr/bin/env python3
"""Re-execute the example notebooks in place, refreshing their stored outputs.

The notebooks under ``examples/`` are documentation: their stored outputs are
what a reader sees on GitHub, so they have to be regenerated whenever the
solver's behaviour or the Python wrapper changes.  This script does exactly
that, one notebook after another, and writes every notebook back with fresh
``outputs`` and ``execution_count`` fields.

Each notebook is executed the way Jupyter does it - with the notebook's own
directory as the working directory and the kernel named in its metadata - so
relative paths (``examples/unit/runs/...``) resolve as usual.

Only ``nbformat`` and ``nbclient`` are needed on top of the standard library::

    pip install nbformat nbclient ipykernel

The reproduction notebooks render their global settings as ipywidgets.  Install
``ipywidgets`` to see the checkboxes; without it the settings cell falls back to
the printed defaults, so this script still executes them headlessly.

Run ``python examples/run_notebooks.py --help`` for the options.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

# Keep Windows consoles from dying on non-ASCII notebook names or messages.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        try:
            _reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (ValueError, OSError):  # detached / redirected stream
            pass

try:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError
except ImportError as exc:  # pragma: no cover - environment problem
    sys.exit(
        "missing dependency: %s\n"
        "install the notebook extras with:  pip install nbformat nbclient ipykernel" % exc
    )


#: directory containing this script - the default search root
DEFAULT_ROOT = Path(__file__).resolve().parent
#: never descend into Jupyter's own checkpoint copies
EXCLUDED_DIRS = {".ipynb_checkpoints"}
#: used when a notebook has no kernelspec
FALLBACK_KERNEL = "python3"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def out(text: str = "", end: str = "\n") -> None:
    """Write *text* to stdout and flush, so progress lines appear immediately."""
    sys.stdout.write(text + end)
    sys.stdout.flush()


def fmt_size(num_bytes: int) -> str:
    """Human readable file size."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return "%.0f %s" % (size, unit) if unit == "B" else "%.1f %s" % (size, unit)
        size /= 1024.0
    return "%.1f GB" % size


def fmt_duration(seconds: float) -> str:
    """Compact duration, e.g. ``18.4 s`` or ``4m 12s``."""
    if seconds < 120.0:
        return "%.1f s" % seconds
    minutes, rest = divmod(seconds, 60.0)
    if minutes < 60.0:
        return "%dm %02ds" % (int(minutes), int(rest))
    hours, minutes = divmod(int(minutes), 60)
    return "%dh %02dm" % (hours, minutes)


def shorten(text: str, limit: int = 240) -> str:
    """First line of *text*, truncated to *limit* characters."""
    line = (text or "").strip().splitlines()
    first = line[0].strip() if line else ""
    if len(first) > limit:
        first = first[: limit - 3] + "..."
    return first


class _quiet_nbformat:
    """Silence the noisy "cell is missing an id" validation warning.

    Older notebooks in the tree predate nbformat 4.5; reading and writing them
    emits one warning per cell, which drowns out the progress output.
    """

    def __enter__(self):
        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        missing_id = getattr(getattr(nbformat, "validator", None), "MissingIDFieldWarning", None)
        if missing_id is not None:
            warnings.simplefilter("ignore", missing_id)
        return self

    def __exit__(self, *exc_info):
        return self._ctx.__exit__(*exc_info)


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def discover(root: Path) -> list[Path]:
    """Every notebook below *root*, checkpoint copies excluded, deterministically ordered."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        for name in filenames:
            if name.endswith(".ipynb"):
                found.append(Path(dirpath) / name)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def matches(rel: str, patterns: list[str]) -> bool:
    """True if *rel* (posix style) matches any fnmatch *pattern*."""
    target = rel.replace("\\", "/")
    return any(fnmatch.fnmatch(target, pat.replace("\\", "/")) for pat in patterns)


def select(paths: list[Path], root: Path, only: list[str], skip: list[str]) -> list[Path]:
    """Apply ``--only`` / ``--skip`` to the discovered notebooks."""
    chosen: list[Path] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if only and not matches(rel, only):
            continue
        if skip and matches(rel, skip):
            continue
        chosen.append(path)
    return chosen


def count_cells(path: Path) -> tuple[int, int] | None:
    """``(cells, code cells)`` without executing anything, or ``None`` if unreadable."""
    try:
        with _quiet_nbformat():
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        cells = data.get("cells") or []
        code = sum(1 for cell in cells if cell.get("cell_type") == "code")
        return len(cells), code
    except (OSError, ValueError):
        return None


def report(paths: list[Path], root: Path) -> None:
    """Print the selection with sizes and cell counts (``--list`` / ``--dry-run``)."""
    total_size = 0
    total_cells = 0
    total_code = 0
    out("root: %s" % root)
    out("%d notebook(s) selected" % len(paths))
    out("")
    width = len(str(len(paths)))
    for index, path in enumerate(paths, start=1):
        rel = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        total_size += size
        counted = count_cells(path)
        if counted is None:
            cells_text = "? cells"
        else:
            cells, code = counted
            total_cells += cells
            total_code += code
            cells_text = "%d cells (%d code)" % (cells, code)
        out(
            "%*d. %-58s %10s  %s"
            % (width, index, rel, fmt_size(size), cells_text)
        )
    out("")
    if total_cells:
        out(
            "total: %d notebook(s), %s, %d cells (%d code)"
            % (len(paths), fmt_size(total_size), total_cells, total_code)
        )
    else:
        out("total: %d notebook(s), %s" % (len(paths), fmt_size(total_size)))


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


class RecordingClient(NotebookClient):
    """``NotebookClient`` that remembers which cell it is currently executing.

    nbclient does not attach the failing cell to ``CellTimeoutError`` and only
    attaches it to ``CellExecutionError`` indirectly, so recording the index as
    we go is the simplest way to report "cell 17 failed" reliably.
    """

    current_cell: int | None = None

    async def async_execute_cell(  # type: ignore[override]
        self, cell, cell_index, execution_count=None, store_history=True
    ):
        self.current_cell = cell_index
        return await super().async_execute_cell(
            cell,
            cell_index,
            execution_count=execution_count,
            store_history=store_history,
        )


@dataclass
class Result:
    """Outcome of one notebook."""

    rel: str
    status: str  # "ok", "FAILED", "interrupted", "skipped"
    seconds: float = 0.0
    detail: str = ""
    saved: bool = False


def describe_error(exc: BaseException, timeout: int) -> str:
    """One-line description of a notebook failure."""
    if isinstance(exc, CellExecutionError):
        return shorten("%s: %s" % (exc.ename, exc.evalue))
    if isinstance(exc, CellTimeoutError):
        return "CellTimeoutError: a cell exceeded the %d s timeout" % timeout
    return shorten("%s: %s" % (type(exc).__name__, exc))


def read_notebook(path: Path):
    with _quiet_nbformat():
        return nbformat.read(str(path), as_version=4)


def write_notebook(nb, path: Path) -> None:
    with _quiet_nbformat():
        nbformat.write(nb, str(path))


def _kill_kernel(client: NotebookClient) -> None:
    """Best effort: never leave a kernel process behind after a failure."""
    if client.km is None:
        return
    try:
        if client.km.has_kernel:
            client.km.shutdown_kernel(now=True)
    except Exception:  # noqa: BLE001 - already on an error path
        pass


def run_one(path: Path, root: Path, args: argparse.Namespace) -> Result:
    """Execute a single notebook and save it back in place."""
    rel = path.relative_to(root).as_posix()
    started = time.perf_counter()

    try:
        nb = read_notebook(path)
    except Exception as exc:  # unreadable / corrupt notebook
        return Result(
            rel,
            "FAILED",
            time.perf_counter() - started,
            "cannot read: " + shorten(str(exc)),
        )

    kernel = args.kernel or nb.metadata.get("kernelspec", {}).get("name") or FALLBACK_KERNEL
    client = RecordingClient(nb, timeout=args.timeout, kernel_name=kernel, allow_errors=False)

    error: BaseException | None = None
    try:
        client.execute(cwd=str(path.parent))
    except KeyboardInterrupt:
        _kill_kernel(client)
        raise
    except BaseException as exc:  # noqa: BLE001 - reported, not swallowed
        error = exc

    seconds = time.perf_counter() - started

    if error is None:
        status, detail = "ok", ""
    else:
        status = "FAILED"
        cell = client.current_cell
        where = "cell %d" % cell if cell is not None else "cell ?"
        detail = "%s: %s" % (where, describe_error(error, args.timeout))

    # Save on success, and on failure too (unless asked not to) so the user can
    # open the notebook and look at the cell that broke.
    saved = False
    save_error = ""
    if error is None or not args.no_save_on_error:
        try:
            write_notebook(nb, path)
            saved = True
        except Exception as exc:  # noqa: BLE001
            save_error = "could not save: " + shorten(str(exc))
            if status == "ok":
                status = "FAILED"
            detail = (detail + "; " if detail else "") + save_error

    if error is not None:
        _kill_kernel(client)

    return Result(rel, status, seconds, detail, saved)


def summary(results: list[Result]) -> None:
    """Print the final per-notebook table plus totals."""
    out("")
    if results:
        out("summary")
        index_width = len(str(len(results)))
        name_width = max(len("notebook"), min(60, max(len(r.rel) for r in results)))
        out(
            "  %-*s  %-*s  %-10s  %s"
            % (index_width, "#", name_width, "notebook", "status", "duration")
        )
        out("  " + "-" * (index_width + name_width + 26))
        for index, result in enumerate(results, start=1):
            name = result.rel
            if len(name) > name_width:
                name = "..." + name[-(name_width - 3):]
            out(
                "  %-*d  %-*s  %-10s  %s"
                % (
                    index_width,
                    index,
                    name_width,
                    name,
                    result.status,
                    fmt_duration(result.seconds),
                )
            )
            if result.detail:
                out("  %-*s     %s" % (index_width, "", result.detail))

    total = sum(r.seconds for r in results)
    ok = sum(1 for r in results if r.status == "ok")
    failed = [r for r in results if r.status == "FAILED"]
    interrupted = [r for r in results if r.status == "interrupted"]
    out("")
    line = "ran %d notebook(s): %d ok, %d failed" % (len(results), ok, len(failed))
    if interrupted:
        line += ", %d interrupted" % len(interrupted)
    out(line + ", total %s" % fmt_duration(total))
    for result in failed:
        out("  failed: %s (%s)" % (result.rel, result.detail))


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

EPILOG = """\
examples:
  python examples/run_notebooks.py                        re-run everything, in order
  python examples/run_notebooks.py --list                 show what would run
  python examples/run_notebooks.py --only "unit/02_*"     one section only
  python examples/run_notebooks.py --only "*example.ipynb" --timeout 7200
  python examples/run_notebooks.py --skip "reproductions/*" --continue-on-error

Patterns are fnmatch globs matched against the path relative to --root, with
forward slashes (a backslash in the pattern is treated as a slash).  --only and
--skip may be repeated.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_notebooks.py",
        description=(
            "Re-execute every Jupyter notebook under the examples directory, "
            "one at a time, and save it back with fresh outputs."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--root",
        metavar="DIR",
        default=str(DEFAULT_ROOT),
        help="directory to search for *.ipynb (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        metavar="PATTERN",
        action="append",
        default=[],
        help="run only notebooks matching this glob (repeatable)",
    )
    parser.add_argument(
        "--skip",
        metavar="PATTERN",
        action="append",
        default=[],
        help="skip notebooks matching this glob (repeatable)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the notebooks that would run, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="same as --list: discover and report, execute nothing",
    )
    parser.add_argument(
        "--timeout",
        metavar="SECONDS",
        type=int,
        default=3600,
        help="per-cell execution timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="keep going after a failing notebook (default: stop at the first failure)",
    )
    parser.add_argument(
        "--kernel",
        metavar="NAME",
        default=None,
        help="kernel to use instead of the notebook's own kernelspec",
    )
    parser.add_argument(
        "--no-save-on-error",
        action="store_true",
        help="do not write a notebook whose execution failed",
    )
    return parser.parse_args(argv)


def _windows_event_loop_policy() -> None:
    """Use the selector event loop for ZMQ on Windows.

    The default Proactor loop has no ``add_reader``, so jupyter_client either
    warns and spins up a helper thread or fails outright; selecting the loop
    policy avoids that.
    """
    if os.name != "nt":
        return
    import asyncio

    policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy is not None:
        asyncio.set_event_loop_policy(policy())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        out("error: --root is not a directory: %s" % root)
        return 2

    notebooks = select(discover(root), root, args.only, args.skip)

    if args.list or args.dry_run:
        if not notebooks:
            out("no notebooks matched under %s" % root)
            return 0
        report(notebooks, root)
        return 0

    if not notebooks:
        out("no notebooks matched under %s" % root)
        return 2

    _windows_event_loop_policy()

    out("root:    %s" % root)
    out(
        "running: %d notebook(s), per-cell timeout %d s, stop on first error: %s"
        % (len(notebooks), args.timeout, "no" if args.continue_on_error else "yes")
    )
    if args.kernel:
        out("kernel:  %s (forced)" % args.kernel)
    out("")

    total = len(notebooks)
    index_width = len(str(total))
    results: list[Result] = []
    wall_start = time.perf_counter()

    for index, path in enumerate(notebooks, start=1):
        rel = path.relative_to(root).as_posix()
        sys.stdout.write("[%*d/%d] %s ... " % (index_width, index, total, rel))
        sys.stdout.flush()

        try:
            result = run_one(path, root, args)
        except KeyboardInterrupt:
            out("interrupted")
            out("")
            out("interrupted while running: %s" % rel)
            results.append(Result(rel, "interrupted"))
            summary(results)
            out("")
            out("aborted by user after %s" % fmt_duration(time.perf_counter() - wall_start))
            return 130

        results.append(result)
        if result.status == "ok":
            out("ok (%s)" % fmt_duration(result.seconds))
        else:
            out("FAILED (%s)" % fmt_duration(result.seconds))
            if result.detail:
                out("      %s%s" % (result.detail, "" if result.saved else " [not saved]"))
            if not args.continue_on_error:
                out("stopping at the first failure (use --continue-on-error to keep going)")
                break

    summary(results)
    out("wall clock: %s" % fmt_duration(time.perf_counter() - wall_start))

    return 0 if all(result.status == "ok" for result in results) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        out("")
        out("interrupted")
        sys.exit(130)
