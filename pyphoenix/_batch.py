"""Batch-mode helpers for :func:`pyphoenix.run_batch`.

Spec-line validation, skip detection, ``gui=`` normalisation, PHOENIX's
``[k/N]`` banner parsing and the console output pyphoenix prints around a
batch.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from pyphoenix._scan import is_complete
from pyphoenix._spec import join_tokens, runstring_lines

#: PHOENIX's per-run banner: ``[3/75] <run-dir>`` (possibly ANSI-prefixed and
#: with a ``(skipped)`` marker).
_BATCH_LINE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\](.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _gui_indices(gui: Union[bool, int, str, Sequence[int], None]) -> Optional[list[int]]:
    """Normalise the ``gui=`` argument: ``None`` = off, ``[]`` = all, else indices."""
    if gui is None or gui is False:
        return None
    if gui is True:
        return []
    if isinstance(gui, str):
        text = gui.strip().lower()
        if text in ("", "all", "true", "yes"):
            return []
        if text in ("none", "false", "no", "off"):
            return None
        parts = [part for part in re.split(r"[,\s]+", text) if part]
    elif isinstance(gui, int):
        parts = [str(gui)]
    else:
        parts = [str(value) for value in gui]
    indices = [int(part) for part in parts]
    if any(index < 0 for index in indices):
        raise ValueError("gui indices must be >= 0")
    return indices


def _console(text: str) -> None:
    """Write to stdout without raising on a non-UTF-8 Windows console."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    sys.stdout.flush()


def _duration(seconds: Optional[float]) -> str:
    """Format *seconds* as ``1h02m03s`` / ``2m03s`` / ``3s``; ``?`` when unknown."""
    if seconds is None:
        return "?"
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return "%dh%02dm%02ds" % (hours, minutes, secs)
    if minutes:
        return "%dm%02ds" % (minutes, secs)
    return "%ds" % secs


def _batch_line(line: str) -> Optional[tuple[int, int, str, bool]]:
    """Parse PHOENIX's ``[k/N] <dir>`` batch banner, if *line* is one."""
    clean = _ANSI.sub("", line)
    match = _BATCH_LINE.search(clean)
    if match is None:
        return None
    index, total = int(match.group(1)), int(match.group(2))
    rest = match.group(3).strip()
    skipped = rest.endswith("(skipped)")
    if skipped:
        rest = rest[: -len("(skipped)")].strip()
    # Split on both separators: a batch banner may describe a run directory
    # written on another platform (shared results), so `os.path.basename` is
    # wrong here - it only knows the host's separator.
    name = re.split(r"[/\\]", rest.rstrip("/\\"))[-1] or rest
    return index, total, name, skipped


def _batch_run_dir(root: Path, name: str, index: int) -> Path:
    """Output directory of batch run *index*: ``<root>/<name>_NNN``."""
    return root / ("%s_%03d" % (name, index))


def _batch_spec_lines(prepared_runs: Sequence[Sequence[str]]) -> list[str]:
    """One quoted spec line per run; a line break in any token raises :class:`ValueError`."""
    lines: list[str] = []
    for run_index, prepared in enumerate(prepared_runs):
        for token in prepared:
            if "\n" in token or "\r" in token:
                raise ValueError(
                    "PHOENIX --runs cannot represent a line break in an argument "
                    "(run %d, token %r)" % (run_index, token)
                )
        lines.append(join_tokens(prepared))
    return lines


def _skipped_indices(root: Path, name: str, spec_path: Path, lines: Sequence[str]) -> set[int]:
    """Indices whose spec line is unchanged since the last batch and whose run is complete."""
    if not spec_path.is_file():
        return set()
    previous = list(runstring_lines(spec_path.read_text(encoding="utf-8", errors="replace")))
    return {
        index
        for index, line in enumerate(lines)
        if index < len(previous)
        and previous[index] == line
        and is_complete(_batch_run_dir(root, name, index))
    }


def _batch_progress(started: float, enabled: bool) -> Callable[[str], None]:
    """Line callback that prints a ``pyphoenix: [k/N] ...`` line per PHOENIX batch banner.

    The callback ignores every line when *enabled* is false.
    """

    def report(line: str) -> None:
        if not enabled:
            return
        parsed = _batch_line(line)
        if parsed is None:
            return
        index, total, run_name, skipped = parsed
        elapsed = time.monotonic() - started
        done = index - 1
        eta = (elapsed / done * (total - done)) if done > 0 else None
        suffix = "  (skipped)" if skipped else ""
        eta_text = "  elapsed %s, eta %s" % (_duration(elapsed), _duration(eta)) if eta else ""
        _console("pyphoenix: [%d/%d] %s%s%s\n" % (index, total, run_name, suffix, eta_text))

    return report
