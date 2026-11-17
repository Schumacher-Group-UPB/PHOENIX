"""Launch PHOENIX from a plain argument list.

There is intentionally no configuration model here.  A run is exactly what you
would type in a terminal, split into a list::

    px.run(["--system", "gpscalar", "--N", 128, 128, ...])

Three conveniences are applied to every launch:

* ``--output type npy`` is appended and any user-supplied legacy format flag
  (``--outputFileType``/``--of``) is **removed**, because pyphoenix mode is
  NumPy-only.  This cannot be overridden through the wrapper: for ``txt`` or
  ``.ash`` output, launch the PHOENIX binary directly;
* ``path=...`` can inject ``--path`` without hand-editing the list;
* ``-headless`` is appended when missing, so a launch never opens a window by
  accident. ``gui=True`` is the explicit opt-out (and switches on ``-start``).

A launch record (:class:`Run` / :class:`Batch`) only says what was started and
where it wrote.  Reading the results is separate: see :func:`pyphoenix.results`.

Batches use PHOENIX's own ``--runs <spec-file>`` mode, so all runs execute in
one process and share the JIT cache.  Spec lines are written with the solver's
own quoting rules, so an argument may contain spaces, ``#`` or quotes.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence, Union

from pyphoenix._version import __version__
from pyphoenix.binary import BinaryNotFoundError, find_binary

_RUNTIME_ENV = "PHOENIX_RUNTIME"
_WINDOWS_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")

__all__ = [
    "run",
    "run_batch",
    "prepare",
    "runstring",
    "Run",
    "Batch",
    "PhoenixError",
    "SIDECAR_NAME",
]

PathLike = Union[str, os.PathLike]

#: Per-run launch sidecar written next to PHOENIX's own ``manifest.json``.
SIDECAR_NAME = "pyphoenix.json"

#: PHOENIX's per-run banner: ``[3/75] <run-dir>`` (possibly ANSI-prefixed and
#: with a ``(skipped)`` marker).
_BATCH_LINE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\](.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

_PATH_FLAGS = ("--path", "--workspace", "--outputPath")
_FORMAT_FLAGS = ("--outputFileType", "--of")
#: Bare switches that turn the window off. A GUI launch drops all of them.
_RENDER_OFF_FLAGS = ("-headless", "-norender", "-nosfml")
_DATA_DIR = "data"

#: PHOENIX's own line when the GUI picks its ``run_NNN`` output directory.
_RUN_DIRECTORY = re.compile(r"Run output directory:\s*'([^']+)'")


class PhoenixError(RuntimeError):
    """A PHOENIX process returned a non-zero exit code."""

    def __init__(self, run: "Run"):
        self.run = run
        tail = "\n".join((run.stdout or "").strip().splitlines()[-20:])
        super().__init__(
            "PHOENIX failed with exit code %s%s"
            % (run.returncode, ("\n" + tail) if tail else "")
        )


def _as_args(args: Sequence[object]) -> list[str]:
    if isinstance(args, str):
        raise TypeError("run() expects a list of arguments, not a single string")
    return [str(value) for value in args]


def _strip_flag(args: list[str], flags: Sequence[str]) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token in flags:
            index += 2
            continue
        if any(token.startswith(flag + "=") for flag in flags):
            index += 1
            continue
        out.append(token)
        index += 1
    return out


def _strip_bare_flags(args: list[str], flags: Sequence[str]) -> list[str]:
    """Remove exact bare switches without consuming a following value."""
    return [token for token in args if token not in flags]


def _prepare_args(args: Sequence[object], path: Optional[PathLike], *, gui: bool = False) -> list[str]:
    """The argv pyphoenix actually launches (and records).

    Headless is the wrapper's default: ``-headless`` is appended when the
    caller did not already pass it, so a printed runstring behaves like the
    notebook run. ``gui=True`` is the explicit opt-out: every render-disabling
    switch is removed and ``-start`` begins the run instead of opening the
    Setup workspace.
    """
    prepared = _strip_flag(_as_args(args), _FORMAT_FLAGS)
    if gui:
        prepared = _strip_bare_flags(prepared, _RENDER_OFF_FLAGS)
        if "-start" not in prepared:
            prepared.append("-start")
    elif "-headless" not in prepared:
        prepared.append("-headless")
    if path is not None:
        prepared = _strip_flag(prepared, _PATH_FLAGS)
        prepared.extend(["--path", os.fspath(path)])
    prepared.extend(["--output", "type", "npy"])
    return prepared


def prepare(
    args: Sequence[object],
    *,
    path: Optional[PathLike] = None,
    gui: bool = False,
) -> list[str]:
    """The exact argument list :func:`run` would launch, without launching."""
    return _prepare_args(args, path, gui=gui)


def _shell_command(command: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline([str(token) for token in command])
    return shlex.join(str(token) for token in command)


def runstring(
    args: Sequence[object],
    *,
    binary: Optional[Union[str, os.PathLike]] = None,
    directory: Optional[Union[str, os.PathLike]] = None,
    path: Optional[PathLike] = None,
    gui: bool = False,
) -> str:
    """A copy-pasteable shell command for the run :func:`run` would launch."""
    executable = _resolve_binary(binary, directory)
    return _shell_command([executable, *_prepare_args(args, path, gui=gui)])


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


def _gui_run_directory(output_path: str, stdout: str) -> str:
    """The ``run_NNN`` directory the GUI created, or *output_path*."""
    for line in reversed((stdout or "").splitlines()):
        match = _RUN_DIRECTORY.search(line)
        if match:
            candidate = os.path.abspath(match.group(1))
            if os.path.isdir(candidate):
                return candidate
    try:
        candidates = [
            item for item in Path(output_path).glob("run_*") if item.is_dir()
        ]
    except OSError:
        candidates = []
    if not candidates:
        return output_path
    return str(max(candidates, key=lambda item: item.stat().st_mtime).resolve())


def _quote_token(token: str) -> str:
    """Quote one spec token the way PHOENIX's ``CLIO::quoteArg`` does.

    A token is left alone unless it is empty or contains whitespace, ``"``,
    ``'`` or ``#`` (the solver's spec reader splits on whitespace and treats
    ``#`` as a comment).  Inside the quotes ``\\`` and ``"`` are escaped, which
    is what ``CLIO::tokenizeConfigLine`` unescapes again; the solver escapes a
    backslash only when it would confuse the tokenizer, but both spellings read
    back as the same token.  An unquoted backslash is kept verbatim so Windows
    paths stay readable.
    """
    if token and not any(
        char.isspace() or char in "\"'#" for char in token
    ):
        return token
    escaped = token.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + escaped + '"'


def _absolute(path: PathLike, cwd: Optional[PathLike]) -> str:
    target = Path(path).expanduser()
    if target.is_absolute():
        return str(target)
    base = Path(cwd).expanduser() if cwd is not None else Path.cwd()
    return str((base / target).resolve())


def _path_from_args(args: Sequence[str], cwd: Optional[PathLike]) -> str:
    for index, token in enumerate(args):
        if token in _PATH_FLAGS and index + 1 < len(args):
            return _absolute(args[index + 1], cwd)
    return _absolute(_DATA_DIR, cwd)


def _resolve_binary(binary, directory) -> str:
    if binary is None:
        return find_binary(directory=directory)
    candidate = Path(str(binary)).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.is_dir():
        return find_binary(directory=candidate)
    return find_binary(path=candidate)


def _requested_backend(args: Sequence[str]) -> Optional[str]:
    """Value of ``--backend`` in *args*, if the caller passed one."""
    for index, token in enumerate(args):
        if token == "--backend" and index + 1 < len(args):
            return str(args[index + 1])
        if token.startswith("--backend="):
            return token.split("=", 1)[1]
    return None


@dataclass(frozen=True)
class _ContainerLaunch:
    """Everything needed to run one PHOENIX invocation in a container."""

    workspace: Path
    args: list[str]
    argv: list[str]
    reference: str
    digest: str


def _container_launch(
    args: Sequence[str],
    *,
    path: Optional[PathLike],
    cwd: Optional[PathLike],
    image: Optional[str],
    pull: bool,
    env: Optional[dict],
) -> _ContainerLaunch:
    """Resolve an image and turn *args* into a ``docker run`` invocation.

    *args* must already be :func:`_prepare_args` output (``-headless`` and
    ``--output type npy`` applied).  ``--path`` is stripped and re-appended
    pointing at the container mount, so the host workspace is always where
    PHOENIX writes.  On a Windows host any other absolute host path cannot be
    mounted, so it is rejected loudly rather than silently resolving to a
    different file inside the container.
    """
    from pyphoenix import container  # imported lazily: only the container path needs it

    if path is None:
        # The user may have passed --path inside the argument list instead of
        # path=...; the workspace mount has to follow it either way.
        path = _path_from_args(list(args), cwd)
    workspace = container.host_workspace(path, cwd)
    workspace.mkdir(parents=True, exist_ok=True)

    cleaned = _strip_flag(list(args), ("--path", "--workspace", "--outputPath"))
    if os.name == "nt":
        offending = [token for token in cleaned if _WINDOWS_ABSOLUTE.match(token)]
        if offending:
            raise ValueError(
                "a container run cannot see absolute Windows paths (%s). Use path=... "
                "for the workspace and refer to inputs by paths relative to it."
                % ", ".join(offending)
            )

    launch = container.prepare_launch(
        backend=_requested_backend(cleaned),
        image=image,
        pull_if_missing=pull,
        workspace=workspace,
        env=env,
    )
    prepared = [*cleaned, "--path", launch.container_workspace]
    return _ContainerLaunch(
        workspace=workspace,
        args=prepared,
        argv=launch.argv(prepared),
        reference=launch.reference,
        digest=launch.digest,
    )


def _slangc_beside(binary: str) -> Optional[str]:
    root = Path(binary).resolve().parent
    for base in (root, root / "bin"):
        for name in ("slangc.exe", "slangc"):
            candidate = base / name
            if candidate.is_file():
                return str(candidate)
    return None


def _environment(binary: str, env: Optional[dict]) -> dict:
    result = dict(os.environ)
    if env:
        result.update({str(key): str(value) for key, value in env.items()})
    if "PHOENIX_SLANGC" not in result:
        slangc = _slangc_beside(binary)
        if slangc:
            result["PHOENIX_SLANGC"] = slangc
    return result


def _console(text: str) -> None:
    """Write to stdout without raising on a non-UTF-8 Windows console."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    sys.stdout.flush()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _duration(seconds: Optional[float]) -> str:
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


def _write_sidecar(directory: PathLike, payload: dict) -> None:
    """Write ``<directory>/pyphoenix.json``; never fail a launch over it."""
    target = Path(directory) / SIDECAR_NAME
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        pass


def _sidecar(
    args: Sequence[str],
    command: Sequence[str],
    binary: str,
    cwd: Optional[PathLike],
    path: str,
) -> dict:
    return {
        "schema": 1,
        "pyphoenix_version": __version__,
        "args": list(args),
        "command": list(command),
        "binary": binary,
        "cwd": str(cwd) if cwd is not None else None,
        "path": path,
        "started": _now_iso(),
    }


def _launch(
    command: list[str],
    *,
    cwd: Optional[PathLike],
    quiet: bool,
    env: Optional[dict],
    on_line: Optional[Callable[[str], None]] = None,
) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=_environment(command[0], env),
    )
    assert process.stdout is not None
    lines: list[str] = []
    for line in process.stdout:
        lines.append(line)
        if on_line is not None:
            on_line(line)
        if not quiet:
            _console(line)
    process.stdout.close()
    return process.wait(), "".join(lines)


@dataclass
class Run:
    """One PHOENIX launch: the command, the output directory and its exit code.

    This object deliberately has no loader methods.  Use
    :func:`pyphoenix.results` (``px.results(run.path)``) to read the data.
    """

    args: list[str]
    path: str
    command: list[str]
    cwd: Optional[str] = None
    returncode: Optional[int] = None
    stdout: str = ""
    skipped: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def check(self) -> "Run":
        if not self.ok:
            raise PhoenixError(self)
        return self

    def __repr__(self) -> str:
        return "Run(path=%r, returncode=%r%s)" % (
            self.path,
            self.returncode,
            ", skipped=True" if self.skipped else "",
        )


@dataclass
class Batch:
    """The result of one ``PHOENIX --runs`` invocation."""

    runs: list[Run]
    spec: str
    command: list[str]
    returncode: Optional[int] = None
    stdout: str = ""
    root: str = ""
    name: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def executed(self) -> int:
        """Number of runs this invocation actually simulated."""
        return sum(1 for run in self.runs if not run.skipped)

    @property
    def skipped(self) -> int:
        """Number of runs skipped because ``skip_existing=True`` found them."""
        return sum(1 for run in self.runs if run.skipped)

    def check(self) -> "Batch":
        if not self.ok:
            tail = "\n".join((self.stdout or "").strip().splitlines()[-20:])
            raise PhoenixError(
                Run(
                    args=list(self.command),
                    path=str(Path(self.spec).parent),
                    command=self.command,
                    returncode=self.returncode,
                    stdout=tail,
                )
            )
        return self

    def __iter__(self) -> Iterator[Run]:
        return iter(self.runs)

    def __len__(self) -> int:
        return len(self.runs)

    def __getitem__(self, index: int) -> Run:
        return self.runs[index]

    def __repr__(self) -> str:
        return "Batch(%d run(s), %d skipped, returncode=%r)" % (
            len(self.runs),
            self.skipped,
            self.returncode,
        )


def run(
    args: Sequence[object],
    *,
    binary: Optional[Union[str, os.PathLike]] = None,
    directory: Optional[Union[str, os.PathLike]] = None,
    cwd: Optional[Union[str, os.PathLike]] = None,
    path: Optional[Union[str, os.PathLike]] = None,
    quiet: bool = False,
    check: bool = True,
    env: Optional[dict] = None,
    record: bool = True,
    clean: bool = False,
    gui: bool = False,
    runtime: str = "auto",
    image: Optional[str] = None,
    pull: bool = False,
) -> Run:
    """Launch PHOENIX with a regular command-line argument list.

    ``args`` must not contain the executable itself; it is prepended after the
    binary is resolved.  ``--output type npy`` is always appended and any
    legacy ``--outputFileType``/``--of`` you pass is removed: pyphoenix mode is
    NumPy-only and **cannot be overridden** through the wrapper (launch the
    PHOENIX binary directly for ``txt``/``.ash`` output).

    Headless is the default: ``-headless`` is appended when missing, so a
    missing flag can no longer open a window by accident. Pass ``gui=True`` to
    run interactively instead: the render-disabling switches are removed,
    ``-start`` begins the run, and the returned :class:`Run` points at the
    ``run_NNN`` directory the GUI created (use a GUI-capable binary such as
    ``PHOENIX_GUI``).

    With ``record=True`` (the default) the launched argv is written to
    ``<run>/pyphoenix.json`` before the process starts and updated when it
    exits, so :func:`pyphoenix.results` can find the run after a restart.  A
    GUI run cannot know its directory before it starts, so its sidecar is
    written once the directory is known.

    ``clean=True`` removes the output directory before launching.  Use it when
    re-running a configuration whose grid, time window or output selection has
    changed: PHOENIX overwrites the files it writes but leaves files from the
    previous configuration behind (notably stale history frames).
    """
    mode = (runtime or os.environ.get(_RUNTIME_ENV) or "auto").lower()
    if mode not in ("auto", "native", "docker"):
        raise ValueError("runtime must be 'auto', 'native' or 'docker', not %r" % runtime)

    executable: Optional[str] = None
    if mode != "docker":
        try:
            executable = _resolve_binary(binary, directory)
        except BinaryNotFoundError:
            if mode == "native":
                raise

    launcher = None
    if executable is not None:
        prepared = _prepare_args(args, path, gui=gui)
        output_path = _path_from_args(prepared, cwd)
        command = [executable, *prepared]
    else:
        # No local executable (or runtime="docker"): run the container image.
        if gui:
            raise ValueError(
                "a GUI run inside a container needs a display server, which pyphoenix "
                "does not set up yet. Use runtime='native' for the GUI, or run headless."
            )
        launcher = _container_launch(
            _prepare_args(args, None, gui=gui),
            path=path,
            cwd=cwd,
            image=image,
            pull=pull,
            env=env,
        )
        prepared = launcher.args
        output_path = str(launcher.workspace)
        command = launcher.argv

    if clean:
        shutil.rmtree(output_path, ignore_errors=True)
        if launcher is not None:
            # The bind-mount source must exist before `docker run`.
            Path(output_path).mkdir(parents=True, exist_ok=True)

    sidecar = None
    started = 0.0
    if record:
        started = time.monotonic()
        sidecar = _sidecar(
            prepared, command, executable or (launcher.reference if launcher else ""), cwd, output_path
        )
        if launcher is not None:
            sidecar.update(runtime="docker", image=launcher.reference, image_digest=launcher.digest)
        else:
            sidecar.update(runtime="native")
        if not gui:
            _write_sidecar(output_path, sidecar)

    try:
        returncode, output = _launch(command, cwd=cwd, quiet=quiet, env=env)
    except BaseException as exc:
        if sidecar is not None:
            sidecar.update(
                finished=_now_iso(),
                duration_s=round(time.monotonic() - started, 3),
                error="%s: %s" % (type(exc).__name__, exc),
            )
            _write_sidecar(output_path, sidecar)
        raise

    run_path = _gui_run_directory(output_path, output) if gui else output_path

    if sidecar is not None:
        sidecar.update(
            finished=_now_iso(),
            duration_s=round(time.monotonic() - started, 3),
            returncode=returncode,
        )
        sidecar["path"] = run_path
        _write_sidecar(run_path, sidecar)

    result = Run(
        args=prepared,
        path=run_path,
        command=command,
        cwd=str(cwd) if cwd is not None else None,
        returncode=returncode,
        stdout=output,
    )
    if check:
        result.check()
    return result


def run_batch(
    runs: Iterable[Sequence[object]],
    *,
    binary: Optional[Union[str, os.PathLike]] = None,
    directory: Optional[Union[str, os.PathLike]] = None,
    root: Union[str, os.PathLike] = "runs",
    name: str = "run",
    continue_on_error: bool = False,
    skip_existing: bool = False,
    clean: bool = False,
    cwd: Optional[Union[str, os.PathLike]] = None,
    quiet: bool = False,
    progress: bool = True,
    check: bool = True,
    env: Optional[dict] = None,
    record: bool = True,
    gui: Union[bool, int, str, Sequence[int], None] = False,
) -> Batch:
    """Run many argument lists through PHOENIX's ``--runs`` batch mode.

    PHOENIX reads one runstring per spec line using its quote-aware tokenizer,
    so arguments may contain spaces, ``#``, single quotes or double quotes.
    Each token is quoted the way ``CLIO::quoteArg`` does it, except that a
    literal newline is still rejected (a spec file is line-based).  Each run is
    written to ``<root>/<name>_000``, ``<root>/<name>_001``, and so on.

    With ``skip_existing=True`` a line is not executed when the previous spec
    line at the same index is identical and ``<root>/<name>_NNN`` already holds
    a finished run.  Indices stay aligned with *runs*: skipped entries are
    marked ``Run.skipped`` and PHOENIX is told to skip them, so the remaining
    runs keep their original directory names.

    ``clean=True`` removes each *executed* run directory before launching it,
    so files from an earlier configuration (a different grid, time window or
    output selection) cannot mix with the new outputs.  Skipped runs are left
    untouched.  This matters most for history frames, which PHOENIX never
    deletes.

    ``progress=True`` (the default) prints a ``pyphoenix: [k/N] ...`` line as
    PHOENIX starts each run, with elapsed time and a rough ETA, plus a summary
    when the batch finishes.  It works with ``quiet=True`` (which only silences
    PHOENIX's own output) and can be switched off with ``progress=False``.

    ``gui=True`` (or ``"all"``) renders every executed line in the interactive
    GUI via ``--runs ... gui``; a sequence of indices, or ``gui="0, 3"``, shows
    only those lines. The batch blocks on each window until it is closed. The
    GUI writes straight into ``<root>/<name>_NNN``, so results and
    ``skip_existing`` work exactly as in a headless batch. Pass a GUI-capable
    binary (``PHOENIX_GUI``); a build without SFML warns and runs headless.
    """
    executable = _resolve_binary(binary, directory)
    gui_indices = _gui_indices(gui)
    prepared_runs = [_prepare_args(args, path=None) for args in runs]
    if not prepared_runs:
        raise ValueError("run_batch needs at least one run")

    if os.sep in name or (os.altsep and os.altsep in name):
        raise ValueError("batch name must not contain path separators: %r" % name)

    lines: list[str] = []
    for run_index, prepared in enumerate(prepared_runs):
        for token in prepared:
            if "\n" in token or "\r" in token:
                raise ValueError(
                    "PHOENIX --runs cannot represent a line break in an argument "
                    "(run %d, token %r)" % (run_index, token)
                )
        lines.append(" ".join(_quote_token(token) for token in prepared))

    root_path = Path(_absolute(root, cwd))
    root_path.mkdir(parents=True, exist_ok=True)
    spec_path = root_path / (name + ".spec.txt")

    skip_indices: set[int] = set()
    if skip_existing and spec_path.is_file():
        from pyphoenix.results import is_complete

        previous = [
            line.strip()
            for line in spec_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        for index, line in enumerate(lines):
            if index >= len(previous) or previous[index] != line:
                continue
            if is_complete(root_path / ("%s_%03d" % (name, index))):
                skip_indices.add(index)

    spec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if clean:
        for index in range(len(lines)):
            if index in skip_indices:
                continue
            shutil.rmtree(root_path / ("%s_%03d" % (name, index)), ignore_errors=True)

    command = [
        executable,
        "--runs",
        str(spec_path),
        "path",
        str(root_path),
        "name",
        name,
    ]
    if continue_on_error:
        command.append("continue-on-error")
    if skip_indices:
        command.extend(["skip", *[str(index) for index in sorted(skip_indices)]])
    if gui_indices is not None:
        command.append("gui")
        command.extend(str(index) for index in gui_indices)

    run_paths = [str(root_path / ("%s_%03d" % (name, index))) for index in range(len(lines))]

    sidecars: Optional[list[dict]] = None
    started = 0.0
    if record:
        started = time.monotonic()
        sidecars = []
        for index, (prepared, run_path) in enumerate(zip(prepared_runs, run_paths)):
            sidecar = _sidecar(prepared, [executable, *prepared], executable, cwd, run_path)
            sidecar["skipped"] = index in skip_indices
            sidecars.append(sidecar)
            _write_sidecar(run_path, sidecar)

    batch_started = time.monotonic()

    def report(line: str) -> None:
        if not progress:
            return
        parsed = _batch_line(line)
        if parsed is None:
            return
        index, total, name, skipped = parsed
        elapsed = time.monotonic() - batch_started
        done = index - 1
        eta = (elapsed / done * (total - done)) if done > 0 else None
        suffix = "  (skipped)" if skipped else ""
        eta_text = "  elapsed %s, eta %s" % (_duration(elapsed), _duration(eta)) if eta else ""
        _console("pyphoenix: [%d/%d] %s%s%s\n" % (index, total, name, suffix, eta_text))

    if progress:
        _console(
            "pyphoenix: batch %s - %d run(s) -> %s\n"
            % (name, len(lines), root_path)
        )

    if len(skip_indices) == len(lines):
        returncode, output = 0, ""
    else:
        try:
            returncode, output = _launch(
                command, cwd=cwd, quiet=quiet, env=env, on_line=report
            )
        except BaseException as exc:
            if sidecars is not None:
                for run_path, sidecar in zip(run_paths, sidecars):
                    sidecar.update(
                        finished=_now_iso(),
                        duration_s=round(time.monotonic() - started, 3),
                        error="%s: %s" % (type(exc).__name__, exc),
                    )
                    _write_sidecar(run_path, sidecar)
            raise

    if progress:
        if len(skip_indices) == len(lines):
            _console(
                "pyphoenix: nothing to run - all %d run(s) are already complete\n"
                % len(lines)
            )
        else:
            _console(
                "pyphoenix: batch finished in %s - %d executed, %d skipped, exit %s\n"
                % (
                    _duration(time.monotonic() - batch_started),
                    len(lines) - len(skip_indices),
                    len(skip_indices),
                    returncode,
                )
            )

    if sidecars is not None:
        finished = _now_iso()
        duration = round(time.monotonic() - started, 3)
        for index, (prepared, run_path, sidecar) in enumerate(
            zip(prepared_runs, run_paths, sidecars)
        ):
            sidecar.update(finished=finished, duration_s=duration, batch_returncode=returncode)
            if index in skip_indices:
                sidecar["returncode"] = 0
            _write_sidecar(run_path, sidecar)

    batch_runs = [
        Run(
            args=prepared,
            path=run_paths[index],
            command=[executable, *prepared],
            cwd=str(cwd) if cwd is not None else None,
            returncode=0 if index in skip_indices else returncode,
            stdout=output,
            skipped=index in skip_indices,
        )
        for index, prepared in enumerate(prepared_runs)
    ]
    batch = Batch(
        runs=batch_runs,
        spec=str(spec_path),
        command=command,
        returncode=returncode,
        stdout=output,
        root=str(root_path),
        name=name,
    )
    if check:
        batch.check()
    return batch
