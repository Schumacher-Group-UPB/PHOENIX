"""Launch PHOENIX from a plain argument list.

There is intentionally no configuration model here.  A run is exactly what you
would type in a terminal, split into a list::

    px.run(["--system", "gpscalar", "--N", 128, 128, ...])

Three conveniences are applied to every launch:

* ``--process output type npy`` is appended and any user-supplied legacy format flag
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

import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Union

from pyphoenix._argv import (
    _PATH_FLAGS,
    _absolute,
    _path_from_args,
    _prepare_args,
    _requested_backend,
    _strip_flag,
)
from pyphoenix._batch import (
    _batch_progress,
    _batch_run_dir,
    _batch_spec_lines,
    _console,
    _duration,
    _gui_indices,
    _skipped_indices,
)
from pyphoenix._records import Batch, PhoenixError, Run
from pyphoenix._sidecar import _sidecar, _stamp, _write_sidecar
from pyphoenix._spec import SIDECAR_NAME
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

#: PHOENIX's own line when the GUI picks its ``run_NNN`` output directory.
_RUN_DIRECTORY = re.compile(r"Run output directory:\s*'([^']+)'")


def prepare(
    args: Sequence[object],
    *,
    path: Optional[PathLike] = None,
    gui: bool = False,
) -> list[str]:
    """The exact argument list :func:`run` would launch, without launching."""
    return _prepare_args(args, path, gui=gui)


def _shell_command(command: Sequence[str]) -> str:
    """Join *command* into one copy-pasteable shell string (``cmd`` quoting on Windows, ``shlex`` elsewhere)."""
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


def _resolve_binary(binary, directory) -> str:
    """Resolve the PHOENIX executable: an explicit file or directory, else :func:`find_binary`."""
    if binary is None:
        return find_binary(directory=directory)
    candidate = Path(str(binary)).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.is_dir():
        return find_binary(directory=candidate)
    return find_binary(path=candidate)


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
    ``--process output type npy`` applied).  ``--path`` is stripped and re-appended
    pointing at the container mount, so the host workspace is always where
    PHOENIX writes.  On a Windows host any other absolute host path cannot be
    mounted, so it is rejected loudly rather than silently resolving to a
    different file inside the container.
    """
    from pyphoenix import container  # imported lazily: only the container path needs it

    if path is None:
        path = _path_from_args(list(args), cwd)
    workspace = container.host_workspace(path, cwd)
    workspace.mkdir(parents=True, exist_ok=True)

    cleaned = _strip_flag(list(args), _PATH_FLAGS)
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
    """Path of a ``slangc`` shipped next to *binary* (or in its ``bin/``), if any."""
    root = Path(binary).resolve().parent
    for base in (root, root / "bin"):
        for name in ("slangc.exe", "slangc"):
            candidate = base / name
            if candidate.is_file():
                return str(candidate)
    return None


def _environment(binary: str, env: Optional[dict]) -> dict:
    """Process environment for a launch: ``os.environ`` plus *env*, with ``PHOENIX_SLANGC`` defaulted."""
    result = dict(os.environ)
    if env:
        result.update({str(key): str(value) for key, value in env.items()})
    if "PHOENIX_SLANGC" not in result:
        slangc = _slangc_beside(binary)
        if slangc:
            result["PHOENIX_SLANGC"] = slangc
    return result


def _launch(
    command: list[str],
    *,
    cwd: Optional[PathLike],
    quiet: bool,
    env: Optional[dict],
    on_line: Optional[Callable[[str], None]] = None,
) -> tuple[int, str]:
    """Run *command* to completion, streaming its merged stdout/stderr.

    Every line goes to *on_line* when given and to the console unless *quiet*.
    Returns ``(returncode, full output)``.
    """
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


def _launch_recorded(
    command: list[str],
    *,
    cwd: Optional[PathLike],
    quiet: bool,
    env: Optional[dict],
    on_line: Optional[Callable[[str], None]] = None,
    records: Sequence[tuple[PathLike, dict]] = (),
    started: float = 0.0,
) -> tuple[int, str]:
    """Run *command* via :func:`_launch`, recording a launch failure in the sidecars.

    *records* pairs each sidecar with the directory it is written to.  When the
    launch raises (the binary cannot start, Ctrl-C, ...), every sidecar gains
    ``finished``, ``duration_s`` and ``error`` and is rewritten before the
    exception propagates.  With no *records* this is exactly :func:`_launch`.
    """
    try:
        return _launch(command, cwd=cwd, quiet=quiet, env=env, on_line=on_line)
    except BaseException as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
        for directory, sidecar in records:
            sidecar.update(_stamp(started), error=error)
            _write_sidecar(directory, sidecar)
        raise


@dataclass(frozen=True)
class _RunPlan:
    """How one :func:`run` call will launch: native binary or container."""

    executable: Optional[str]
    launcher: Optional[_ContainerLaunch]
    prepared: list[str]
    output_path: str
    command: list[str]

    @property
    def binary(self) -> str:
        """What the sidecar records as ``binary``: the executable or the image reference."""
        if self.executable is not None:
            return self.executable
        return self.launcher.reference if self.launcher else ""


def _plan_run(
    args: Sequence[object],
    *,
    binary: Optional[Union[str, os.PathLike]],
    directory: Optional[Union[str, os.PathLike]],
    cwd: Optional[Union[str, os.PathLike]],
    path: Optional[Union[str, os.PathLike]],
    env: Optional[dict],
    gui: bool,
    runtime: str,
    image: Optional[str],
    pull: bool,
) -> _RunPlan:
    """Choose native or container execution for :func:`run` and build the command.

    ``runtime="auto"`` (or the ``PHOENIX_RUNTIME`` default) falls back to the
    container image when no local binary is found; ``"native"`` re-raises
    :class:`BinaryNotFoundError`; ``"docker"`` never looks for a binary.  A GUI
    run in a container is rejected with :class:`ValueError`.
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

    if executable is not None:
        prepared = _prepare_args(args, path, gui=gui)
        return _RunPlan(
            executable=executable,
            launcher=None,
            prepared=prepared,
            output_path=_path_from_args(prepared, cwd),
            command=[executable, *prepared],
        )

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
    return _RunPlan(
        executable=None,
        launcher=launcher,
        prepared=launcher.args,
        output_path=str(launcher.workspace),
        command=launcher.argv,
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
    binary is resolved.  ``--process output type npy`` is always appended and any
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
    plan = _plan_run(
        args,
        binary=binary,
        directory=directory,
        cwd=cwd,
        path=path,
        env=env,
        gui=gui,
        runtime=runtime,
        image=image,
        pull=pull,
    )
    launcher = plan.launcher
    output_path = plan.output_path

    if clean:
        shutil.rmtree(output_path, ignore_errors=True)
        if launcher is not None:
            Path(output_path).mkdir(parents=True, exist_ok=True)

    sidecar = None
    started = 0.0
    if record:
        started = time.monotonic()
        sidecar = _sidecar(plan.prepared, plan.command, plan.binary, cwd, output_path)
        if launcher is not None:
            sidecar.update(runtime="docker", image=launcher.reference, image_digest=launcher.digest)
        else:
            sidecar.update(runtime="native")
        if not gui:
            _write_sidecar(output_path, sidecar)

    returncode, output = _launch_recorded(
        plan.command,
        cwd=cwd,
        quiet=quiet,
        env=env,
        records=[(output_path, sidecar)] if sidecar is not None else [],
        started=started,
    )

    run_path = _gui_run_directory(output_path, output) if gui else output_path

    if sidecar is not None:
        sidecar.update(_stamp(started), returncode=returncode)
        sidecar["path"] = run_path
        _write_sidecar(run_path, sidecar)

    result = Run(
        args=plan.prepared,
        path=run_path,
        command=plan.command,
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

    lines = _batch_spec_lines(prepared_runs)

    root_path = Path(_absolute(root, cwd))
    root_path.mkdir(parents=True, exist_ok=True)
    spec_path = root_path / (name + ".spec.txt")

    skip_indices = _skipped_indices(root_path, name, spec_path, lines) if skip_existing else set()

    spec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if clean:
        for index in range(len(lines)):
            if index not in skip_indices:
                shutil.rmtree(_batch_run_dir(root_path, name, index), ignore_errors=True)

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

    run_paths = [str(_batch_run_dir(root_path, name, index)) for index in range(len(lines))]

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
    nothing_to_run = len(skip_indices) == len(lines)

    if progress:
        _console(
            "pyphoenix: batch %s - %d run(s) -> %s\n"
            % (name, len(lines), root_path)
        )

    if nothing_to_run:
        returncode, output = 0, ""
    else:
        returncode, output = _launch_recorded(
            command,
            cwd=cwd,
            quiet=quiet,
            env=env,
            on_line=_batch_progress(batch_started, progress),
            records=list(zip(run_paths, sidecars)) if sidecars is not None else [],
            started=started,
        )

    if progress:
        if nothing_to_run:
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
        stamp = _stamp(started)
        for index, (run_path, sidecar) in enumerate(zip(run_paths, sidecars)):
            sidecar.update(stamp, batch_returncode=returncode)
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
