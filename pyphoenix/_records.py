"""Launch records: what :func:`pyphoenix.run` and :func:`pyphoenix.run_batch` return.

:class:`Run` and :class:`Batch` only say what was started and where it wrote;
:class:`PhoenixError` is raised by their ``check()`` methods.  They are
re-exported by :mod:`pyphoenix.runner`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


class PhoenixError(RuntimeError):
    """A PHOENIX process returned a non-zero exit code."""

    def __init__(self, run: "Run"):
        self.run = run
        tail = "\n".join((run.stdout or "").strip().splitlines()[-20:])
        super().__init__(
            "PHOENIX failed with exit code %s%s"
            % (run.returncode, ("\n" + tail) if tail else "")
        )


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
        """True when the process exited with code 0."""
        return self.returncode == 0

    def check(self) -> "Run":
        """Return ``self``, or raise :class:`PhoenixError` on a non-zero exit code."""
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
        """True when the process exited with code 0."""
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
        """Return ``self``, or raise :class:`PhoenixError` (with the output tail) on a non-zero exit code."""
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
