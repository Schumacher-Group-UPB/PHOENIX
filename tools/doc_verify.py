"""Verifies that documentation edits did not change any code.

A comment-only refactor is safe exactly when the token stream is unchanged. This
tool compares every modified C/C++ file against a git revision after stripping
comments, and additionally rejects whole-file line-ending flips that would
otherwise hide behind an equal token stream.

Usage:
    python tools/doc_verify.py include source tests
    python tools/doc_verify.py --base HEAD~1 source/analysis
    python tools/doc_verify.py --json include

Exit status is 0 when every modified file is comment-equivalent to the base
revision, 1 otherwise.
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path

import cpp_lex

SOURCE_SUFFIXES = {".hpp", ".h", ".cpp", ".cu", ".cuh", ".c", ".cc", ".mm", ".m"}


def _git(*args: str, cwd: Path) -> str:
    """Runs a git command and returns its standard output.

    Args:
        *args: git arguments.
        cwd: Directory to run in.

    Returns:
        Decoded standard output, empty when the command fails.
    """
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout if result.returncode == 0 else ""


def _repo_root(start: Path) -> Path:
    """Finds the repository root containing *start*.

    Args:
        start: Any path inside the repository.

    Returns:
        Absolute repository root.
    """
    out = _git("rev-parse", "--show-toplevel", cwd=start).strip()
    if not out:
        raise SystemExit("doc_verify: not inside a git repository")
    return Path(out)


def _expand(paths: list[str], root: Path) -> list[Path]:
    """Expands the command-line paths into C/C++ source files.

    Args:
        paths: Files or directories given on the command line.
        root: Repository root.

    Returns:
        Sorted, de-duplicated files.
    """
    files: list[Path] = []
    for raw in paths:
        path = Path(raw).resolve()
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if p.suffix in SOURCE_SUFFIXES)
        elif path.suffix in SOURCE_SUFFIXES:
            files.append(path)
    return sorted({p for p in files if p.is_file()})


def _describe_mismatch(original: str, current: str, limit: int = 3) -> list[str]:
    """Explains where two token streams diverge.

    Args:
        original: Tokenised base revision.
        current: Tokenised working copy.
        limit: Maximum number of divergences to report.

    Returns:
        Human-readable lines, empty when the streams are equal.
    """
    lines: list[str] = []
    left = [f"{k}:{v}" for k, v in _pairs(original)]
    right = [f"{k}:{v}" for k, v in _pairs(current)]
    matcher = difflib.SequenceMatcher(a=left, b=right, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        lines.append(f"    - {left[i1:i2][:6]}")
        lines.append(f"    + {right[j1:j2][:6]}")
        if len(lines) >= limit * 2:
            break
    return lines


def _pairs(stream):
    """Normalises a token stream for comparison.

    Args:
        stream: Either raw source text or a token list.

    Returns:
        Iterable of ``(kind, value)`` pairs.
    """
    return cpp_lex.tokens(stream) if isinstance(stream, str) else stream


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector without the program name.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description="Verify documentation edits changed no code.")
    parser.add_argument("paths", nargs="+", help="Files or directories to verify")
    parser.add_argument("--base", default="HEAD", help="Git revision to compare against")
    parser.add_argument("--json", action="store_true", help="Emit a machine-readable summary")
    args = parser.parse_args(argv)

    root = _repo_root(Path.cwd())
    targets = _expand(args.paths, root)
    if not targets:
        print("doc_verify: no C/C++ files matched")
        return 1

    rel_all = [p.relative_to(root).as_posix() for p in targets]
    changed = set(_git("diff", "--name-only", args.base, "--", *rel_all, cwd=root).split("\n"))
    untracked = set(_git("ls-files", "--others", "--exclude-standard", "--", *rel_all, cwd=root).split("\n"))
    modified = [p for p in targets if p.relative_to(root).as_posix() in changed]

    failures: list[dict[str, object]] = []
    untracked_hits: list[str] = []
    for path in modified:
        rel = path.relative_to(root).as_posix()
        original = _git("show", f"{args.base}:{rel}", cwd=root)
        if not original:
            continue
        current = path.read_text(encoding="utf-8", errors="replace")
        original_tokens = cpp_lex.tokens(original)
        current_tokens = cpp_lex.tokens(current)
        problems: list[str] = []
        if original_tokens != current_tokens:
            problems.append("token stream differs (code changed)")
        if cpp_lex.line_ending_style(original) != cpp_lex.line_ending_style(current):
            problems.append(
                f"line endings changed "
                f"({cpp_lex.line_ending_style(original)} -> {cpp_lex.line_ending_style(current)})"
            )
        if problems:
            failures.append({"file": rel, "problems": problems, "streams": (original, current_tokens)})

    for path in targets:
        rel = path.relative_to(root).as_posix()
        if rel in untracked:
            untracked_hits.append(rel)

    if args.json:
        print(
            json.dumps(
                {
                    "base": args.base,
                    "files": len(targets),
                    "modified": len(modified),
                    "failures": [{"file": f["file"], "problems": f["problems"]} for f in failures],
                    "untracked": untracked_hits,
                },
                indent=2,
            )
        )
    else:
        for failure in failures:
            print(f"FAIL {failure['file']}")
            for problem in failure["problems"]:
                print(f"    {problem}")
            for line in _describe_mismatch(*failure["streams"]):
                print(line)
        if untracked_hits:
            print(f"note: {len(untracked_hits)} untracked source file(s) cannot be verified against {args.base}")
            for rel in untracked_hits[:10]:
                print(f"    {rel}")
        status = "ok" if not failures else f"{len(failures)} file(s) changed code"
        print(f"doc_verify: {len(modified)} modified / {len(targets)} total files, {status}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
