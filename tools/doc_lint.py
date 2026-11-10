"""Checks the repository against the documentation standard in okf/conventions/documentation.md.

Two rule families are enforced:

* OKF (`okf/`) - frontmatter, required sections, link targets, log format, and
  the rule that no documentation lives outside the bundle except the READMEs
  that are intentionally human-facing.
* C/C++ - a `@file` block per source file, no plain `//` comments, no manual
  banner comments, no references to plans or prose docs, documented function
  definitions, and no duplicated `@brief` between a header and its source.

Usage:
    python tools/doc_lint.py
    python tools/doc_lint.py --paths okf include/solver
    python tools/doc_lint.py --json
    python tools/doc_lint.py --summary

Exit status is 0 when no error-level finding remains. Warnings are reported but
do not fail the run.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cpp_lex

SOURCE_SUFFIXES = {".hpp", ".h", ".cpp", ".cu", ".cuh", ".c", ".cc", ".mm", ".m"}

THIRD_PARTY = {
    "include/core/half.hpp",
    "include/gui/core/imgui_spectrum.h",
}

ALLOWED_README_DIRS = ("examples/",)

DEFAULT_VOCABULARY = (
    "Architecture",
    "Guide",
    "Reference",
    "Workflow",
    "Example",
    "Benchmark",
    "Convention",
)

BANNED_PATTERNS = (
    (r"\bsubplan\b", "reference to a plan document"),
    (r"\bBRAINSTORM\b", "reference to a brainstorm document"),
    (r"\bwe decided\b", "decision narrative"),
    (r"\bas discussed\b", "conversation reference"),
    (r"\bper the plan\b", "reference to a plan"),
    (r"\bokf/", "code documentation pointing at prose documentation"),
    (r"\bmanual_[a-z]+\.md\b", "reference to a prose manual"),
    (r"\bD-\d+\b", "reference to an internal decision id"),
    (r"\bplan \d+\b", "reference to a plan number"),
)

CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "else",
    "do",
    "sizeof",
    "decltype",
    "alignof",
    "static_assert",
}

DECLARATION_PREFIXES = (
    "namespace",
    "template",
    "using",
    "typedef",
    "class",
    "struct",
    "enum",
    "union",
    "extern",
    "public:",
    "private:",
    "protected:",
    "static_assert",
    "friend",
    "operator",
    "return",
)

OKF_SECTION_ORDER = ("# What", "# How")


@dataclass
class Finding:
    """A single lint finding.

    Attributes:
        level: ``"error"`` or ``"warning"``.
        code: Rule identifier, stable across runs.
        path: File the finding refers to, repo-relative.
        line: 1-based line number, 0 when the whole file applies.
        message: Short human-readable description.
    """

    level: str
    code: str
    path: str
    line: int
    message: str

    def render(self) -> str:
        """Formats the finding for the console.

        Returns:
            One line of text.
        """
        location = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.level.upper():7} {self.code} {location} {self.message}"

    def as_dict(self) -> dict[str, object]:
        """Formats the finding for JSON output.

        Returns:
            Plain dictionary.
        """
        return {
            "level": self.level,
            "code": self.code,
            "path": self.path,
            "line": self.line,
            "message": self.message,
        }


def git(*args: str) -> str:
    """Runs a git command in the current directory.

    Args:
        *args: git arguments.

    Returns:
        Standard output, empty on failure.
    """
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout if result.returncode == 0 else ""


def repo_root() -> Path:
    """Locates the repository root.

    Returns:
        Absolute path of the repository root.
    """
    out = git("rev-parse", "--show-toplevel").strip()
    return Path(out) if out else Path.cwd()


def vocabulary(root: Path) -> set[str]:
    """Reads the allowed OKF concept types from the conventions document.

    The document is the single source of truth; the built-in list is only a
    fallback for a freshly initialised bundle.

    Args:
        root: Repository root.

    Returns:
        Set of accepted `type` values.
    """
    doc = root / "okf" / "conventions" / "documentation.md"
    if not doc.is_file():
        return set(DEFAULT_VOCABULARY)
    text = doc.read_text(encoding="utf-8", errors="replace")
    block = re.search(r"^## Type vocabulary\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not block:
        return set(DEFAULT_VOCABULARY)
    found = re.findall(r"^\s*-\s*`([^`]+)`", block.group(1), re.M)
    return set(found) or set(DEFAULT_VOCABULARY)


def parse_frontmatter(text: str) -> tuple[dict[str, str] | None, int]:
    """Extracts the top-level scalar keys of a YAML frontmatter block.

    Args:
        text: Markdown file contents.

    Returns:
        ``(mapping, end_line)``; mapping is None when there is no frontmatter.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, 0
    data: dict[str, str] = {}
    for index in range(1, len(lines)):
        raw = lines[index]
        if raw.strip() == "---":
            return data, index + 1
        match = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", raw)
        if match:
            data[match.group(1)] = match.group(2).strip().strip('"')
    return None, 0


def body_sections(text: str) -> set[str]:
    """Collects the level-one headings of a concept body.

    Args:
        text: Markdown file contents.

    Returns:
        Set of heading strings, including the leading ``#``.
    """
    return {line.strip() for line in text.splitlines() if line.startswith("# ")}


def bundle_link_targets(text: str) -> list[str]:
    """Collects bundle-absolute markdown link targets.

    Args:
        text: Markdown file contents.

    Returns:
        Targets that start with ``/``, without anchors.
    """
    targets = re.findall(r"\[[^\]]*\]\(([^)\s#]+)", text)
    return [t for t in targets if t.startswith("/")]


def lint_okf(root: Path, vocab: set[str]) -> list[Finding]:
    """Runs the OKF rule family.

    Args:
        root: Repository root.
        vocab: Accepted concept types.

    Returns:
        Findings, in file order.
    """
    findings: list[Finding] = []
    bundle = root / "okf"
    if not bundle.is_dir():
        return [Finding("error", "L000", "okf", 0, "documentation bundle okf/ is missing")]

    for path in sorted(bundle.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        front, front_end = parse_frontmatter(text)
        name = path.name

        if name == "log.md":
            for index, line in enumerate(text.splitlines(), 1):
                if line.startswith("## ") and not re.match(r"^## \d{4}-\d{2}-\d{2}$", line):
                    findings.append(
                        Finding("error", "L007", rel, index, "log heading must be '## YYYY-MM-DD'")
                    )
            continue

        if name == "index.md":
            is_root = path.parent == bundle
            if front is not None and not is_root:
                findings.append(
                    Finding("error", "L002", rel, 1, "index files must not carry frontmatter")
                )
            if front is not None and is_root and "okf_version" not in front:
                findings.append(
                    Finding("error", "L002", rel, 1, "root index frontmatter must declare okf_version")
                )
            for section in ("# ",):
                if not any(line.startswith(section) for line in text.splitlines()):
                    findings.append(Finding("error", "L009", rel, 1, "index file has no headings"))
            continue

        if front is None:
            findings.append(Finding("error", "L001", rel, 1, "concept has no frontmatter"))
            continue
        if not front.get("type"):
            findings.append(Finding("error", "L001", rel, 1, "frontmatter has no 'type'"))
        elif front["type"] not in vocab:
            findings.append(
                Finding(
                    "error",
                    "L004",
                    rel,
                    1,
                    f"unknown type '{front['type']}' (see okf/conventions/documentation.md)",
                )
            )
        for key in ("title", "description"):
            if not front.get(key):
                findings.append(Finding("error", "L003", rel, 1, f"frontmatter has no '{key}'"))

        sections = body_sections(text)
        for required in OKF_SECTION_ORDER:
            if required not in sections:
                findings.append(Finding("error", "L005", rel, 1, f"missing '{required}' section"))

        for target in bundle_link_targets(text):
            resolved = bundle / target.lstrip("/")
            if not resolved.exists():
                findings.append(
                    Finding("warning", "L006", rel, 0, f"link target does not exist: {target}")
                )

    findings.extend(lint_stray_docs(root))
    return findings


def lint_stray_docs(root: Path) -> list[Finding]:
    """Reports documentation files that live outside the bundle.

    Args:
        root: Repository root.

    Returns:
        Findings for every disallowed ``.md`` file.
    """
    findings: list[Finding] = []
    for path in root.rglob("*.md"):
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part.startswith(".") for part in parts[:-1]):
            continue
        if rel.startswith(("okf/", "build/", "node_modules/", "pyphoenix.egg-info/")):
            continue
        if "/node_modules/" in rel:
            continue
        if path.name == "README.md":
            if rel == "README.md" or rel == "pyphoenix/README.md" or rel.startswith(ALLOWED_README_DIRS):
                continue
        findings.append(
            Finding("error", "L008", rel, 0, "documentation outside okf/ (see okf/conventions/documentation.md)")
        )
    return findings


def logical_lines(code_lines: list[str]) -> list[tuple[int, str]]:
    """Joins physical lines into logical C++ statements.

    Args:
        code_lines: Lines with comments already stripped.

    Returns:
        ``(start_line_index, joined_text)`` pairs for lines that begin a
        statement at column zero.
    """
    joined: list[tuple[int, str]] = []
    index = 0
    while index < len(code_lines):
        line = code_lines[index]
        if not line.strip() or line[:1].isspace():
            index += 1
            continue
        buffer = line.rstrip()
        start = index
        depth = buffer.count("(") - buffer.count(")")
        while depth > 0 and index + 1 < len(code_lines):
            index += 1
            buffer += " " + code_lines[index].strip()
            depth += code_lines[index].count("(") - code_lines[index].count(")")
        joined.append((start, buffer.strip()))
        index += 1
    return joined


def looks_like_definition(text: str) -> bool:
    """Decides whether a logical line is an out-of-line function definition.

    Args:
        text: Joined logical line.

    Returns:
        True when the line is a definition whose body starts on a new line.
    """
    if not text.endswith("{"):
        return False
    if "(" not in text or ")" not in text:
        return False
    head = text.split("(", 1)[0].strip()
    first_word = re.split(r"[\s*&<]", head)[0]
    if first_word in CONTROL_KEYWORDS:
        return False
    if text.startswith(DECLARATION_PREFIXES):
        return False
    if re.search(r"=\s*[\[{]", text) or re.search(r"\]\s*\(", text):
        return False
    if "operator" in head and "(" not in head.split("operator", 1)[1]:
        return False
    return True


def definition_name(text: str) -> str:
    """Extracts the declared name from an out-of-line definition.

    Args:
        text: Joined logical line ending in ``{``.

    Returns:
        The qualified name, or an empty string for operators and odd declarators.
    """
    head = text.split("(", 1)[0].strip()
    if "operator" in head:
        match = re.search(r"(operator\s*\S+)$", head)
        return match.group(1) if match else ""
    match = re.search(r"(~?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*$", head)
    return match.group(1) if match else ""


@functools.lru_cache(maxsize=8)
def header_function_names(root: Path) -> frozenset[str]:
    """Collects function basenames declared in ``include/``.

    Args:
        root: Repository root.

    Returns:
        Basenames of every header declaration that looks like a function.
    """
    names: set[str] = set()
    include = root / "include"
    if not include.is_dir():
        return frozenset()
    for path in include.rglob("*"):
        if path.suffix not in {".hpp", ".h", ".cuh"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        stripped = cpp_lex.strip_comments(text)
        for match in re.finditer(r"(~?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*\(", stripped):
            names.add(match.group(1).split("::")[-1])
    return frozenset(names)


def comment_body(comment: cpp_lex.Comment) -> str:
    """Reduces a comment to its text without delimiters or leading asterisks.

    Args:
        comment: Comment occurrence as produced by the lexer.

    Returns:
        Normalised body text.
    """
    body = comment.text
    if comment.kind == "line":
        return body[2:].lstrip("/!<").strip()
    body = re.sub(r"^/\*+!?", "", body)
    body = re.sub(r"\*/$", "", body)
    lines = [re.sub(r"^\s*\*+\s?", "", line) for line in body.splitlines()]
    return "\n".join(lines).strip()


def lint_cpp_file(root: Path, path: Path) -> list[Finding]:
    """Runs the C/C++ rule family for one file.

    Args:
        root: Repository root.
        path: File to lint.

    Returns:
        Findings for that file.
    """
    rel = path.relative_to(root).as_posix()
    if rel in THIRD_PARTY:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    found: list[Finding] = []
    comments = cpp_lex.comments(text)

    doc_blocks = [c for c in comments if c.doxygen]
    file_block = doc_blocks[0] if doc_blocks else None
    if file_block is None or "@file" not in file_block.text or "@brief" not in file_block.text:
        found.append(
            Finding("error", "L101", rel, file_block.line if file_block else 1,
                    "missing @file/@brief documentation block")
        )

    for comment in comments:
        stripped = comment_body(comment)
        if comment.doxygen and rel.startswith(("include/", "source/")):
            if comment.kind == "block" and "\n" not in comment.text.strip():
                found.append(Finding("error", "L107", rel, comment.line, "one-line Doxygen block"))
            if "@par Implementation" in comment.text:
                found.append(Finding("error", "L108", rel, comment.line, "forbidden @par Implementation"))
        if not comment.doxygen:
            if stripped.startswith("clang-format") or stripped.startswith("NOLINT"):
                continue
            found.append(Finding("error", "L102", rel, comment.line, "plain comment"))
            core = re.sub(r"\s", "", stripped)
            if re.fullmatch(r"[-=*#~]{3,}", core or "x"):
                found.append(Finding("error", "L103", rel, comment.line, "manual banner comment"))
        for pattern, reason in BANNED_PATTERNS:
            if re.search(pattern, stripped, re.I):
                found.append(Finding("error", "L104", rel, comment.line, reason))
                break

    code_lines = cpp_lex.strip_comments(text).splitlines()
    original_lines = text.splitlines()
    documented_in_headers = header_function_names(root)
    for start, text_line in logical_lines(code_lines):
        if not looks_like_definition(text_line):
            continue
        name = definition_name(text_line)
        if name and name.split("::")[-1] in documented_in_headers:
            continue
        previous = start - 1
        while previous >= 0 and not original_lines[previous].strip():
            previous -= 1
        previous_text = original_lines[previous].strip() if previous >= 0 else ""
        documented = previous_text.endswith("*/") or previous_text.startswith("///")
        if not documented:
            found.append(
                Finding("error", "L105", rel, start + 1, "file-local function without documentation")
            )
    return found


def brief_texts(text: str) -> list[str]:
    """Extracts every `@brief` body from a file.

    Args:
        text: File contents.

    Returns:
        Brief texts, whitespace-normalised.
    """
    out: list[str] = []
    for match in re.finditer(r"@brief\s+(.*?)(?=\n\s*\*\s*@|\n\s*\*/|\Z)", text, re.S):
        out.append(" ".join(match.group(1).split()))
    return out


def lint_duplicate_briefs(root: Path, files: list[Path]) -> list[Finding]:
    """Reports headers and sources that document the same thing twice.

    Args:
        root: Repository root.
        files: Source files in scope.

    Returns:
        Findings for near-duplicate briefs.
    """
    by_stem: dict[tuple[Path, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in files:
        role = "header" if path.suffix in {".hpp", ".h"} else "source"
        by_stem[(path.parent, path.stem)][role].extend(brief_texts(path.read_text(encoding="utf-8", errors="replace")))

    findings: list[Finding] = []
    for (parent, stem), roles in by_stem.items():
        headers, sources = roles.get("header", []), roles.get("source", [])
        if not headers or not sources:
            continue
        for brief in sources:
            words = set(re.findall(r"\w+", brief.lower()))
            if len(words) < 6:
                continue
            for header_brief in headers:
                other = set(re.findall(r"\w+", header_brief.lower()))
                if not other:
                    continue
                overlap = len(words & other) / len(words | other)
                if overlap > 0.8:
                    findings.append(
                        Finding(
                            "warning",
                            "L106",
                            (parent / f"{stem}.cpp").relative_to(root).as_posix(),
                            0,
                            f"brief duplicates the header: '{brief[:60]}'",
                        )
                    )
                    break
    return findings


def collect_cpp(root: Path, paths: list[str]) -> list[Path]:
    """Expands command-line paths into C/C++ files.

    Args:
        root: Repository root.
        paths: Files or directories, relative to the working directory.

    Returns:
        Sorted file list.
    """
    files: list[Path] = []
    for raw in paths:
        candidate = (Path.cwd() / raw).resolve()
        if candidate.is_dir():
            files.extend(p for p in candidate.rglob("*") if p.suffix in SOURCE_SUFFIXES)
        elif candidate.suffix in SOURCE_SUFFIXES:
            files.append(candidate)
    return sorted({p for p in files if p.is_file()})


def summary(root: Path, files: list[Path]) -> str:
    """Builds a coverage table for the console.

    Args:
        root: Repository root.
        files: Files in scope.

    Returns:
        Rendered table.
    """
    rows: dict[str, Counter] = defaultdict(Counter)
    for path in files:
        rel = path.relative_to(root).as_posix()
        group = rel.split("/")[0] if "/" in rel else "."
        text = path.read_text(encoding="utf-8", errors="replace")
        comments = cpp_lex.comments(text)
        rows[group]["files"] += 1
        rows[group]["lines"] += text.count("\n") + 1
        rows[group]["docblocks"] += sum(1 for c in comments if c.doxygen)
        rows[group]["plain"] += sum(1 for c in comments if not c.doxygen)
        if comments and comments[0].doxygen and "@file" in comments[0].text:
            rows[group]["file_block"] += 1
    header = f"{'group':<14}{'files':>7}{'lines':>8}{'@file':>7}{'doc':>7}{'plain':>8}"
    out = [header, "-" * len(header)]
    for group in sorted(rows):
        row = rows[group]
        out.append(
            f"{group:<14}{row['files']:>7}{row['lines']:>8}{row['file_block']:>7}"
            f"{row['docblocks']:>7}{row['plain']:>8}"
        )
    total = sum(rows.values(), Counter())
    out.append("-" * len(header))
    out.append(
        f"{'total':<14}{total['files']:>7}{total['lines']:>8}{total['file_block']:>7}"
        f"{total['docblocks']:>7}{total['plain']:>8}"
    )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector without the program name.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description="Check the documentation standard.")
    parser.add_argument("--paths", nargs="+", default=["include", "source", "tests"])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--errors-only", action="store_true")
    args = parser.parse_args(argv)

    root = repo_root()
    vocab = vocabulary(root)
    findings = lint_okf(root, vocab)
    cpp_files = collect_cpp(root, args.paths)
    for path in cpp_files:
        findings.extend(lint_cpp_file(root, path))
    findings.extend(lint_duplicate_briefs(root, cpp_files))

    errors = [f for f in findings if f.level == "error"]
    warnings = [f for f in findings if f.level == "warning"]

    if args.json:
        print(
            json.dumps(
                {
                    "errors": len(errors),
                    "warnings": len(warnings),
                    "by_code": dict(Counter(f.code for f in findings)),
                    "findings": [f.as_dict() for f in findings],
                },
                indent=2,
            )
        )
    else:
        shown = errors if args.errors_only else findings
        for finding in sorted(shown, key=lambda f: (f.path, f.line, f.code)):
            print(finding.render())
        if args.summary:
            print()
            print(summary(root, cpp_files))
        print()
        print(f"doc_lint: {len(errors)} error(s), {len(warnings)} warning(s)")
        if errors:
            print("by rule: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(f.code for f in errors).items())))

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
