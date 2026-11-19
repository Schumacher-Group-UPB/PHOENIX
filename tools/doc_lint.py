"""Checks the repository against the documentation standard in okf/conventions/documentation.md.

Two rule families are enforced:

* OKF (`okf/`) - frontmatter, required sections, link targets, log format, and
  the rule that no documentation lives outside the bundle except the READMEs
  that are intentionally human-facing.
* C/C++ - a `@file` block per source file, no plain `//` comments, no manual
  banner comments, no references to plans or prose docs, documented function
  definitions, no duplicated `@brief` between a header and its source, no
  `TODO` placeholders in documentation, `@param`/`@return` tags that match the
  documented signature, and header declarations that carry a Doxygen block.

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
import bisect
import functools
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cpp_lex

SOURCE_SUFFIXES = {".hpp", ".h", ".cpp", ".cu", ".cuh", ".c", ".cc", ".mm", ".m", ".inl"}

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

TODO_PATTERN = re.compile(r"\bTODO\b")

OKF_SECTION_ORDER =("# What", "# How")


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
    comments, masked = cpp_lex.analyze(text)

    doc_blocks = [c for c in comments if c.doxygen]
    file_block = doc_blocks[0] if doc_blocks else None
    if file_block is None or "@file" not in file_block.text or "@brief" not in file_block.text:
        found.append(
            Finding("error", "L101", rel, file_block.line if file_block else 1,
                    "missing @file/@brief documentation block")
        )

    for comment in comments:
        stripped = comment_body(comment)
        if comment.doxygen:
            for offset, comment_line in enumerate(comment.text.splitlines()):
                if TODO_PATTERN.search(comment_line):
                    found.append(Finding("error", "L109", rel, comment.line + offset, "TODO placeholder in documentation"))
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
    found.extend(lint_declarations(rel, text, comments, masked))
    return found


_DELIMITERS = re.compile(r"[;{}()\[\]]")
_NON_SPACE = re.compile(r"\S")
_BRACES = re.compile(r"[{}]")
_ACCESS = re.compile(r"(?:public|private|protected)\s*:(?!:)")
_PREPROCESSOR = re.compile(r"^[ \t]*#(?:\\\r?\n|[^\n])*", re.M)
_CPP_TOKEN = re.compile(r"::|->|\.\.\.|[A-Za-z_]\w*|\d[\w.]*|\S")
_MACRO_NAME = re.compile(r"[A-Z][A-Z0-9_]+")
_DOC_PARAM = re.compile(r"[@\\]param(?:\[[^\]\n]*\])?[ \t]+([A-Za-z_]\w*)")
_DOC_RETURN = re.compile(r"[@\\]returns?\b")

ATTRIBUTE_WORDS = {"__attribute__", "__declspec", "alignas"}
GROUP_KEYWORDS = {"decltype", "noexcept", "sizeof", "alignof", "typeof", "__typeof__", "requires"}
NON_DECLARATIONS = {"typedef", "using", "static_assert", "namespace", "return", "delete", "new", "goto"}
BUILTIN_TYPES = {
    "void", "bool", "char", "short", "int", "long", "float", "double", "signed", "unsigned",
    "wchar_t", "char8_t", "char16_t", "char32_t", "auto",
}
QUALIFIER_WORDS = {"const", "volatile", "struct", "class", "enum", "union", "typename", "register"}
SPECIFIER_WORDS = {
    "static", "inline", "constexpr", "consteval", "constinit", "virtual", "explicit",
    "friend", "extern", "thread_local", '"',
}
TAIL_WORDS = {"const", "volatile", "override", "final", "mutable", "&", "try"}


@dataclass
class Signature:
    """A parsed function signature.

    Attributes:
        name: Last name component, e.g. ``"foo"``, ``"~Foo"`` or ``"operator()"``.
        qualified: True when the name carries a ``Class::`` style qualifier.
        params: One ``(name, variadic)`` pair per parameter, ``name`` being None
            for an unnamed parameter; None when the list could not be parsed.
        returns_void: True when the declared return type is exactly ``void``.
        ctor_or_dtor: True when no return type is declared and the name is not a
            conversion operator.
        defaulted: True for ``= default`` and ``= delete``.
        init_list: True when a constructor initialiser list follows the parameters.
        friend: True for ``friend`` declarations.
        has_prefix: True when anything but specifiers precedes the name.
    """

    name: str
    qualified: bool
    params: list[tuple[str | None, bool]] | None
    returns_void: bool
    ctor_or_dtor: bool
    defaulted: bool
    init_list: bool
    friend: bool
    has_prefix: bool


@dataclass
class Declaration:
    """A declaration or definition found at namespace or class scope.

    Attributes:
        kind: ``"function"``, ``"class"`` or ``"enum"``.
        start: Offset of the first character of the declaration.
        end: Offset just past the declaration (``;`` or closing brace).
        scope: ``"namespace"`` or ``"class"``.
        name: Declared name, empty when anonymous.
        sig: Parsed signature for functions.
    """

    kind: str
    start: int
    end: int
    scope: str
    name: str = ""
    sig: Signature | None = None


def _tokenize(text: str) -> list[str]:
    """Splits masked C++ text into coarse tokens.

    Args:
        text: Code without comments or literal contents.

    Returns:
        Identifiers, numbers, ``::``, ``->``, ``...`` and single punctuation characters.
    """
    return _CPP_TOKEN.findall(text)


def _group_end(toks: list[str], index: int) -> int:
    """Finds the closer matching the bracket at *index*.

    Args:
        toks: Token list.
        index: Position of ``(``, ``[`` or ``{``.

    Returns:
        Position of the matching closer, -1 when unbalanced.
    """
    pairs = {"(": ")", "[": "]", "{": "}"}
    depth = 0
    for position in range(index, len(toks)):
        token = toks[position]
        if token in pairs:
            depth += 1
        elif token in pairs.values():
            depth -= 1
            if depth == 0:
                return position
    return -1


def _angle_end(toks: list[str], index: int) -> int:
    """Finds the ``>`` matching the ``<`` at *index*, ignoring parenthesised text.

    Args:
        toks: Token list.
        index: Position of ``<``.

    Returns:
        Position of the matching ``>``, -1 when unbalanced.
    """
    depth = 0
    position = index
    while position < len(toks):
        token = toks[position]
        if token == "(":
            end = _group_end(toks, position)
            if end < 0:
                return -1
            position = end
        elif token == "<":
            depth += 1
        elif token == ">":
            depth -= 1
            if depth == 0:
                return position
        position += 1
    return -1


def _strip_attributes(toks: list[str]) -> list[str]:
    """Removes ``[[...]]``, ``__attribute__(...)``, ``__declspec(...)`` and ``alignas(...)``.

    Args:
        toks: Token list.

    Returns:
        Tokens without attribute groups.
    """
    out: list[str] = []
    position = 0
    while position < len(toks):
        token = toks[position]
        if token == "[" and toks[position + 1 : position + 2] == ["["]:
            end = _group_end(toks, position)
            position = len(toks) if end < 0 else end + 1
            continue
        if token in ATTRIBUTE_WORDS and toks[position + 1 : position + 2] == ["("]:
            end = _group_end(toks, position + 1)
            position = len(toks) if end < 0 else end + 1
            continue
        out.append(token)
        position += 1
    return out


def _strip_template_header(toks: list[str]) -> list[str]:
    """Removes leading ``template <...>`` headers.

    Args:
        toks: Token list.

    Returns:
        Tokens after the headers; empty when a header is unbalanced.
    """
    while toks[:2] == ["template", "<"]:
        end = _angle_end(toks, 1)
        if end < 0:
            return []
        toks = toks[end + 1 :]
    return toks


def _split_parameters(toks: list[str]) -> list[list[str]] | None:
    """Splits a parameter list at top-level commas.

    Args:
        toks: Tokens between the parentheses.

    Returns:
        One token list per parameter; None when brackets or angles are unbalanced.
    """
    parts: list[list[str]] = []
    current: list[str] = []
    depth = 0
    angle = 0
    for index, token in enumerate(toks):
        if token in ("(", "[", "{"):
            depth += 1
        elif token in (")", "]", "}"):
            depth -= 1
        elif depth == 0 and token == "<" and index and (toks[index - 1].isidentifier() or toks[index - 1] == "::"):
            angle += 1
        elif depth == 0 and token == ">" and angle > 0:
            angle -= 1
        elif depth == 0 and angle == 0 and token == ",":
            parts.append(current)
            current = []
            continue
        current.append(token)
    if depth or angle:
        return None
    if current or parts:
        parts.append(current)
    return parts


def _parameter_name(toks: list[str]) -> tuple[str | None, bool]:
    """Extracts the declared name of one parameter.

    Args:
        toks: Tokens of the parameter, default argument included.

    Returns:
        ``(name, variadic)``; name is None for an unnamed or unrecognisable parameter.
    """
    toks = _strip_attributes(toks)
    depth = 0
    angle = 0
    for index, token in enumerate(toks):
        if token in ("(", "[", "{"):
            depth += 1
        elif token in (")", "]", "}"):
            depth -= 1
        elif depth == 0 and token == "<" and index and (toks[index - 1].isidentifier() or toks[index - 1] == "::"):
            angle += 1
        elif depth == 0 and token == ">" and angle > 0:
            angle -= 1
        elif depth == 0 and angle == 0 and token == "=":
            toks = toks[:index]
            break
    variadic = "..." in toks
    if not toks or toks == ["void"] or toks == ["..."]:
        return None, variadic

    for index, token in enumerate(toks):
        if token != "(":
            continue
        end = _group_end(toks, index)
        if end < 0 or end + 1 >= len(toks) or toks[end + 1] not in ("(", "["):
            continue
        inner = toks[index + 1 : end]
        if any(mark in inner for mark in ("*", "&", "^")):
            names = [t for t in inner if t.isidentifier() and t not in QUALIFIER_WORDS]
            return (names[-1] if names else None), variadic

    while toks and toks[-1] == "]":
        start = len(toks) - 1
        while start >= 0 and toks[start] != "[":
            start -= 1
        if start < 0:
            return None, variadic
        toks = toks[:start]
    while toks and (toks[-1] in ("&", "*", "const", "volatile") or toks[-1] == "..."):
        if toks[-1] == "...":
            return None, variadic
        toks = toks[:-1]
    if not toks or not toks[-1].isidentifier() or toks[-1] in BUILTIN_TYPES or toks[-1] in QUALIFIER_WORDS:
        return None, variadic
    if len(toks) >= 2 and toks[-2] == "::":
        return None, variadic
    significant = [t for t in toks if t not in QUALIFIER_WORDS and t not in ("&", "*")]
    if len(significant) < 2:
        return None, variadic
    return toks[-1], variadic


def _parse_tail(tail: list[str]) -> tuple[bool, bool, bool, list[str]]:
    """Validates the tokens that follow a parameter list.

    Args:
        tail: Tokens after the closing parenthesis.

    Returns:
        ``(ok, defaulted, init_list, trailing_return)``; ``ok`` is False when the
        tail contains something that is not a function qualifier.
    """
    position = 0
    defaulted = False
    while position < len(tail):
        token = tail[position]
        if token in TAIL_WORDS:
            position += 1
        elif token in ("noexcept", "throw"):
            position += 1
            if tail[position : position + 1] == ["("]:
                end = _group_end(tail, position)
                if end < 0:
                    return False, False, False, []
                position = end + 1
        elif token == "=":
            following = tail[position + 1 : position + 2]
            if following not in (["default"], ["delete"], ["0"]):
                return False, False, False, []
            defaulted = defaulted or following != ["0"]
            position += 2
        elif token == "->":
            return True, defaulted, False, tail[position + 1 :]
        elif token == ":":
            return True, defaulted, True, []
        elif token == "requires":
            return True, defaulted, False, []
        else:
            return False, False, False, []
    return True, defaulted, False, []


def parse_signature(header: str, class_name: str = "") -> Signature | None:
    """Parses the text of a function declaration up to its body or semicolon.

    Args:
        header: Masked declaration text without the body.
        class_name: Name of the enclosing class, so that an all-capitals
            constructor is not mistaken for a macro invocation.

    Returns:
        The signature, or None when the text is not confidently a function
        (variable, macro invocation, function-pointer declarator, ...).
    """
    toks = _strip_template_header(_strip_attributes(_tokenize(header)))
    if not toks or toks[0] in NON_DECLARATIONS:
        return None

    angle = 0
    position = 0
    open_index = -1
    name_index = -1
    name = ""
    while position < len(toks):
        token = toks[position]
        if token == "operator" and angle == 0:
            end = position + 1
            if toks[end : end + 2] == ["(", ")"]:
                end += 2
            else:
                while end < len(toks) and toks[end] != "(":
                    end += 1
            if end >= len(toks) or toks[end] != "(":
                return None
            name_index, open_index = position, end
            name = "".join(toks[position:end])
            break
        if token == "<" and position and (toks[position - 1].isidentifier() or toks[position - 1] == "::"):
            angle += 1
        elif token == ">" and angle > 0:
            angle -= 1
        elif token == "=" and angle == 0:
            return None
        elif token in ("{", "}", ";"):
            return None
        elif token == "(":
            if angle > 0 or toks[position - 1 : position] and toks[position - 1] in GROUP_KEYWORDS:
                end = _group_end(toks, position)
                if end < 0:
                    return None
                position = end
            else:
                open_index = position
                break
        position += 1
    if open_index <= 0:
        return None

    if not name:
        previous = open_index - 1
        if toks[previous] == ">":
            depth = 0
            while previous >= 0:
                if toks[previous] == ">":
                    depth += 1
                elif toks[previous] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                previous -= 1
            previous -= 1
        if previous < 0 or not toks[previous].isidentifier():
            return None
        if toks[previous] in BUILTIN_TYPES or toks[previous] in GROUP_KEYWORDS:
            return None
        name_index = previous
        name = toks[previous]
        if _MACRO_NAME.fullmatch(name) and name != class_name:
            return None

    start = name_index
    if start > 0 and toks[start - 1] == "~":
        start -= 1
        name = "~" + name
    qualified = False
    while start > 0 and toks[start - 1] == "::":
        qualified = True
        start -= 1
        if start > 0 and toks[start - 1] == ">":
            depth = 0
            back = start - 1
            while back >= 0:
                if toks[back] == ">":
                    depth += 1
                elif toks[back] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                back -= 1
            start = back
        if start > 0 and toks[start - 1].isidentifier():
            start -= 1
    prefix = toks[:start]

    close_index = _group_end(toks, open_index)
    if close_index < 0:
        return None
    ok, defaulted, init_list, trailing = _parse_tail(toks[close_index + 1 :])
    if not ok:
        return None

    parts = _split_parameters(toks[open_index + 1 : close_index])
    params = None if parts is None else [_parameter_name(part) for part in parts]

    cleaned = [
        t for t in prefix
        if t not in SPECIFIER_WORDS and not t.startswith("__") and not re.fullmatch(r"(?:PHX|PHOENIX)_[A-Z0-9_]+", t)
    ]
    returns_void = (
        trailing == ["void"]
        if trailing
        else cleaned[-1:] == ["void"] and cleaned[-2:-1] not in (["::"], ["<"], [","])
    )
    return Signature(
        name=name,
        qualified=qualified,
        params=params,
        returns_void=returns_void,
        ctor_or_dtor=name.startswith("~") or (not cleaned and not trailing and not name.startswith("operator")),
        defaulted=defaulted,
        init_list=init_list,
        friend="friend" in prefix,
        has_prefix=bool(cleaned),
    )


def _class_name(toks: list[str]) -> str:
    """Extracts the name from the tokens of a class-like head.

    Args:
        toks: Tokens starting at ``class``, ``struct``, ``union`` or ``enum``.

    Returns:
        The declared name, empty when anonymous.
    """
    names: list[str] = []
    for token in toks[1:]:
        if token in (":", "{"):
            break
        if token.isidentifier() and token not in ("final", "class", "struct"):
            names.append(token)
    if not names:
        return ""
    return names[-1] if len(names) == 1 or not _MACRO_NAME.fullmatch(names[-1]) else names[0]


def _match_brace(code: str, index: int, end: int) -> int:
    """Finds the end of a brace group.

    Args:
        code: Masked source.
        index: Offset of ``{``.
        end: Search limit.

    Returns:
        Offset just past the matching ``}``, *end* when unbalanced.
    """
    depth = 0
    for match in _BRACES.finditer(code, index, end):
        depth += 1 if match.group() == "{" else -1
        if depth == 0:
            return match.end()
    return end


def _walk_declarations(code: str, pos: int, end: int, scope: str, out: list[Declaration], class_name: str = "") -> None:
    """Collects declarations of one namespace or class body, skipping function bodies.

    Args:
        code: Masked source (comments, literals and preprocessor lines blanked).
        pos: Offset where the body starts.
        end: Offset where the body ends.
        scope: ``"namespace"`` or ``"class"``.
        out: Receives the declarations in source order.
        class_name: Name of the enclosing class, empty at namespace scope.
    """
    cursor = pos
    while True:
        first = _NON_SPACE.search(code, cursor, end)
        if first is None:
            return
        cursor = first.start()
        access = _ACCESS.match(code, cursor)
        if access:
            cursor = access.end()
            continue
        if code[cursor] in ";}":
            cursor += 1
            continue
        start = scan = cursor
        depth = 0
        while True:
            delimiter = _DELIMITERS.search(code, scan, end)
            if delimiter is None:
                return
            char, offset = delimiter.group(), delimiter.start()
            scan = offset + 1
            if char in "([":
                depth += 1
                continue
            if char in ")]":
                depth -= 1
                continue
            if depth > 0:
                continue
            header = code[start:offset]
            if char == "}":
                cursor = offset + 1
                break
            if char == ";":
                _record_statement(header, start, offset + 1, scope, out, class_name)
                cursor = offset + 1
                break
            close = _match_brace(code, offset, end)
            toks = _strip_template_header(_strip_attributes(_tokenize(header)))
            while len(toks) > 1 and _MACRO_NAME.fullmatch(toks[0]) and toks[1] != "(":
                toks = toks[1:]
            keyword = toks[0] if toks else ""
            plain = "(" not in toks and "=" not in toks
            if keyword == "namespace" or (keyword == "extern" and toks[1:2] == ['"']):
                _walk_declarations(code, offset + 1, close - 1, "namespace", out)
                cursor = close
                break
            if keyword in ("class", "struct", "union") and plain:
                out.append(Declaration("class", start, close, scope, _class_name(toks)))
                _walk_declarations(code, offset + 1, close - 1, "class", out, _class_name(toks))
                semicolon = code.find(";", close, end)
                cursor = end if semicolon < 0 else semicolon + 1
                break
            if keyword == "enum" and plain:
                out.append(Declaration("enum", start, close, scope, _class_name(toks)))
                semicolon = code.find(";", close, end)
                cursor = end if semicolon < 0 else semicolon + 1
                break
            sig = parse_signature(header, class_name)
            if sig is not None:
                before = code[:offset].rstrip()[-1:]
                if sig.init_list and (before.isalnum() or before in ("_", ">")):
                    scan = close
                    continue
                out.append(Declaration("function", start, close, scope, sig.name, sig))
                cursor = close
                break
            scan = close


def _record_statement(header: str, start: int, end: int, scope: str, out: list[Declaration], class_name: str) -> None:
    """Classifies a semicolon-terminated statement and records it when it declares a function.

    Args:
        header: Masked statement text without the semicolon.
        start: Offset of the statement.
        end: Offset just past the semicolon.
        scope: ``"namespace"`` or ``"class"``.
        out: Receives the declaration.
        class_name: Name of the enclosing class, empty at namespace scope.
    """
    sig = parse_signature(header, class_name)
    if sig is not None:
        out.append(Declaration("function", start, end, scope, sig.name, sig))


def _leading_doc(comments: list[cpp_lex.Comment], ends: list[int], text: str, start: int) -> tuple[str, int] | None:
    """Finds the Doxygen block that directly precedes a declaration.

    Args:
        comments: File comments in source order.
        ends: ``end`` offsets of *comments*.
        text: File contents.
        start: Offset of the declaration.

    Returns:
        ``(doc_text, first_line)``, or None when no block precedes the declaration.
    """
    index = bisect.bisect_right(ends, start) - 1
    if index < 0:
        return None
    last = comments[index]
    if text[last.end : start].strip() or not last.doxygen or "@file" in last.text or last.text.startswith(("///<", "//!<")):
        return None
    first = index
    if last.kind == "line":
        while first > 0:
            before = comments[first - 1]
            if before.kind != "line" or not before.doxygen or before.text.startswith(("///<", "//!<")):
                break
            gap = text[before.end : comments[first].start]
            if gap.strip() or gap.count("\n") > 1:
                break
            first -= 1
    return "\n".join(c.text for c in comments[first : index + 1]), comments[first].line


def _doc_after_template(
    comments: list[cpp_lex.Comment], starts: list[int], code: str, decl: Declaration
) -> tuple[str, int] | None:
    """Finds a Doxygen block written between a ``template <...>`` header and its declaration.

    Args:
        comments: File comments in source order.
        starts: ``start`` offsets of *comments*.
        code: Masked source.
        decl: The declaration.

    Returns:
        ``(doc_text, line)``, or None when the declaration does not start with a
        template header followed directly by a Doxygen block.
    """
    index = bisect.bisect_left(starts, decl.start)
    if index >= len(comments):
        return None
    comment = comments[index]
    if not comment.doxygen or comment.end > decl.end:
        return None
    head = _tokenize(code[decl.start : comment.start])
    if head[:1] == ["template"] and not _strip_template_header(head):
        return comment.text, comment.line
    return None


def _has_trailing_doc(comments: list[cpp_lex.Comment], starts: list[int], text: str, end: int) -> bool:
    """Tells whether a ``///<`` style comment follows a declaration on the same line.

    Args:
        comments: File comments in source order.
        starts: ``start`` offsets of *comments*.
        text: File contents.
        end: Offset just past the declaration.

    Returns:
        True when a trailing Doxygen member comment is present.
    """
    index = bisect.bisect_left(starts, end)
    if index >= len(comments):
        return False
    comment = comments[index]
    gap = text[end : comment.start]
    return comment.doxygen and comment.text.startswith(("///<", "//!<", "/**<", "/*!<")) and "\n" not in gap and not gap.strip()


def lint_declarations(
    rel: str, text: str, comments: list[cpp_lex.Comment], masked: str
) -> list[Finding]:
    """Runs the declaration-level rules L110, L111 and L112 for one file.

    L110 compares the ``@param`` names of a function's block with its
    signature, L111 rejects ``@return`` on ``void`` functions, constructors and
    destructors, and L112 reports declarations in ``include/`` without any block.

    Args:
        rel: Repo-relative path of the file.
        text: File contents.
        comments: Comments of the file in source order.
        masked: Code-only mask of the file, as produced by ``cpp_lex.analyze``.

    Returns:
        Findings for the file.
    """
    code = _PREPROCESSOR.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), masked)
    declarations: list[Declaration] = []
    _walk_declarations(code, 0, len(code), "namespace", declarations)

    ends = [c.end for c in comments]
    starts = [c.start for c in comments]
    newlines = [m.start() for m in re.finditer("\n", text)]
    check_headers = rel.startswith("include/") and not rel.endswith(".inl")
    found: list[Finding] = []

    for decl in declarations:
        decl_line = bisect.bisect_left(newlines, decl.start) + 1
        doc = _leading_doc(comments, ends, text, decl.start) or _doc_after_template(comments, starts, code, decl)
        sig = decl.sig

        if doc is None:
            if not check_headers:
                continue
            documented = _has_trailing_doc(comments, starts, text, decl.end)
            if decl.kind == "function":
                assert sig is not None
                skip = (
                    sig.defaulted
                    or sig.qualified
                    or sig.friend
                    or (decl.scope == "namespace" and not sig.has_prefix and not sig.name.startswith("~"))
                )
            else:
                skip = not decl.name
            if not skip and not documented:
                found.append(Finding("warning", "L112", rel, decl_line, f"{decl.kind} '{decl.name}' has no Doxygen block"))
            continue

        if decl.kind != "function" or sig is None:
            continue
        doc_text, doc_line = doc
        if "@file" in doc_text:
            continue

        returns = list(_DOC_RETURN.finditer(doc_text))
        for match in returns:
            if sig.returns_void or sig.ctor_or_dtor:
                what = "a constructor or destructor" if sig.ctor_or_dtor else "a function returning void"
                line = doc_line + doc_text.count("\n", 0, match.start())
                found.append(Finding("error", "L111", rel, line, f"@return on {what}: {sig.name}"))
        if (
            not returns
            and sig.has_prefix
            and not sig.returns_void
            and not sig.ctor_or_dtor
            and not sig.defaulted
            and not re.search(r"[@\\](?:copydoc|overload|inheritdoc)\b", doc_text)
        ):
            found.append(Finding("warning", "L111", rel, decl_line, f"{sig.name} returns a value but has no @return"))

        if sig.params is None:
            continue
        signature_names = {name for name, _ in sig.params if name}
        documented_names = set()
        for match in _DOC_PARAM.finditer(doc_text):
            name = match.group(1)
            documented_names.add(name)
            if name not in signature_names:
                line = doc_line + doc_text.count("\n", 0, match.start())
                shown = ", ".join(sorted(signature_names)) or "no parameters"
                found.append(Finding("error", "L110", rel, line, f"@param '{name}' does not match a parameter of {sig.name} ({shown})"))
        if re.search(r"[@\\](?:copydoc|copybrief|overload|inheritdoc)\b", doc_text):
            continue
        for name, variadic in sig.params:
            if name and not variadic and name not in documented_names:
                found.append(Finding("warning", "L110", rel, decl_line, f"parameter '{name}' of {sig.name} has no @param"))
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
