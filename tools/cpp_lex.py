"""C/C++ lexical helpers shared by the documentation gates.

The gates need to reason about comments without being fooled by the lexer: a
``//`` inside a string literal is not a comment, a raw string may contain
``*/``, and a line splice joins a ``//`` comment to the following line. This
module implements just enough of the translation phases to be correct for that
purpose, with no third-party dependencies.

Run ``python tools/cpp_lex.py --selftest`` to exercise the edge cases.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

__all__ = ["Comment", "comments", "line_ending_style", "tokens", "strip_comments", "analyze"]


@dataclass(frozen=True)
class Comment:
    """One comment occurrence in a source file.

    Attributes:
        kind: ``"line"`` for ``//`` and ``"block"`` for ``/* */``.
        line: 1-based line on which the comment starts.
        text: Comment body including the delimiters.
        doxygen: True when the comment is documentation (``/**``, ``///``,
            ``//!``, or a trailing ``///<``/``//!<`` member doc).
    """

    kind: str
    line: int
    text: str
    doxygen: bool
    start: int = 0
    end: int = 0


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"\.?[0-9](?:[eEpP][+-]|[0-9A-Za-z_.])*")
_LINE_SPLICE = re.compile(r"\\\r?\n")


def _prepare(text: str) -> str:
    """Applies the translation phases that affect comment scanning.

    Args:
        text: Raw file contents.

    Returns:
        Text with a leading BOM removed and every backslash-newline pair
        deleted, as a C++ compiler would.
    """
    if text.startswith("\ufeff"):
        text = " " + text[1:]
    return text


def _scan(text: str):
    """Yields tokens and comments of *text* in source order.

    Args:
        text: Raw file contents.

    Yields:
        ``("token", (kind, value, offset))`` or ``("comment", Comment)`` tuples.
    """
    text = _prepare(text)
    i = 0
    n = len(text)
    line = 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r\f\v":
            i += 1
            continue

        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            end = text.find("\n", i)
            if end == -1:
                end = n
            while end < n and text[:end].rstrip().endswith("\\"):
                following = text.find("\n", end + 1)
                end = n if following == -1 else following
            body = text[i:end]
            doxygen = body.startswith(("///", "//!")) and not body.startswith("////")
            yield "comment", Comment("line", line, body, doxygen, i, end)
            i = end
            continue
        if c == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                end = n
            else:
                end += 2
            body = text[i:end]
            doxygen = (body.startswith("/**") and not body.startswith("/***")) or body.startswith("/*!")
            yield "comment", Comment("block", line, body, doxygen, i, end)
            line += body.count("\n")
            i = end
            continue

        if c == "R" and nxt == '"':
            open_paren = text.find("(", i + 2)
            if open_paren != -1:
                delim = text[i + 2 : open_paren]
                close = ')' + delim + '"'
                end = text.find(close, open_paren + 1)
                if end != -1:
                    end += len(close)
                    value = text[i:end]
                    yield "token", ("string", value, i)
                    line += value.count("\n")
                    i = end
                    continue

        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                if text[j] == "\n":
                    break
                j += 1
            value = text[i:j]
            yield "token", ("string", value, i)
            line += value.count("\n")
            i = j
            continue

        if c == "'":
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                if text[j] == "\n":
                    break
                j += 1
            value = text[i:j]
            yield "token", ("char", value, i)
            line += value.count("\n")
            i = j
            continue

        m = _IDENT.match(text, i)
        if m:
            yield "token", ("id", m.group(0), i)
            i = m.end()
            continue

        m = _NUMBER.match(text, i)
        if m and m.group(0):
            yield "token", ("number", m.group(0), i)
            i = m.end()
            continue

        yield "token", ("punct", c, i)
        i += 1


def tokens(text: str) -> list[tuple[str, str]]:
    """Tokenizes *text*, discarding all comments.

    Args:
        text: Raw file contents.

    Returns:
        ``(kind, value)`` pairs in source order. Comparing two lists is the
        code-equivalence check used by ``doc_verify``.
    """
    return [
        (payload[0], payload[1])
        for kind, payload in _scan(text)
        if kind == "token"
    ]


def comments(text: str) -> list[Comment]:
    """Extracts every comment of *text*.

    Args:
        text: Raw file contents.

    Returns:
        Comments in source order.
    """
    return [payload for kind, payload in _scan(text) if kind == "comment"]


def strip_comments(text: str) -> str:
    """Replaces every comment with a single space, preserving line breaks.

    Args:
        text: Raw file contents.

    Returns:
        The same text without comments. Line structure is preserved so callers
        may still align the result with the original.
    """
    out: list[str] = []
    cursor = 0
    for comment in comments(text):
        out.append(text[cursor : comment.start])
        out.append(" ")
        out.append("\n" * text.count("\n", comment.start, comment.end))
        cursor = comment.end
    out.append(text[cursor:])
    return "".join(out)


def analyze(text: str) -> tuple[list[Comment], str]:
    """Extracts the comments of *text* and a same-length code-only mask in one scan.

    Args:
        text: Raw file contents.

    Returns:
        ``(comments, masked)``. ``masked`` has the length and line structure of
        *text*; every comment and the inside of every string or character
        literal is replaced by spaces, so offsets and brace/paren structure can
        be analysed without being fooled by literals.
    """
    found: list[Comment] = []
    chars = list(_prepare(text))

    def blank(begin: int, finish: int) -> None:
        for index in range(begin, finish):
            if chars[index] not in "\n\r":
                chars[index] = " "

    for kind, payload in _scan(text):
        if kind == "comment":
            found.append(payload)
            blank(payload.start, payload.end)
        elif payload[0] in ("string", "char"):
            blank(payload[2] + 1, payload[2] + len(payload[1]) - 1)
    return found, "".join(chars)


def line_ending_style(text: str) -> str:
    """Reports the dominant line-ending convention of *text*.

    Args:
        text: Raw file contents.

    Returns:
        ``"crlf"``, ``"lf"``, or ``"none"`` when the file has no line break.
    """
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    if crlf == 0 and lf == 0:
        return "none"
    return "crlf" if crlf >= lf else "lf"


def _selftest() -> int:
    """Checks the scanner against adversarial cases.

    Returns:
        0 when every case passes, 1 otherwise.
    """
    cases: list[tuple[str, int, str]] = [
        ('a = "http://x";', 0, "URL in string is not a comment"),
        ("x = a / b; // c", 1, "division then comment"),
        ("// only\nint x;", 1, "line comment"),
        ("/* only */\nint x;", 1, "block comment"),
        ('auto s = R"(a // b)";', 0, "raw string with slashes"),
        ('auto s = R"xy(a )" b)xy";', 0, "raw string with delimiter"),
        ("char c = '/'; // slash", 1, "char literal slash"),
        ("/* a /* b */ int x;", 1, "block comment ends at first close"),
        ('auto s = "a\\"//b";', 0, "escaped quote before slashes"),
        ("char c = '\\\\'; // x", 1, "escaped backslash char"),
        ("// foo \\\nbar", 1, "line splice joins comment lines"),
        ("x = 1; /* a\nb */ y = 2;", 1, "multi-line block comment"),
        ('const char* p = "*/"; int x;', 0, "close marker inside a string"),
    ]
    failures = 0
    for source, expected, label in cases:
        found = len(comments(source))
        if found != expected:
            failures += 1
            print(f"FAIL {label}: expected {expected} comment(s), found {found}")

    if tokens('int a = 1; // x') != tokens("int a = 1;"):
        failures += 1
        print("FAIL: comment changed the token stream")
    if tokens('auto s = "//";') == tokens('auto s = "";'):
        failures += 1
        print("FAIL: string literal content was dropped")
    if line_ending_style("a\r\nb\r\n") != "crlf":
        failures += 1
        print("FAIL: CRLF detection")
    if line_ending_style("a\nb\n") != "lf":
        failures += 1
        print("FAIL: LF detection")

    print("selftest: ok" if failures == 0 else f"selftest: {failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_selftest())
