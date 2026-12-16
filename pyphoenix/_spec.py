"""The spec-line format shared by the launcher and the result scanner.

A PHOENIX runstring is one line of whitespace-separated tokens with the
solver's quoting rules.  :func:`quote_token` / :func:`join_tokens` write such a
line (``pyphoenix.runner``) and :func:`split_args` reads it back
(``pyphoenix.results``); they mirror ``CLIO::quoteArg`` and
``CLIO::tokenizeConfigLine``.  The argv helpers that turn a token list into a
``{flag: [values]}`` view of the command line live here too, because both the
scanner and :class:`pyphoenix._result.Result` use them.

This module is private: nothing here is part of the public API.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator, Optional, Sequence

#: The per-run manifest PHOENIX writes (identity + outputs + canonical runstring).
MANIFEST_NAME = "manifest.json"
#: The per-run sidecar pyphoenix writes (the argv as typed, binary, timing).
SIDECAR_NAME = "pyphoenix.json"


def quote_token(token: str) -> str:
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


def join_tokens(tokens: Iterable[str]) -> str:
    """Join *tokens* into one spec line, quoting each with :func:`quote_token`."""
    return " ".join(quote_token(token) for token in tokens)


def runstring_lines(text: str) -> Iterator[str]:
    """Yield the stripped runstring lines of spec *text*, skipping blanks and ``#`` comments."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            yield stripped


def split_args(text: str) -> list[str]:
    """Split a runstring into argv tokens, honouring the solver's quoting.

    Double-quoted segments stay one token (an empty ``""`` token is kept) and
    inside them ``\\"`` / ``\\\\`` are unescaped, mirroring
    ``CLIO::tokenizeConfigLine`` / ``CLIO::quoteArg`` so a spec line written by
    pyphoenix reads back as the same argument list.

    Deliberately not :mod:`shlex`: outside quotes a backslash is literal, so a
    Windows path keeps all of its separators, and single quotes are accepted
    only as plain quoting characters (no backslash escaping inside them).
    """
    out: list[str] = []
    token: list[str] = []
    has = False
    quote: Optional[str] = None
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if quote is not None:
            if quote == '"' and char == "\\" and index + 1 < length:
                following = text[index + 1]
                if following in '"\\':
                    token.append(following)
                    index += 2
                    continue
            if char == quote:
                quote = None
            else:
                token.append(char)
        elif char in "\"'":
            quote = char
            has = True
        elif char.isspace():
            if has:
                out.append("".join(token))
                token = []
                has = False
        else:
            token.append(char)
            has = True
        index += 1
    if has:
        out.append("".join(token))
    return out


def is_number(text: str) -> Optional[float]:
    """*text* as a finite float, or ``None`` when it is not a finite number."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def is_flag(token: str) -> bool:
    """True when *token* is a command-line flag (leading ``-``, not a negative number)."""
    if not token.startswith("-") or token == "-":
        return False
    return is_number(token) is None


def args_groups(args: Sequence[str]) -> dict[str, list[list[str]]]:
    """Group an argv list into ``{key: [[values of each occurrence]]}``.

    Repeating a flag is legal on the PHOENIX command line: a scalar flag is
    last-wins, while a structured flag (``--envelope``, ``--output``, ...)
    usually appears once per channel.  Keeping the occurrences separate lets
    :func:`effective_values` apply that rule without a schema.
    """
    groups: dict[str, list[list[str]]] = {}
    items = list(args)
    index = 0
    # Tolerate a leading executable token (the old workspace runstring format).
    if items and not is_flag(items[0]) and index + 1 < len(items) and is_flag(items[1]):
        index = 1

    def add(key: str, values: Iterable[str]) -> None:
        groups.setdefault(key, []).append(list(values))

    while index < len(items):
        token = items[index]
        if not is_flag(token):
            index += 1
            continue
        if "=" in token:
            key, _, value = token.partition("=")
            add(key, [value])
            index += 1
            continue
        key = token
        index += 1
        values: list[str] = []
        while index < len(items) and not is_flag(items[index]):
            values.append(items[index])
            index += 1
        if key.lstrip("-") == "system":
            if values:
                add(key, [values[0]])
                params = values[1:]
                for position in range(0, len(params) - 1, 2):
                    add(params[position], [params[position + 1]])
            else:
                add(key, [])
            continue
        add(key, values)
    return groups


def effective_values(groups: Sequence[Sequence[str]]) -> list[str]:
    """Values a key takes on the command line.

    When every occurrence carries exactly one value the flag is a scalar and
    the last occurrence wins (the solver's own precedence).  A structured flag
    (several values per occurrence) keeps all values so a scan can match any of
    them.
    """
    if groups and all(len(group) == 1 for group in groups):
        return list(groups[-1])
    return [value for group in groups for value in group]


def config_from_args(args: Sequence[str]) -> dict[str, list[str]]:
    """Group an argv list into ``{key: [raw values]}``.

    This is a *view of the command line*, not a configuration schema: flags keep
    their spelling, values keep their text, defaults are never invented.  Bare
    ``<name> <value>`` pairs after ``--system`` are system parameters and are
    grouped the same way.
    """
    return {
        key: effective_values(groups)
        for key, groups in args_groups(args).items()
    }


def config_from_runstring(text: str, args: Sequence[str]) -> dict[str, list[str]]:
    """Effective configuration: *args* spelling first, then the canonical runstring.

    PHOENIX's ``toRunstring()`` expands what the solver actually resolved, so the
    canonical text carries values that were never typed (``--N``, ``--L``,
    ``--time``, ``--boundary``, the system defaults).  Merging it under the argv
    keeps the keys the user typed exactly as typed while adding the resolved
    configuration for everything else.  Merging never overwrites an argv key:
    the argv that was launched is the authority.
    """
    merged = config_from_args(args)
    for key, values in config_from_args(split_args(text)).items():
        merged.setdefault(key, values)
    return merged

