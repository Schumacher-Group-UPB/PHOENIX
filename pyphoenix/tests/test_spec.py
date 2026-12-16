"""The spec-line helpers shared by the launcher and the scanner."""

from __future__ import annotations

from pyphoenix._spec import join_tokens, runstring_lines, split_args


def test_join_tokens_round_trips_through_split_args():
    tokens = ["--name", "two words", "", 'q"uote', "a#b", "it's", r"C:\path\x"]
    assert split_args(join_tokens(tokens)) == tokens


def test_runstring_lines_skips_blanks_and_comments():
    text = "  --a 1  \n\n# comment\n   # indented comment\n--b 2\n"
    assert list(runstring_lines(text)) == ["--a 1", "--b 2"]
