"""Tests for binary discovery (no solver required)."""

from __future__ import annotations

import os

import pytest

from pyphoenix import binary


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def test_cwd_wins_over_directory(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    other = tmp_path / "other"
    _touch(cwd / "PHOENIX.exe")
    _touch(cwd / "PHOENIX")
    _touch(other / "PHOENIX")
    monkeypatch.chdir(cwd)

    found = binary.find_binary(directory=other)
    assert os.path.dirname(found) == str(cwd.resolve())


def test_bin_subdirectory_is_searched(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    _touch(cwd / "bin" / "PHOENIX.exe")
    _touch(cwd / "bin" / "PHOENIX")
    monkeypatch.chdir(cwd)

    found = binary.find_binary()
    assert os.path.dirname(found) == str((cwd / "bin").resolve())


def test_directory_hint_used_when_cwd_empty(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    other = tmp_path / "build"
    _touch(other / "bin" / "PHOENIX")
    monkeypatch.chdir(cwd)

    found = binary.find_binary(directory=other)
    assert os.path.dirname(found) == str((other / "bin").resolve())


def test_phoenix_path_fallback(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    other = tmp_path / "release"
    _touch(other / "PHOENIX")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv(binary.PHOENIX_PATH_ENV, str(other))

    found = binary.find_binary()
    assert os.path.dirname(found) == str(other.resolve())


def test_explicit_file_wins(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    _touch(cwd / "PHOENIX")
    explicit = tmp_path / "elsewhere" / "PHOENIX"
    _touch(explicit)
    monkeypatch.chdir(cwd)

    assert binary.find_binary(path=explicit) == str(explicit.resolve())


def test_missing_binary_raises(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv(binary.PHOENIX_PATH_ENV, raising=False)

    with pytest.raises(binary.BinaryNotFoundError):
        binary.find_binary()

def test_prefer_gui_selects_the_gui_build(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    _touch(cwd / "PHOENIX")
    _touch(cwd / "PHOENIX_GUI")
    monkeypatch.chdir(cwd)

    assert os.path.basename(binary.find_binary()) == "PHOENIX"
    assert os.path.basename(binary.find_binary(prefer="gui")) == "PHOENIX_GUI"
    assert os.path.basename(binary.find_binary(prefer="headless")) == "PHOENIX"
