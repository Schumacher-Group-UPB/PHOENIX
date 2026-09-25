"""Shared pytest fixtures for the pyphoenix suite.

These fixtures keep the tests solver-free and GPU-free: a temp workspace, a fake
PHOENIX executable that writes plausible output files, and synthetic
matrix/analysis fixtures. The launcher logic lives in :mod:`_helpers` so the
legacy ``unittest`` modules can share it too.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from _helpers import (  # noqa: E402
    FAKE_PHOENIX_SIMPLE,
    make_fake_phoenix,
    write_analysis,
    write_matrix,
)


@pytest.fixture
def workspace(tmp_path):
    """An isolated output workspace (per-test temp directory)."""

    return tmp_path


@pytest.fixture
def fake_binary(tmp_path):
    """A fake PHOENIX launcher that prints progress and writes a matrix."""

    return make_fake_phoenix(tmp_path, FAKE_PHOENIX_SIMPLE)


@pytest.fixture
def fake_binary_factory(tmp_path):
    """Build a fake launcher from a custom Python script body."""

    def _make(script_body, stem="PHOENIX_fake"):
        return make_fake_phoenix(tmp_path, script_body, stem=stem)

    return _make


@pytest.fixture
def matrix_file(tmp_path):
    """A canonical-header complex matrix on disk plus the array written."""

    path = tmp_path / "wavefunction_plus.txt"
    data = write_matrix(path, shape=(3, 4), time=1.25, complex_=True)
    return path, data


@pytest.fixture
def analysis_files(tmp_path):
    """A directory holding one synthetic CSV of every analysis kind."""

    out = tmp_path / "analysis"
    out.mkdir()
    for kind in ("series", "spectrum", "peaks", "stats", "kymograph", "kfft", "tfft"):
        write_analysis(out / f"p_{kind}.csv", kind)
    return out
