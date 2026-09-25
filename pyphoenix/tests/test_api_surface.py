"""Packaging / public-API smoke tests (M5).

Exercises the import surface without optional extras, the unified version
source, and the shared conftest fixtures (fake binary, workspace, synthetic
matrix and analysis files). No solver, no GPU.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

import pyphoenix
from pyphoenix.analysis import Field
from pyphoenix.io import read_analysis, read_matrix_meta
from pyphoenix.runner import Simulation

_ROOT = Path(__file__).resolve().parents[2]


def test_core_import_surface():
    for name in ("Simulation", "RunConfig", "RunResult", "Workspace",
                 "parameter_sweep", "run_many", "Field", "Ensemble"):
        assert hasattr(pyphoenix, name), name


def test_version_source_unified():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match, "version missing from pyproject.toml"
    project_py = (_ROOT / "pyphoenix" / "project.py").read_text(encoding="utf-8")
    assert f'_PHOENIX_VERSION = "{match.group(1)}"' in project_py
    assert pyphoenix.__version__ == match.group(1)


def test_py_typed_ships():
    assert (Path(pyphoenix.__file__).parent / "py.typed").is_file()


def test_fake_binary_run(fake_binary, workspace):
    sim = Simulation(binary=fake_binary, workspace=workspace, debug=False)
    result = sim.run({"system": "gpscalar", "N": [4, 4]}, check=True, doprint=False)
    assert result.ok, result.stderr
    assert result.load("wavefunction").shape == (2, 2)
    assert os.path.isfile(os.path.join(result.path, "scalar.txt"))


def test_matrix_fixture_round_trips(matrix_file):
    path, data = matrix_file
    array, meta = read_matrix_meta(path)
    np.testing.assert_allclose(array, data)
    assert meta.is_complex
    assert meta.cols == 4 and meta.rows == 3
    assert meta.time == 1.25


def test_analysis_fixture_reads_every_kind(analysis_files):
    parsed = read_analysis(analysis_files)
    assert set(parsed) == {
        "p_series", "p_spectrum", "p_peaks", "p_stats",
        "p_kymograph", "p_kfft", "p_tfft",
    }
    assert parsed["p_series"]["abs"].shape == (2,)


def test_field_from_synthetic_matrix(tmp_path):
    from pyphoenix.io import save_matrix

    y, x = np.mgrid[-2:2:16j, -2:2:16j]
    psi = np.exp(-(x ** 2 + y ** 2)) * np.exp(1j * x)
    path = tmp_path / "psi.txt"
    save_matrix(psi, path, dx=0.25, dy=0.25, lx=4.0, ly=4.0)
    field = Field.from_file(path)
    assert field.data.shape == (16, 16)
    assert field.density.max() == field.density.max()  # finite
