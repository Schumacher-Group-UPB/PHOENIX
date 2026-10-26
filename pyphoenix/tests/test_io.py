"""Tests for matrix / table / analysis-file I/O."""

from __future__ import annotations

import io

import numpy as np
import pytest

from pyphoenix import io as pxio


def test_save_load_real_roundtrip(tmp_path):
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    path = tmp_path / "real.npy"
    assert pxio.save_matrix(array, path) == str(path)
    loaded = pxio.load_matrix(path)
    np.testing.assert_array_equal(loaded, array)
    assert loaded.dtype == np.float64


def test_save_matrix_appends_npy_and_promotes_complex(tmp_path):
    array = np.array([[1 + 2j, 3 - 4j]], dtype=np.complex64)
    path = tmp_path / "complex"
    created = pxio.save_matrix(array, path)
    assert created.endswith("complex.npy")
    loaded = pxio.load_matrix(created)
    np.testing.assert_array_equal(loaded, array.astype(np.complex128))
    assert loaded.dtype == np.complex128


def test_save_matrix_rejects_text(tmp_path):
    with pytest.raises(ValueError):
        pxio.save_matrix(np.zeros((2, 2)), tmp_path / "matrix.txt")


def test_load_legacy_text_header(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_text(
        "# SIZE 2 2 20 20 10 10 PYTHON-GENERATED\n"
        "1 2\n3 4\n"
        "5 6\n7 8\n",
        encoding="utf-8",
    )
    loaded = pxio.load_matrix(path)
    np.testing.assert_array_equal(loaded, np.array([[1 + 5j, 2 + 6j], [3 + 7j, 4 + 8j]]))


def test_load_canonical_text_real(tmp_path):
    path = tmp_path / "real.txt"
    path.write_text(
        "# SIZE 3 1 LX 3 LY 1 DX 1 DY 1 TIME 0 :: PHOENIX_ MATRIX\n"
        "1 2 3\n",
        encoding="utf-8",
    )
    np.testing.assert_array_equal(pxio.load_matrix(path), np.array([[1.0, 2.0, 3.0]]))


def test_load_ash(tmp_path):
    array = np.array([[1 + 2j, 3 + 4j]])
    npy = io.BytesIO()
    np.save(npy, array, allow_pickle=False)
    payload = npy.getvalue()
    path = tmp_path / "matrix.ash"
    # 7-byte PHOENIX magic + the version/length/header tail of the .npy file.
    path.write_bytes(b"\x93PHOENIX" + payload[6:])

    np.testing.assert_array_equal(pxio.load_matrix(path), array)


def test_load_table(tmp_path):
    path = tmp_path / "scalar.txt"
    path.write_text("index t max_plus\n0 0 1.5\n1 0.5 2.5\n", encoding="utf-8")
    table = pxio.load_table(path)
    np.testing.assert_array_equal(table["t"], [0.0, 0.5])
    np.testing.assert_array_equal(table["max_plus"], [1.5, 2.5])


def test_load_analysis_file_and_directory(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "psi_corner_series.csv").write_text(
        "time_ps,abs,re,im,arg\n0,1,1,0,0\n1,2,2,0,0\n", encoding="utf-8"
    )
    series = pxio.load_analysis(analysis / "psi_corner_series.csv")
    np.testing.assert_array_equal(series["abs"], [1.0, 2.0])

    everything = pxio.load_analysis(tmp_path)
    assert set(everything) == {"psi_corner_series"}
    np.testing.assert_array_equal(everything["psi_corner_series"]["time_ps"], [0.0, 1.0])
