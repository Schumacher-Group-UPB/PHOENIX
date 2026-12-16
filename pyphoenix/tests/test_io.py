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


def _patch_meta(level, zone, w, h, x_origin, y_origin, dx):
    return [level, zone, 2, 3, 6, 5, 4, 6, w, h, x_origin, y_origin, dx, dx]


def test_load_patches_npz_and_sample(tmp_path):
    core1 = (np.arange(6).reshape(2, 3) + 1j).astype(np.complex128)
    core2 = np.full((4, 4), 7 + 0j)
    meta = np.array([_patch_meta(1, 0, 3, 2, 1.0, 2.0, 0.5), _patch_meta(2, 1, 4, 4, 1.0, 2.0, 0.25)])
    path = tmp_path / "psi.patches.npz"
    np.savez(path, meta=meta, t=np.array([[1.5]]), level1_zone0=core1, level2_zone1=core2)
    loaded = pxio.load_patches(path)
    assert loaded.t == 1.5
    assert [p.level for p in loaded.patches] == [1, 2]
    first = loaded.level(1)[0]
    assert first.factor == 2 and first.base_rect == (2, 3, 6, 5) and first.cell_origin == (4, 6)
    np.testing.assert_array_equal(first.data, core1)
    np.testing.assert_allclose(first.x, [1.0, 1.5, 2.0])
    grid = loaded.sample([0.0, 1.0, 2.0], [2.0, 2.5, 9.0])
    assert np.isnan(grid[0, 0]) and np.isnan(grid[2, 1])
    assert grid[0, 1] == 7 and grid[1, 2] == core1[1, 2]


def test_load_patches_txt(tmp_path):
    path = tmp_path / "psi.patches.txt"
    header = (
        "# SIZE 2 1 LX 0.5 LY 0 DX 0.5 DY 0.5 TIME 2 LEVEL 1 ZONE 0 BX0 0 BY0 1 BX1 2 BY1 2 "
        "GX0 0 GY0 2 XORIGIN -1 YORIGIN 3 :: PHOENIX_ MATRIX\n"
    )
    path.write_text(header + "1 2 \n3 4 \n", encoding="utf-8")
    loaded = pxio.load_patches(path)
    assert loaded.t == 2.0
    patch = loaded.patches[0]
    assert patch.base_rect == (0, 1, 2, 2) and patch.x_origin == -1.0 and patch.dx == 0.5
    np.testing.assert_array_equal(patch.data, np.array([[1 + 3j, 2 + 4j]]))
