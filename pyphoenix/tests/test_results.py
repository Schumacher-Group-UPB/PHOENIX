"""Tests for the pyphoenix results loading/discovery helpers (synthetic)."""

import os
import tempfile
import unittest

import numpy as np

from pyphoenix import results
from pyphoenix.project import _npy_to_ash, _write_npy


def _write(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _complex_txt(cols=2, rows=2):
    header = "# SIZE %d %d LX 1 LY 1 DX 0.5 DY 0.5 TIME 0 :: PHOENIX_ MATRIX\n" % (cols, rows)
    return header + "1 2\n3 4\n" + "10 20\n30 40\n"


class LatestDirTest(unittest.TestCase):
    def test_prefers_newest_run_folder(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "run_001"))
            os.makedirs(os.path.join(d, "run_002"))
            self.assertEqual(results.latest_dir(d), os.path.join(d, "run_002"))

    def test_workspace_when_no_run_folder(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "a.txt"), "x")
            self.assertEqual(results.latest_dir(d), d)


class FindTest(unittest.TestCase):
    def test_priority_exact_prefix_substring(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "wavefunction_plus.txt"), "x")
            _write(os.path.join(d, "wavefunction_minus.txt"), "x")
            _write(os.path.join(d, "wavefunction.txt"), "x")
            self.assertEqual(os.path.basename(results.find(d, "wavefunction")),
                             "wavefunction.txt")
            os.remove(os.path.join(d, "wavefunction.txt"))
            self.assertEqual(os.path.basename(results.find(d, "wavefunction")),
                             "wavefunction_plus.txt")

    def test_exact_refuses_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "wavefunction_plus.txt"), "x")
            with self.assertRaises(FileNotFoundError):
                results.find(d, "wavefunction", exact=True)

    def test_csv_is_findable_and_loadable(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "psi_wave_stats.csv"),
                   "time_ps,max_abs,max_abs2,min_re,max_re,min_im,max_im,mean_abs\n"
                   "0,1,1,-1,1,-1,1,0.5\n1,2,4,-2,2,-2,2,1.0\n")
            path = results.find(d, "psi_wave_stats")
            self.assertTrue(path.endswith(".csv"))
            parsed = results.load(d, "psi_wave_stats")
            np.testing.assert_allclose(parsed["max_abs"], [1.0, 2.0])

    def test_manifest_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "manifest.json"), "{}")
            _write(os.path.join(d, "scalar.txt"), "index t\n0 1\n")
            self.assertEqual(os.path.basename(results.latest_file(d)), "scalar.txt")


class LoadTest(unittest.TestCase):
    def test_complex_matrix_txt(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "wavefunction_plus.txt"), _complex_txt())
            got = results.load(d, "wavefunction")
            self.assertEqual(got.shape, (2, 2))
            self.assertTrue(np.iscomplexobj(got))
            np.testing.assert_allclose(got[0, 0], 1 + 10j)

    def test_real_matrix_txt(self):
        with tempfile.TemporaryDirectory() as d:
            header = "# SIZE 2 2 LX 1 LY 1 DX 0.5 DY 0.5 TIME 0 :: PHOENIX_ MATRIX\n"
            _write(os.path.join(d, "potential_plus.txt"), header + "1 2\n3 4\n")
            got = results.load(d, "potential")
            self.assertFalse(np.iscomplexobj(got))
            np.testing.assert_allclose(got, [[1, 2], [3, 4]])

    def test_npy_and_ash(self):
        arr = np.arange(4, dtype=np.float64).reshape(2, 2)
        for name, payload in (("matrix.npy", _write_npy(arr)),
                              ("matrix.ash", _npy_to_ash(_write_npy(arr)))):
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, name), "wb") as handle:
                    handle.write(payload)
                np.testing.assert_array_equal(results.load(d, "matrix"), arr)

    def test_latest_when_no_query(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "scalar.txt"), "index t\n0 1\n1 2\n")
            cols = results.load(d)
            self.assertIn("t", cols)

    def test_load_all(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "wavefunction_plus.txt"), _complex_txt())
            _write(os.path.join(d, "wavefunction_minus.txt"), _complex_txt())
            got = results.load_all(d, "wavefunction")
            self.assertEqual(sorted(got), ["wavefunction_minus", "wavefunction_plus"])

    def test_load_none_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                results.load(d, "wavefunction")


class TableTest(unittest.TestCase):
    def test_whitespace(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "scalar.txt")
            _write(path, "index max t \n0 0.5 1.5 \n1 0.6 2.5 \n")
            cols = results.read_table(path)
            self.assertEqual(list(cols), ["index", "max", "t"])
            np.testing.assert_allclose(cols["t"], [1.5, 2.5])

    def test_comma(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "table.csv")
            _write(path, "a,b\n1,2\n3,4\n")
            cols = results.read_table(path)
            np.testing.assert_allclose(cols["b"], [2.0, 4.0])


class ListTest(unittest.TestCase):
    def test_list_and_print(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "run_001"))
            _write(os.path.join(d, "run_001", "scalar.txt"), "index\n0\n")
            entries = results.list_results(d)
            names = [rel for rel, _s, _m in entries]
            self.assertIn("scalar.txt", names)
            self.assertEqual(results.print_results(d), entries)


if __name__ == "__main__":
    unittest.main()
