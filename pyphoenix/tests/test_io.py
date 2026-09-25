"""Tests for pyphoenix.io: matrix headers, writers and analysis CSV readers."""

import os
import tempfile
import unittest

import numpy as np

from pyphoenix import io


def _write(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


class MatrixHeaderTest(unittest.TestCase):
    def test_canonical_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.txt")
            _write(path, "# SIZE 2 3 LX 10 LY 20 DX 5 DY 6.666 TIME 1.5 "
                         "OSC T0 2 FREQ 3 SIGMA 4 :: PHOENIX_ MATRIX\n" + "0 " * 6)
            _arr, meta = io.read_matrix_meta(path)
            self.assertEqual((meta.cols, meta.rows), (2, 3))
            self.assertAlmostEqual(meta.lx, 10.0)
            self.assertAlmostEqual(meta.ly, 20.0)
            self.assertAlmostEqual(meta.dx, 5.0)
            self.assertAlmostEqual(meta.time, 1.5)
            self.assertAlmostEqual(meta.t0, 2.0)
            self.assertAlmostEqual(meta.freq, 3.0)
            self.assertAlmostEqual(meta.sigma, 4.0)
            self.assertFalse(meta.is_complex)

    def test_legacy_positional_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.txt")
            _write(path, "# SIZE 2 2 20 20 10 10 PYTHON-GENERATED\n1 2\n3 4\n")
            arr, meta = io.read_matrix_meta(path)
            self.assertEqual((meta.lx, meta.ly, meta.dx, meta.dy), (20.0, 20.0, 10.0, 10.0))
            np.testing.assert_allclose(arr, [[1, 2], [3, 4]])

    def test_complex_block_order(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.txt")
            _write(path, "# SIZE 2 2 LX 1 LY 1 DX 1 DY 1 TIME 0 :: PHOENIX_ MATRIX\n"
                         "1 2\n3 4\n10 20\n30 40\n")
            arr, meta = io.read_matrix_meta(path)
            self.assertTrue(meta.is_complex)
            np.testing.assert_allclose(arr, [[1 + 10j, 2 + 20j], [3 + 30j, 4 + 40j]])

    def test_fft_space_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.txt")
            _write(path, "# SIZE 4 4 LX -1 LY -1 DX 0.5 DY 0.5 TIME 1 :: PHOENIX_ MATRIX\n"
                         + "0 " * 16)
            _arr, meta = io.read_matrix_meta(path)
            self.assertTrue(meta.is_fft)


class MatrixWriterTest(unittest.TestCase):
    def test_txt_round_trip_complex(self):
        arr = np.array([[1 + 10j, 2 + 20j], [3 + 30j, 4 + 40j]], dtype=np.complex128)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.txt")
            io.save_matrix(arr, path, dx=0.5, dy=0.5, lx=1.0, ly=1.0, time=2.0)
            with open(path, encoding="ascii") as handle:
                header = handle.readline().strip()
            self.assertIn("LX 1.0", header)
            self.assertIn("TIME 2.0", header)
            self.assertTrue(header.endswith(":: PHOENIX_ MATRIX"))
            back, meta = io.read_matrix_meta(path)
            np.testing.assert_allclose(back, arr)
            self.assertTrue(meta.is_complex)

    def test_npy_and_ash_round_trip(self):
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        for ext in ("npy", "ash"):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "out." + ext)
                io.save_matrix(arr, path)
                back = io.read_matrix(path)
                np.testing.assert_allclose(back, arr)

    def test_requires_2d(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                io.save_matrix(np.arange(4), os.path.join(d, "x.txt"))


class AnalysisReaderTest(unittest.TestCase):
    def _dir(self):
        return tempfile.TemporaryDirectory()

    def test_series(self):
        with self._dir() as d:
            path = os.path.join(d, "psi_wave_series.csv")
            _write(path, "time_ps,abs,re,im,arg\n0,1,1,0,0\n1,2,0,2,1.5\n")
            got = io.read_analysis(path)
            np.testing.assert_allclose(got["abs"], [1, 2])
            self.assertEqual(set(got), {"time_ps", "abs", "re", "im", "arg"})

    def test_spectrum(self):
        with self._dir() as d:
            path = os.path.join(d, "p_spectrum.csv")
            _write(path, "freq_1ps,mag,phase\n0.1,5,0.5\n0.2,6,0.6\n")
            got = io.read_analysis(path)
            np.testing.assert_allclose(got["freq_1ps"], [0.1, 0.2])
            np.testing.assert_allclose(got["mag"], [5, 6])

    def test_peaks_keeps_track_string(self):
        with self._dir() as d:
            path = os.path.join(d, "p_peaks.csv")
            _write(path, "track,t,freq_1ps,amplitude,fwhm_1ps,q,rel_power\n"
                         "t0,0,0.1,2,0.01,100,0.5\nt1,1,0.2,3,0.02,90,0.6\n")
            got = io.read_analysis(path)
            self.assertEqual(list(got["track"]), ["t0", "t1"])
            np.testing.assert_allclose(got["q"], [100, 90])

    def test_stats(self):
        with self._dir() as d:
            path = os.path.join(d, "s_stats.csv")
            _write(path, "time_ps,max_abs,max_abs2,min_re,max_re,min_im,max_im,mean_abs\n"
                         "0,1,1,-1,1,-1,1,0.5\n")
            got = io.read_analysis(path)
            self.assertEqual(set(got), {"time_ps", "max_abs", "max_abs2", "min_re",
                                        "max_re", "min_im", "max_im", "mean_abs"})

    def test_kymograph(self):
        with self._dir() as d:
            path = os.path.join(d, "c_kymograph.csv")
            _write(path, "time_ps,x_0,x_1,x_2\n0,1,2,3\n1,4,5,6\n")
            got = io.read_analysis(path)
            self.assertEqual(got["data"].shape, (2, 3))
            np.testing.assert_allclose(got["x"], [0, 1, 2])
            np.testing.assert_allclose(got["time_ps"], [0, 1])

    def test_kfft_reshape(self):
        with self._dir() as d:
            path = os.path.join(d, "c_kfft.csv")
            _write(path, "frame,k_1um,mag,phase\n" +
                         "".join("0,%.1f,1,0\n" % k for k in (0.1, 0.2, 0.3)) +
                         "".join("1,%.1f,2,0\n" % k for k in (0.1, 0.2, 0.3)))
            got = io.read_analysis(path)
            self.assertEqual(got["mag"].shape, (2, 3))
            np.testing.assert_allclose(got["mag"][1], [2, 2, 2])

    def test_tfft_reshape(self):
        with self._dir() as d:
            path = os.path.join(d, "c_tfft.csv")
            rows = []
            for f in (0.1, 0.2):
                for x in (0, 1, 2):
                    rows.append("%.1f,%d,%f,0" % (f, x, f))
            _write(path, "freq_1ps,x,mag,phase\n" + "\n".join(rows) + "\n")
            got = io.read_analysis(path)
            self.assertEqual(got["mag"].shape, (2, 3))
            np.testing.assert_allclose(got["freq_1ps"], [0.1, 0.2])

    def test_directory_scan(self):
        with self._dir() as d:
            _write(os.path.join(d, "a_series.csv"), "time_ps,abs,re,im,arg\n0,1,1,0,0\n")
            _write(os.path.join(d, "a_stats.csv"),
                   "time_ps,max_abs,max_abs2,min_re,max_re,min_im,max_im,mean_abs\n0,1,1,0,1,0,1,1\n")
            got = io.read_analysis(d)
            self.assertEqual(set(got), {"a_series", "a_stats"})

    def test_unknown_kind_raises(self):
        with self._dir() as d:
            path = os.path.join(d, "mystery.csv")
            _write(path, "a,b\n1,2\n")
            with self.assertRaises(ValueError):
                io.read_analysis(path)


if __name__ == "__main__":
    unittest.main()
