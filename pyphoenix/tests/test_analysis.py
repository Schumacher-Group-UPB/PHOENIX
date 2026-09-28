"""Tests for :mod:`pyphoenix.analysis` (synthetic, no solver, no GPU)."""

import os
import tempfile
import unittest

import numpy as np

from pyphoenix.analysis import (
    Ensemble,
    Field,
    History,
    angular_profile,
    center_disk,
    condensate_fraction,
    dominant_k,
    find_vortices,
    fit_peaks,
    g1,
    g2_zero,
    linear_response,
    mode_decomposition,
    mode_populations,
    nonhermitian_2x2_eigenvalues,
    phase_unwrap,
    quantum_coherence_zeta,
    radial_profile,
    radial_psd,
    spatial_psd,
    temporal_psd,
    twa_moments,
    winding_number,
)
from pyphoenix.io import MatrixMeta, save_matrix


def _has_xarray():
    try:
        import xarray  # noqa: F401
        return True
    except Exception:
        return False


def _grid(n=64, length=10.0):
    x = np.linspace(-length / 2, length / 2, n, endpoint=False)
    return x, np.meshgrid(x, x)


def _vortex(m, n=64, length=10.0, width=2.0):
    x, (X, Y) = _grid(n, length)
    R = np.hypot(X, Y)
    theta = np.arctan2(Y, X)
    psi = (R / 1.0) ** abs(m) * np.exp(1j * m * theta) * np.exp(-R ** 2 / (2 * width ** 2))
    return Field(data=psi, x=x, y=x)


def _write_frames(d, times=(0.0, 1.0, 2.0, 3.0), n=8, name="wavefunction_plus"):
    root = os.path.join(d, "timeoutput")
    os.makedirs(root, exist_ok=True)
    shapes = []
    for i, t in enumerate(times):
        arr = np.full((n, n), (i + 1) + 1j * (i + 2))
        save_matrix(arr, os.path.join(root, "%s_%d.000000.txt" % (name, i)),
                    dx=0.5, dy=0.5, lx=4.0, ly=4.0, time=float(t))
        shapes.append(arr)
    return root, np.stack(shapes)


class FieldTest(unittest.TestCase):
    def test_axes_from_meta(self):
        meta = MatrixMeta(cols=8, rows=6, lx=4.0, ly=3.0, dx=0.5, dy=0.5, time=1.5)
        f = Field.from_matrix("a", np.zeros((6, 8)), meta)
        self.assertEqual((f.nx, f.ny), (8, 6))
        self.assertAlmostEqual(f.dx, 0.5)
        self.assertAlmostEqual(f.dy, 0.5)
        self.assertAlmostEqual(f.t, 1.5)
        np.testing.assert_allclose(f.x, np.linspace(-2.0, 2.0, 8, endpoint=False))
        np.testing.assert_allclose(f.kx, 2 * np.pi * np.fft.fftfreq(8, d=0.5))
        np.testing.assert_allclose(f.density, np.zeros((6, 8)))

    def test_density_phase(self):
        f = Field.from_matrix("a", np.array([[1 + 1j, 0 - 2j]], dtype=complex))
        np.testing.assert_allclose(f.amplitude, [[np.sqrt(2), 2]])
        np.testing.assert_allclose(f.density, [[2, 4]])
        np.testing.assert_allclose(f.phase, [[np.pi / 4, -np.pi / 2]])

    def test_plane_wave_dominant_k(self):
        n, length = 64, 10.0
        x, (X, _Y) = _grid(n, length)
        dx = length / n
        m = 5
        k0 = 2 * np.pi * m / (n * dx)
        meta = MatrixMeta(cols=n, rows=n, lx=length, ly=length, dx=dx, dy=dx)
        psi = np.exp(1j * k0 * x)[None, :] * np.ones((n, 1))
        f = Field.from_matrix("pw", psi, meta)
        kx, ky = dominant_k(f)
        self.assertAlmostEqual(kx, k0, places=6)
        self.assertAlmostEqual(ky, 0.0, places=6)

    def test_k_space_axes_shifted(self):
        n, length = 16, 4.0
        meta = MatrixMeta(cols=n, rows=n, lx=length, ly=length, dx=length / n, dy=length / n)
        f = Field.from_matrix("a", np.zeros((n, n)), meta)
        ks = f.k_space("complex")
        self.assertTrue(ks.is_k_space)
        np.testing.assert_allclose(ks.x, np.fft.fftshift(f.kx))

    def test_crop_window_resample(self):
        x, (X, Y) = _grid(32, 8.0)
        f = Field(data=np.exp(-(X ** 2 + Y ** 2)), x=x, y=x)
        cropped = f.crop((-1.0, 1.0, -1.0, 1.0))
        self.assertLess(cropped.nx, f.nx)
        self.assertLess(cropped.ny, f.ny)
        windowed = f.window("hann")
        np.testing.assert_allclose(windowed.data[0, :], 0.0, atol=1e-12)
        resampled = f.resample(16)
        self.assertEqual(resampled.data.shape, (16, 16))
        with self.assertRaises(ValueError):
            f.window("nope")

    @unittest.skipUnless(_has_xarray(), "xarray not installed")
    def test_to_xarray(self):
        x, (_X, _Y) = _grid(8, 4.0)
        f = Field(data=np.zeros((8, 8)), x=x, y=x)
        ds = f.to_xarray()
        self.assertEqual(ds.dims, ("y", "x"))


class ProfilesTest(unittest.TestCase):
    def test_radial_profile_gaussian(self):
        x, (X, Y) = _grid(128, 10.0)
        w = 2.0
        f = Field(data=np.exp(-(X ** 2 + Y ** 2) / w ** 2), x=x, y=x)
        r, profile = radial_profile(f, bins=40, component="density")
        good = (r > 0.1) & (r < 1.5) & np.isfinite(profile)
        analytic = np.exp(-2.0 * r[good] ** 2 / w ** 2)
        np.testing.assert_allclose(profile[good], analytic, rtol=0.05)

    def test_angular_profile(self):
        x, (X, Y) = _grid(128, 10.0)
        theta_true = np.arctan2(Y, X)
        f = Field(data=np.cos(theta_true).astype(complex), x=x, y=x)
        theta, profile = angular_profile(f, component="real", bins=32)
        good = np.isfinite(profile)
        cos_t = np.cos(theta[good])
        self.assertGreater(np.corrcoef(profile[good], cos_t)[0, 1], 0.99)

    def test_phase_unwrap_has_no_jumps(self):
        n, length = 64, 10.0
        x, (X, _Y) = _grid(n, length)
        k0 = 2 * np.pi * 3 / length
        f = Field(data=np.exp(1j * k0 * X), x=x, y=x)
        unwrapped = phase_unwrap(f)
        # A linear phase spanning several 2π periods must unwrap back to linear.
        expected = k0 * X
        offset = np.mean(unwrapped - expected)
        np.testing.assert_allclose(unwrapped - expected, offset, atol=1e-9)
        self.assertLess(np.max(np.abs(np.diff(unwrapped, axis=1))), np.pi)

    def test_winding_numbers(self):
        for m in range(-3, 4):
            f = _vortex(m)
            self.assertEqual(winding_number(f, center=(0.0, 0.0), radius=3.0), m)
        x, (X, Y) = _grid(64, 10.0)
        gauss = Field(data=np.exp(-(X ** 2 + Y ** 2)), x=x, y=x)
        self.assertEqual(winding_number(gauss, center=(0.0, 0.0), radius=3.0), 0)

    def test_find_vortices(self):
        for m in (1, 2, 3, -1, -3):
            found = find_vortices(_vortex(m), min_radius=2, threshold=0.0)
            self.assertEqual(len(found), 1, "m=%d -> %s" % (m, found))
            self.assertEqual(found[0][2], m)
        x, (X, Y) = _grid(64, 10.0)
        gauss = Field(data=np.exp(-(X ** 2 + Y ** 2)), x=x, y=x)
        self.assertEqual(find_vortices(gauss, threshold=0.0), [])


class SpectraTest(unittest.TestCase):
    def test_spatial_psd_peak(self):
        n, length = 64, 10.0
        x, (X, _Y) = _grid(n, length)
        dx = length / n
        m = 7
        k0 = 2 * np.pi * m / (n * dx)
        meta = MatrixMeta(cols=n, rows=n, lx=length, ly=length, dx=dx, dy=dx)
        f = Field.from_matrix("pw", np.exp(1j * k0 * x)[None, :] * np.ones((n, 1)), meta)
        kx, ky, P = spatial_psd(f)
        iy, ix = np.unravel_index(np.argmax(P), P.shape)
        self.assertAlmostEqual(kx[ix], k0, places=6)
        kr, prof = radial_psd(f, bins=32)
        self.assertEqual(kr.shape, prof.shape)
        self.assertTrue(np.all(prof[~np.isnan(prof)] >= 0))

    def test_temporal_psd_peak(self):
        t = np.linspace(0.0, 10.0, 2000, endpoint=False)
        f0 = 3.2
        freq, P = temporal_psd(t, np.cos(2 * np.pi * f0 * t))
        self.assertAlmostEqual(float(freq[np.argmax(P)]), f0, places=6)

    def test_condensate_fraction_and_dominant_k(self):
        n, length = 64, 10.0
        x, (_X, _Y) = _grid(n, length)
        dx = length / n
        k0 = 2 * np.pi * 6 / (n * dx)
        meta = MatrixMeta(cols=n, rows=n, lx=length, ly=length, dx=dx, dy=dx)
        f = Field.from_matrix("pw", np.exp(1j * k0 * x)[None, :] * np.ones((n, 1)), meta)
        self.assertGreater(condensate_fraction(f, k0=(k0, 0.0), radius_k=0.1), 0.9)
        self.assertLess(condensate_fraction(f, k0=(0.0, 0.0), radius_k=0.1), 0.1)
        self.assertAlmostEqual(dominant_k(f)[0], k0, places=6)

    def test_mode_decomposition(self):
        x, (X, Y) = _grid(64, 10.0)
        mode_a = np.exp(-((X - 2.5) ** 2 + Y ** 2)).astype(complex)
        mode_b = np.exp(-((X + 2.5) ** 2 + Y ** 2)).astype(complex)
        mode_a /= np.sqrt(np.sum(np.abs(mode_a) ** 2))
        mode_b /= np.sqrt(np.sum(np.abs(mode_b) ** 2))
        field = Field(data=mode_a, x=x, y=x)
        amps = mode_decomposition(field, {"a": mode_a, "b": mode_b})
        self.assertAlmostEqual(abs(amps["a"]), 1.0, places=6)
        self.assertLess(abs(amps["b"]), 1e-2)
        pops = mode_populations(np.stack([mode_a, mode_b]), {"a": mode_a, "b": mode_b})
        self.assertEqual(pops["a"].shape, (2,))

    def test_fit_peaks(self):
        f = np.linspace(0, 10, 500)
        power = np.exp(-(f - 2) ** 2 / 0.05) + 0.5 * np.exp(-(f - 7) ** 2 / 0.05)
        peaks, _props = fit_peaks(f, power, height=0.3)
        self.assertEqual(len(peaks), 2)
        self.assertAlmostEqual(peaks[0], 2.0, places=1)
        self.assertAlmostEqual(peaks[1], 7.0, places=1)


class CorrelationsTest(unittest.TestCase):
    def test_g2_constant_is_one(self):
        fields = [Field.from_matrix("f", np.full((8, 8), 2.0 + 0j)) for _ in range(3)]
        self.assertAlmostEqual(g2_zero(fields), 1.0)

    def test_g1_plane_wave(self):
        n, length = 64, 10.0
        x, (_X, _Y) = _grid(n, length)
        dx = length / n
        k0 = 2 * np.pi * 4 / (n * dx)
        psi = np.exp(1j * k0 * x)[None, :] * np.ones((n, 1))
        # one period is n/4 = 16 cells; correlate at a full period -> 1
        self.assertAlmostEqual(abs(g1([Field(data=psi, x=x, y=x)], 16)), 1.0, places=6)

    def test_center_disk(self):
        data = np.zeros((64, 64))
        yy, xx = np.mgrid[0:64, 0:64]
        data[(yy - 32) ** 2 + (xx - 32) ** 2 < 25] = 1.0
        samples, radius = center_disk(data, threshold=0.5)
        self.assertEqual(radius, 5)
        np.testing.assert_allclose(samples, 1.0)

    def test_twa_moments(self):
        fields = [Field.from_matrix("f", np.full((32, 32), 3.0)) for _ in range(4)]
        n_c, delta_nc = twa_moments(fields, region=8)
        self.assertAlmostEqual(n_c, 2.5)
        # Zero ensemble variance -> the vacuum term only.
        self.assertAlmostEqual(delta_nc, -0.25)

    def test_twa_moments_uses_ensemble_variance(self):
        # b = 3 and b = 5 across the ensemble: <b> = 4, <b^2> = 17, so
        # delta_nc = (<b^2> - <b>) - (<b> - 1/2)^2 = 13 - 12.25 = 0.75.
        # A per-sample square (the old bug) would collapse this to -0.25.
        fields = [Field.from_matrix("f", np.full((32, 32), 3.0)),
                  Field.from_matrix("f", np.full((32, 32), 5.0))]
        n_c, delta_nc = twa_moments(fields, region=8)
        self.assertAlmostEqual(n_c, 3.5)
        self.assertAlmostEqual(delta_nc, 0.75)

    def test_zeta_limits(self):
        self.assertAlmostEqual(quantum_coherence_zeta(0.0, 0.0), 0.0)
        self.assertGreater(quantum_coherence_zeta(100.0, 100.0), 0.9)
        self.assertGreater(quantum_coherence_zeta(10000.0, 10000.0), 0.99)
        arr = quantum_coherence_zeta(np.array([0.0, 10000.0]), np.array([0.0, 10000.0]))
        self.assertEqual(arr.shape, (2,))
        self.assertAlmostEqual(arr[0], 0.0)
        self.assertGreater(arr[1], 0.99)


class ResponseTest(unittest.TestCase):
    def test_deconvolution_recovers_response(self):
        rng = np.random.default_rng(0)
        nt, nx = 64, 48
        P = rng.normal(size=(nt, nx)) + 1j * rng.normal(size=(nt, nx))
        H0 = np.ones((nt, nx))
        res = linear_response(P * H0, P, dt=1.0, dx=1.0, noise_floor=1e-12)
        self.assertEqual(res.chi.shape, (nt, nx))
        self.assertAlmostEqual(float(res.W[nt // 2]), 0.0)
        self.assertLess(np.max(np.abs(res.chi - H0)), 1e-5)
        np.testing.assert_allclose(res.absorption(), -res.chi.imag)

    def test_nonhermitian_degenerate(self):
        hbar, meff = 0.6582, 0.5684
        k = 0.5
        v1, v2, _s1, _s2 = nonhermitian_2x2_eigenvalues(k, hbar, meff, (0.1, 0.1), 0.0)
        e = hbar ** 2 * k ** 2 / (2.0 * meff)
        self.assertAlmostEqual(v1, e - 1j * 0.1 * hbar)
        self.assertAlmostEqual(v2, e - 1j * 0.1 * hbar)

    def test_nonhermitian_split(self):
        hbar, meff, delta = 0.6582, 0.5684, 0.1
        k = 0.7
        v1, v2, _s1, _s2 = nonhermitian_2x2_eigenvalues(k, hbar, meff, (0.1, 0.1), delta)
        e = hbar ** 2 * k ** 2 / (2.0 * meff)
        beta = abs(delta) * k ** 2
        self.assertAlmostEqual(v1.real, e - beta)
        self.assertAlmostEqual(v2.real, e + beta)
        ks = np.linspace(0.0, 1.0, 5)
        vals1, vals2, sz1, sz2 = nonhermitian_2x2_eigenvalues(ks, hbar, meff, (0.1, 0.2), delta)
        self.assertEqual(vals1.shape, (5,))
        self.assertEqual(vals2.shape, (5,))
        self.assertEqual(sz1.shape, (5,))
        self.assertEqual(sz2.shape, (5,))


class HistoryTest(unittest.TestCase):
    def test_round_trip_memmap_and_eager(self):
        with tempfile.TemporaryDirectory() as d:
            _root, stack = _write_frames(d)
            eager = History(d, mmap=False)
            cached = History(d, mmap=True)
            self.assertEqual(eager.shape, (4, 8, 8))
            self.assertEqual(cached.shape, (4, 8, 8))
            np.testing.assert_allclose(cached.times, [0, 1, 2, 3])
            np.testing.assert_allclose(cached.to_array(), stack)
            np.testing.assert_allclose(cached.to_array(), eager.to_array())
            frame = cached.field(2)
            self.assertAlmostEqual(frame.t, 2.0)
            np.testing.assert_allclose(frame.data, 3 + 4j)
            cached.close()

    def test_selection_and_resampling(self):
        with tempfile.TemporaryDirectory() as d:
            _write_frames(d)
            h = History(d, mmap=False)
            self.assertEqual(len(h.select((1.0, 2.0))), 2)
            self.assertEqual(len(h.downsample(2)), 2)
            block = h.block_mean(2)
            np.testing.assert_allclose(block.times, [0.5, 2.5])
            self.assertEqual(block.shape, (2, 8, 8))

    def test_from_array(self):
        arr = np.arange(3 * 4 * 4, dtype=float).reshape(3, 4, 4)
        h = History.from_array(arr, times=[0, 1, 2])
        self.assertEqual(h.shape, (3, 4, 4))
        np.testing.assert_allclose(h.times, [0, 1, 2])
        np.testing.assert_allclose(h.to_array(), arr)

    def test_dask_optional(self):
        try:
            import dask.array  # noqa: F401
        except Exception:
            self.skipTest("dask not installed")
        with tempfile.TemporaryDirectory() as d:
            _write_frames(d)
            h = History(d, mmap=False)
            self.assertEqual(h.to_dask().shape, (4, 8, 8))


class EnsembleTest(unittest.TestCase):
    def _ensemble(self):
        return Ensemble([np.full((8, 8), 1.0 + 1j * i) for i in range(3)],
                        tags=[{"amp": i} for i in range(3)])

    def test_aggregation(self):
        e = self._ensemble()
        np.testing.assert_allclose(e.mean().data, np.full((8, 8), 1.0 + 1j))
        np.testing.assert_allclose(e.stack().shape, (3, 8, 8))
        self.assertTrue(np.all(e.variance().data >= 0))
        self.assertAlmostEqual(e.g2(), 1.0)
        self.assertEqual(set(e.zeta()), {"n_c", "delta_nc", "zeta"})

    def test_filter_and_persistence(self):
        e = self._ensemble()
        self.assertEqual(len(e.filter(lambda tag: tag["amp"] > 0)), 2)
        with tempfile.TemporaryDirectory() as d:
            path = e.save(os.path.join(d, "ens"))
            loaded = Ensemble.load(path)
            self.assertEqual(len(loaded), 3)
            np.testing.assert_allclose(loaded.stack(), e.stack())
            self.assertEqual(loaded.tags, e.tags)

    @unittest.skipUnless(_has_xarray(), "xarray not installed")
    def test_to_xarray(self):
        ds = self._ensemble().to_xarray()
        self.assertIn("psi", ds.data_vars)
        self.assertEqual(ds["psi"].dims, ("sample", "y", "x"))


class RunResultDelegationTest(unittest.TestCase):
    def test_field_history_analysis(self):
        from pyphoenix.config import RunConfig
        from pyphoenix.runner import RunResult

        with tempfile.TemporaryDirectory() as d:
            header = "# SIZE 2 2 LX 1 LY 1 DX 0.5 DY 0.5 TIME 0 :: PHOENIX_ MATRIX\n"
            with open(os.path.join(d, "wavefunction.txt"), "w", encoding="utf-8") as fh:
                fh.write(header + "1 2\n3 4\n" + "10 20\n30 40\n")
            os.makedirs(os.path.join(d, "analysis"))
            with open(os.path.join(d, "analysis", "psi_stats.csv"), "w", encoding="utf-8") as fh:
                fh.write("time_ps,max_abs\n0,1\n")
            _write_frames(d, name="psi")

            run = RunResult(path=d, workspace=d, config=RunConfig(), runstring="",
                            returncode=0, stdout="", stderr="", started=None,
                            finished=None, duration=0.0, binary=None, device=None)
            field = run.field("wavefunction")
            self.assertTrue(np.iscomplexobj(field.data))
            np.testing.assert_allclose(field.data[0, 0], 1 + 10j)
            self.assertEqual(run.history("psi").shape, (4, 8, 8))
            self.assertIn("psi_stats", run.analysis.keys())
            np.testing.assert_allclose(run.analysis.psi_stats["max_abs"], [1.0])


if __name__ == "__main__":
    unittest.main()
