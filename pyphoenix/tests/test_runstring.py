"""Tests for ``pyphoenix.pyphoenix`` runstring emission and binary discovery.

``build_runstring`` is exercised without launching the solver: a bare instance is
created with ``__new__`` and the fields the builder reads are set directly.
Discovery is tested with mocked ``--help`` probes against temporary directories.
"""

import os
import tempfile
import unittest
from unittest import mock

from pyphoenix.pyphoenix import pyphoenix


def _make(system=None, tetm=False, precision="fp32", backend=None, gpu_id=None,
          headless=True):
    ph = pyphoenix.__new__(pyphoenix)
    ph.bin_path = "/opt/phoenix/PHOENIX"
    ph.result_path = "/tmp/phoenix_out"
    ph.precision = precision
    ph.backend = backend
    ph.gpu_id = gpu_id
    ph.headless = headless
    ph.debug = False
    ph.tetm = tetm
    ph.system = system if system is not None else ("gptetm" if tetm else "gpscalar")
    return ph


class RunstringEmissionTest(unittest.TestCase):
    def test_default_system(self):
        rs = _make().build_runstring({"N": [128, 128]})
        self.assertIn("--system gpscalar", rs)
        self.assertIn("--N 128 128", rs)
        self.assertIn("--precision fp32", rs)
        self.assertIn("-headless", rs)

    def test_tetm_selects_gptetm(self):
        rs = _make(tetm=True).build_runstring({})
        self.assertIn("--system gptetm", rs)
        self.assertNotIn("-tetm", rs)

    def test_inline_system_parameters(self):
        cfg = {"system": ["gpscalar", "gamma_c", 0.005, "g_c", 2e-6]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--system gpscalar gamma_c 0.005 g_c 2e-06", rs)

    def test_single_envelope_block(self):
        cfg = {"envelope": ["pulse", 5.6856e-6, "add", "width", 10, 10]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--envelope pulse 5.6856e-06 add width 10 10", rs)

    def test_multiple_envelope_blocks(self):
        cfg = {"envelope": [
            ["pump", 100, "add", "width", 4.5, 4.5],
            ["initial_state", 0.1, "add", "width", 7, 7],
        ]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--envelope pump 100 add width 4.5 4.5", rs)
        self.assertIn("--envelope initial_state 0.1 add width 7 7", rs)

    def test_envelope_slot_camelcase_normalized(self):
        cfg = {"envelope": [["fftMask", 1.0, "add", 0.2, 0.2]]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--envelope fft_mask 1.0 add 0.2 0.2", rs)
        self.assertNotIn("fftMask", rs)

    def test_envelope_slot_component_suffix_stripped(self):
        cfg = {"envelope": [["fft_mask_plus", 1.0, "add"]]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--envelope fft_mask 1.0 add", rs)

    def test_envelope_slot_snake_case_untouched(self):
        cfg = {"envelope": [["initial_state", 0.1, "add"]]}
        rs = _make().build_runstring(cfg)
        self.assertIn("--envelope initial_state 0.1 add", rs)

    def test_no_legacy_gp_flags(self):
        cfg = {"system": ["gpscalar", "gamma_c", 0.2], "N": [64, 64]}
        rs = _make().build_runstring(cfg)
        for legacy in ("--gammaC", "--gc", "--meff", "--hbarscaled", "--dw"):
            self.assertNotIn(legacy, rs)

    def test_config_is_not_mutated(self):
        cfg = {"system": ["gpscalar", "gamma_c", 0.2], "envelope": ["pulse", 1, "add"]}
        snapshot = dict(cfg)
        _make().build_runstring(cfg)
        self.assertEqual(cfg, snapshot)

    def test_backend_and_gpu(self):
        rs = _make(backend="vulkan", gpu_id=1).build_runstring({})
        self.assertIn("--backend vulkan", rs)
        self.assertIn("--gpu 1", rs)

    def test_headless_disabled(self):
        rs = _make(headless=False).build_runstring({})
        self.assertNotIn("-headless", rs)
        self.assertNotIn("-nosfml", rs)

    def test_path_emitted_once(self):
        rs = _make().build_runstring({})
        self.assertEqual(rs.count("--path"), 1)

    def test_invalid_precision_rejected(self):
        with self.assertRaises(ValueError):
            pyphoenix(precision="fp128")

    def test_invalid_backend_rejected(self):
        with self.assertRaises(ValueError):
            pyphoenix(backend="rocm")


class BinaryDiscoveryTest(unittest.TestCase):
    @staticmethod
    def _bare():
        ph = pyphoenix.__new__(pyphoenix)
        ph.debug = False
        return ph

    def test_prefers_bundle_with_slangc(self):
        with tempfile.TemporaryDirectory() as d:
            plain = os.path.join(d, "a")
            bundle = os.path.join(d, "b")
            os.makedirs(plain)
            os.makedirs(bundle)
            for folder in (plain, bundle):
                for name in ("PHOENIX", "PHOENIX.exe"):
                    open(os.path.join(folder, name), "w").close()
            for name in ("slangc", "slangc.exe"):
                open(os.path.join(bundle, name), "w").close()

            ph = self._bare()
            with mock.patch.object(pyphoenix, "_runs", staticmethod(lambda exe: True)):
                ph.find_binary(d)

            self.assertTrue(ph.have_bin)
            self.assertEqual(os.path.dirname(ph.bin_path), os.path.abspath(bundle))
            self.assertIn(os.path.basename(ph.slangc), ("slangc", "slangc.exe"))

    def test_no_candidates_reports_error(self):
        with tempfile.TemporaryDirectory() as d:
            ph = self._bare()
            ph.find_binary(d)
            self.assertFalse(ph.have_bin)
            self.assertTrue(ph._binary_error)

    def test_explicit_missing_reports_error(self):
        ph = self._bare()
        missing = os.path.join(tempfile.gettempdir(), "PHOENIX_definitely_absent")
        ph.find_binary(None, explicit=missing)
        self.assertFalse(ph.have_bin)
        self.assertIn(missing, ph._binary_error)

    def test_ignores_non_binary_names(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "PHOENIX_dsl_parser_test.exe"), "w").close()
            open(os.path.join(d, "PHOENIX_development_20260101.exe"), "w").close()
            ph = self._bare()
            with mock.patch.object(pyphoenix, "_runs", staticmethod(lambda exe: True)):
                ph.find_binary(d)
            self.assertFalse(ph.have_bin)


if __name__ == "__main__":
    unittest.main()
