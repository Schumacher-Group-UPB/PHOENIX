"""Tests for the C1 ``--system`` / ``--envelope`` runstring emission.

These exercise ``pyphoenix.pyphoenix.build_runstring`` without launching the
solver: a bare instance is created with ``__new__`` and the fields the builder
reads are set directly.
"""

import unittest

from pyphoenix.pyphoenix import pyphoenix


def _make(system=None, tetm=False, precision="fp32"):
    ph = pyphoenix.__new__(pyphoenix)
    ph.bin_path = "/opt/phoenix/PHOENIX"
    ph.result_path = "/tmp/phoenix_out"
    ph.precision = precision
    ph.sfml = False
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
        self.assertIn("-nosfml", rs)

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


if __name__ == "__main__":
    unittest.main()
