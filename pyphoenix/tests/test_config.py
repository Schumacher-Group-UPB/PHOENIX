"""Tests for RunConfig: argv emission, golden legacy runstrings, project policy."""

import json
import os
import unittest
from unittest import mock

from pyphoenix import binary as binary_module
from pyphoenix.binary import Capabilities
from pyphoenix.config import RunConfig, _normalize_envelope_slot

_DATA = os.path.join(os.path.dirname(__file__), "fixtures", "golden_runstrings.json")
with open(_DATA, encoding="utf-8") as _handle:
    GOLDEN = json.load(_handle)


def ex2(history=False):
    grid_size, x_max = 200, 20
    effective_mass = 0.5 * 5.864e-4
    gamma_c = 0.16
    gamma_r = 1.5 * gamma_c
    R = 0.01
    g_c = 6e-6
    g_r = 2 * g_c
    sample_after, window_percent, sampling_rate = 1999.99, 0.5, 0.5
    hbar = 6.582119569e-4
    grid_start = int(grid_size / 2 - grid_size / 2 * window_percent)
    grid_width = int(grid_size * window_percent)
    history_step = 5
    cut_row = grid_start + grid_width // 2
    cut_window = 4096
    config = {
        "N": [grid_size, grid_size],
        "L": [x_max, x_max],
        "tmax": 500,
        "tstep": 0.02,
        "output": {"every": sampling_rate, "unit": "ps",
                   "cuts": {"every": sampling_rate, "unit": "ps"}},
        "boundary": ["periodic", "periodic"],
        "fft": {"every": 1, "unit": "it"},
    }
    config["system"] = ["gpscalar", "gamma_c", gamma_c, "gamma_r", gamma_r, "g_c", g_c,
                        "g_r", g_r, "R", R, "m_eff", effective_mass, "h_bar_s", hbar]
    config["envelope"] = [
        ["pump", "load", "pump_plus.txt", 1, "add", "both"],
        ["initial_state", "load", "pump_plus.txt", 1, "add", "both"],
        ["initial_reservoir", "load", "pump_plus.txt", 1, "add", "both"],
        ["potential", "load", "potential_plus.txt", 1, "add", "both"],
        ["fft_mask", 1.0, "add", 0.2, 0.2, 0, 0, "both", 10, "none", "gauss+local+noDivide"],
    ]
    config["initRandom"] = [1e-7, "random"]
    config["output"] = {"every": sampling_rate, "unit": "ps",
                        "cuts": {"every": sampling_rate, "unit": "ps"},
                        "history": {"every": history_step, "unit": "ps"},
                        "keys": ["psi"]}
    config["trackCut"] = ["psi", "y", cut_row, "tagname", "wave", "tfft", "window",
                          cut_window, "comp", "re"]
    if history:
        config["historyMatrix"] = ["zone", grid_start, grid_start + grid_width,
                                   grid_start, grid_start + grid_width,
                                   "interval", 1, "time", sample_after]
    return config


def ex3(simple_output):
    grid_size, x_max = 500, 200
    effective_mass = 5.6856e-4
    gamma_c = 0.15
    gamma_r = 1.5 * gamma_c
    R, g_c = 0.01, 3e-6
    g_r = 2 * g_c
    deltaLT, g_pm = 0.000025, 0.2 * g_c
    hbar = 6.582119569e-4
    pump_sigma = 12 / (2 ** 0.5)
    config = {
        "N": [grid_size, grid_size],
        "L": [x_max, x_max],
        "tmax": 500,
        "output": {"every": 50, "unit": "ps"},
        "fft": {"every": 5, "unit": "ps"},
        "boundary": ["zero", "zero"],
    }
    config["system"] = ["gptetm", "gamma_c", gamma_c, "gamma_r", gamma_r, "g_c", g_c,
                        "g_r", g_r, "R", R, "delta_LT", deltaLT, "g_pm", g_pm,
                        "m_eff", effective_mass, "h_bar_s", hbar]
    config["envelope"] = [
        ["initial_state", 1, "add", pump_sigma, pump_sigma, 0, 0, "plus", 1, 0, "gauss+noDivide+ring"],
        ["initial_state", 1, "add", pump_sigma, pump_sigma, 0, 0, "minus", 1, -4, "gauss+noDivide+ring"],
        ["pump_plus+pump_minus", 100, "add", pump_sigma, pump_sigma, 0, 0, "both", 1,
         "none gauss+noDivide+ring"],
    ]
    config["initRandom"] = [1e-7, "random"]
    config["output"] = "psi_plus,psi_minus" if simple_output else "all"
    config["threads"] = 2
    return config


def ex4(history_matrix, t_max=2000, pump_amp=4):
    grid_size, x_max = 256, 230.4
    effective_mass = 5.6856e-4
    gamma_c = 0.2
    gamma_r = 1.5 * gamma_c
    R, g_c = 0.015, 6e-6
    g_r = 2 * g_c
    t_step = 0.04
    pump_amp_factor = gamma_c * gamma_r / R
    pump_sigma = 65 * (0.5 ** 0.5)
    hbar = 6.582119569e-4
    config = {
        "N": [grid_size, grid_size],
        "L": [x_max, x_max],
        "tmax": t_max,
        "tstep": t_step,
        "output": {"every": 5, "unit": "ps"},
        "boundary": ["periodic", "periodic"],
        "fft": {"every": 5, "unit": "ps"},
    }
    config["system"] = ["gpscalar", "gamma_c", gamma_c, "gamma_r", gamma_r, "g_c", g_c,
                        "g_r", g_r, "R", R, "m_eff", effective_mass, "h_bar_s", hbar,
                        "stochastic_amplitude", 1]
    config["envelope"] = [
        ["pump", pump_amp * pump_amp_factor, "add", pump_sigma, pump_sigma, 0, 0,
         "plus", 2, "none", "gauss+noDivide"],
    ]
    config["initRandom"] = [1e-7, "random"]
    config["output"] = {"keys": ["psi"]}
    if history_matrix:
        config["output"]["history"] = {"every": 1, "unit": "ps"}
        config["historyMatrix"] = ["zone", 0, grid_size, 0, grid_size, "interval", 1,
                                   "time", t_max / 2]
    config["threads"] = 2
    return config


def _legacy_argv(config):
    cfg = RunConfig.from_dict(config)
    cfg.precision = "fp32"
    cfg.workspace = "/tmp/phoenix_out"
    cfg.headless = True
    return cfg.to_argv("PHOENIX", default_project_none=False)


class GoldenRunstringTest(unittest.TestCase):
    def test_examples_byte_for_byte(self):
        cases = {
            "ex2_plain": ex2(False),
            "ex2_history": ex2(True),
            "ex3_all": ex3(False),
            "ex3_simple": ex3(True),
            "ex4_no_history": ex4(False),
            "ex4_history": ex4(True),
        }
        for name, config in cases.items():
            with self.subTest(name=name):
                self.assertEqual(_legacy_argv(config), GOLDEN[name])

    def test_config_not_mutated(self):
        config = ex2(False)
        snapshot = json.dumps(config, default=str, sort_keys=True)
        _legacy_argv(config)
        self.assertEqual(json.dumps(config, default=str, sort_keys=True), snapshot)


class TypedRunConfigTest(unittest.TestCase):
    def test_inline_system_params(self):
        cfg = RunConfig(system="gpscalar", params={"gamma_c": 0.005, "g_c": 2e-6})
        argv = cfg.to_argv("PHOENIX")
        self.assertIn("--system", argv)
        self.assertEqual(argv[argv.index("--system"):argv.index("--system") + 5],
                         ["--system", "gpscalar", "gamma_c", "0.005", "g_c"])

    def test_envelope_normalization(self):
        # camelCase folds to snake_case; the C1 plus/minus suffix is preserved.
        cfg = RunConfig(system="gptetm",
                        envelope=[["fftMask", 1.0, "add"], ["fft_mask_plus", 1.0, "add"]])
        argv = cfg.to_argv("PHOENIX")
        self.assertIn("fft_mask", argv)
        self.assertNotIn("fftMask", argv)
        self.assertIn("fft_mask_plus", argv)

    def test_typed_analysis_specs(self):
        cfg = RunConfig(system="gpscalar",
                        cuts=[{"matrix": "psi", "axis": "y", "index": 40, "tag": "wave",
                               "tfft": True, "window": 256, "comp": "re"}])
        argv = cfg.to_argv("PHOENIX")
        self.assertIn("--trackCut", argv)
        start = argv.index("--trackCut") + 1
        self.assertEqual(argv[start:start + 10],
                         ["psi", "y", "40", "tagname", "wave", "tfft", "window", "256", "comp", "re"])

    def test_lean_preset(self):
        cfg = RunConfig.lean(["psi"], system="gpscalar")
        argv = cfg.to_argv("PHOENIX")
        self.assertEqual(argv[argv.index("--output"):argv.index("--output") + 2], ["--output", "psi"])
        # Lean also suppresses the startup dump (D-PY-10).
        start = argv.index("--output") + 1
        block = []
        for tok in argv[start:]:
            if tok.startswith("--"):
                break
            block.append(tok)
        self.assertIn("not", block)
        self.assertIn("initial", block)

    def test_output_exact_keyword(self):
        # "exact": True appends the `exactly` keyword to a ps cadence clause, for
        # the global clause and for per-channel overrides alike.
        cfg = RunConfig(system="gpscalar",
                        output={"every": 1, "unit": "ps", "exact": True,
                                "cuts": {"every": 2, "unit": "ps", "exact": True}})
        argv = cfg.to_argv("PHOENIX")
        start = argv.index("--output") + 1
        self.assertEqual(argv[start:start + 4], ["every", "1", "ps", "exactly"])
        ci = argv.index("cuts")
        self.assertEqual(argv[ci:ci + 5], ["cuts", "every", "2", "ps", "exactly"])

    def test_normalize_slot(self):
        self.assertEqual(_normalize_envelope_slot("fftMask"), "fft_mask")
        self.assertEqual(_normalize_envelope_slot("fft_mask_minus"), "fft_mask_minus")
        self.assertEqual(_normalize_envelope_slot("initial_state"), "initial_state")
        self.assertEqual(_normalize_envelope_slot("pump_plus+pump_minus"),
                         "pump_plus+pump_minus")

    def test_cli_shorthands_map_to_valid_keywords(self):
        # A bare `--cli off` is rejected by the binary; map to `progress off`.
        cases = {
            "off": ["progress", "off"],
            "json": ["progress", "json"],
            "live": ["progress", "live"],
            "rich": ["progress", "live"],
            "verbose": ["loglevel", "debug"],
            "mute": ["mute"],
            "loglevel trace logs 5": ["loglevel", "trace", "logs", "5"],
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                argv = RunConfig(system="gpscalar", cli=value).to_argv("PHOENIX")
                start = argv.index("--cli") + 1
                self.assertEqual(argv[start:start + len(expected)], expected)
        self.assertNotIn("--cli", RunConfig(system="gpscalar", cli="auto").to_argv("PHOENIX"))


class ProjectPolicyTest(unittest.TestCase):
    def _caps(self, none):
        return Capabilities(backends=("cuda",), supports_project_none=none)

    def test_none_default_omitted_when_unsupported(self):
        cfg = RunConfig(system="gpscalar")
        with mock.patch.object(binary_module, "capabilities", return_value=self._caps(False)):
            argv = cfg.to_argv("PHOENIX", default_project_none=True)
        self.assertNotIn("--project", argv)

    def test_none_emitted_when_supported(self):
        cfg = RunConfig(system="gpscalar")
        with mock.patch.object(binary_module, "capabilities", return_value=self._caps(True)):
            argv = cfg.to_argv("PHOENIX", default_project_none=True)
        self.assertEqual(argv[-2:], ["--project", "none"])

    def test_explicit_false_requires_support(self):
        cfg = RunConfig(system="gpscalar", project=False)
        with mock.patch.object(binary_module, "capabilities", return_value=self._caps(False)):
            with self.assertRaises(ValueError):
                cfg.to_argv("PHOENIX")

    def test_explicit_full(self):
        cfg = RunConfig(system="gpscalar", project="full")
        argv = cfg.to_argv("PHOENIX")
        self.assertEqual(argv[-4:], ["--project", "export", "profile", "full"])

    def test_import_project_replay(self):
        cfg = RunConfig(system="gpscalar", import_project="run.phoenix", resume=False)
        argv = cfg.to_argv("PHOENIX")
        self.assertEqual(argv[-4:], ["--project", "import", "run.phoenix", "replay"])

    def test_import_project_resume(self):
        cfg = RunConfig(system="gpscalar", import_project="run.phoenix", resume=True)
        argv = cfg.to_argv("PHOENIX")
        self.assertEqual(argv[-4:], ["--project", "import", "run.phoenix", "resume"])


class ValidateTest(unittest.TestCase):
    def test_rejects_unknown_precision(self):
        cfg = RunConfig(system="gpscalar", precision="fp8")
        with mock.patch.object(binary_module, "capabilities",
                               return_value=Capabilities(precisions=("fp32",))):
            with self.assertRaises(ValueError):
                cfg.validate("PHOENIX")

    def test_accepts_known(self):
        cfg = RunConfig(system="gpscalar", precision="fp32", backend="cuda", device=0)
        with mock.patch.object(binary_module, "capabilities",
                               return_value=Capabilities(backends=("cuda",), precisions=("fp32",))):
            cfg.validate("PHOENIX")


if __name__ == "__main__":
    unittest.main()
