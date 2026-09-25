"""Tests for pyphoenix.binary discovery and capability parsing."""

import os
import tempfile
import unittest
from unittest import mock

from pyphoenix import binary as binary_module

_HELP = """\
   | --backend <string> (restart required)
   |     Compute backend (compile-time activated). Compiled into this binary:
   |     cuda, vulkan.
   |     Default is 'cuda'
   | --precision <string>
   |     fp16 / fp32 / fp64 ceiling
   | --rngEngine <string>
   |     'philox' ... 'curand' only on CUDA
   | System: gpscalar
   | Available compute devices  (select with --backend <name> --gpu <index>)
   | CUDA devices:
   |   0 - NVIDIA GeForce RTX 3070 Ti (48 SMs, 8191 MiB VRAM)  [selected]
   | Vulkan devices:
   |   0 - NVIDIA GeForce RTX 3070 Ti (discrete GPU, Vulkan 1.4.341, fp32 + fp64 + fp16)  [selected]
"""

_HELP_NONE = _HELP + """\
   | --project
   |     import <file> [resume / replay]
   |     none          Suppress the end-of-run project export
"""


class CapabilitiesParseTest(unittest.TestCase):
    def test_parses_backends_precisions_rng_systems(self):
        caps = binary_module._parse_capabilities(_HELP)
        self.assertEqual(caps.backends, ("cuda", "vulkan"))
        self.assertEqual(set(caps.precisions), {"fp16", "fp32", "fp64"})
        self.assertEqual(set(caps.rng_engines), {"philox", "curand"})
        self.assertIn("gpscalar", caps.systems)
        self.assertFalse(caps.supports_project_none)
        self.assertFalse(caps.supports_list_devices)

    def test_detects_project_none_and_list_devices(self):
        text = _HELP_NONE + "   | --list-devices\n   |     Print devices\n"
        caps = binary_module._parse_capabilities(text)
        self.assertTrue(caps.supports_project_none)
        self.assertTrue(caps.supports_list_devices)

    def test_capabilities_cached_per_path(self):
        binary_module._clear_cache()
        info = binary_module.BinaryInfo(path="C:/nope/PHOENIX.exe")
        with mock.patch.object(binary_module, "_help_text", return_value=_HELP) as probe:
            first = binary_module.capabilities(info)
            second = binary_module.capabilities(info)
        self.assertIs(first, second)
        self.assertEqual(probe.call_count, 1)


class DiscoveryTest(unittest.TestCase):
    def test_prefers_bundle_with_slangc(self):
        with tempfile.TemporaryDirectory() as d:
            plain = os.path.join(d, "a")
            bundle = os.path.join(d, "b")
            os.makedirs(plain)
            os.makedirs(bundle)
            for folder in (plain, bundle):
                open(os.path.join(folder, "PHOENIX"), "w").close()
            open(os.path.join(bundle, "slangc"), "w").close()
            with mock.patch.object(binary_module, "_runs", staticmethod(lambda exe: True)):
                info = binary_module.find_binary(d)
            self.assertEqual(os.path.dirname(info.path), os.path.abspath(bundle))
            self.assertIn(os.path.basename(info.slangc), ("slangc", "slangc.exe"))

    def test_explicit_missing_raises(self):
        missing = os.path.join(tempfile.gettempdir(), "PHOENIX_definitely_absent_xyz")
        with self.assertRaises(binary_module.BinaryNotFoundError):
            binary_module.find_binary(explicit=missing)

    def test_no_candidates_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(binary_module.BinaryNotFoundError):
                binary_module.find_binary(d)

    def test_ignores_non_binary_names(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "PHOENIX_dsl_parser_test.exe"), "w").close()
            open(os.path.join(d, "PHOENIX_development_20260101.exe"), "w").close()
            with mock.patch.object(binary_module, "_runs", staticmethod(lambda exe: True)):
                with self.assertRaises(binary_module.BinaryNotFoundError):
                    binary_module.find_binary(d)


if __name__ == "__main__":
    unittest.main()
