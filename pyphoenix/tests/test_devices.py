"""Tests for pyphoenix.devices parsing and scheduling."""

import importlib
import unittest
import warnings
from unittest import mock

from pyphoenix.binary import Capabilities

devices_module = importlib.import_module("pyphoenix.devices")

_DEVICES_TEXT = """\
   | Available compute devices  (select with --backend <name> --gpu <index>)
   | CUDA devices:
   |   0 - NVIDIA GeForce RTX 3070 Ti (48 SMs, 8191 MiB VRAM)  [selected]
   |   1 - NVIDIA GeForce RTX 2080 (40 SMs, 8192 MiB VRAM)
   | Vulkan devices:
   |   0 - NVIDIA GeForce RTX 3070 Ti (discrete GPU, Vulkan 1.4.341, fp32 + fp64 + fp16)  [selected]
   |   1 - llvmpipe (software, Vulkan 1.3, fp32)
"""


def _caps():
    return Capabilities(backends=("cuda", "vulkan"), raw=_DEVICES_TEXT,
                        supports_list_devices=False)


class DeviceParseTest(unittest.TestCase):
    def _patch(self):
        return mock.patch.object(devices_module, "capabilities", return_value=_caps())

    def test_parses_all_devices(self):
        with self._patch():
            found = devices_module.devices()
        self.assertEqual(len(found), 4)
        cuda0 = found[0]
        self.assertEqual((cuda0.backend, cuda0.index), ("cuda", 0))
        self.assertEqual(cuda0.name, "NVIDIA GeForce RTX 3070 Ti")
        self.assertIn("48 SMs", cuda0.description)
        self.assertTrue(cuda0.selected)
        self.assertFalse(found[1].selected)

    def test_filters_by_backend(self):
        with self._patch():
            found = devices_module.devices(backend="vulkan")
        self.assertEqual([d.index for d in found], [0, 1])
        self.assertTrue(all(d.backend == "vulkan" for d in found))

    def test_pick_devices(self):
        with self._patch():
            self.assertEqual(devices_module.pick_devices(2, backend="cuda"), [0, 1])

    def test_pick_devices_cycles_with_warning(self):
        with self._patch():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                picked = devices_module.pick_devices(5, backend="cuda")
        self.assertEqual(picked, [0, 1, 0, 1, 0])
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_delegates(self):
        with self._patch():
            self.assertEqual(devices_module.backends(), ("cuda", "vulkan"))


if __name__ == "__main__":
    unittest.main()
