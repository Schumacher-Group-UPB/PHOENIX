"""Light round-trip tests for pyphoenix.project (.phoenix archive I/O)."""

import os
import tempfile
import unittest

import numpy as np

from pyphoenix.project import PhoenixProject, load_phoenix


class PhoenixProjectRoundTripTest(unittest.TestCase):
    def test_complex_round_trip(self):
        arr = (np.random.rand(32, 64) + 1j * np.random.rand(32, 64)).astype(np.complex128)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.phoenix")
            PhoenixProject.save(
                path,
                runstring="--N 64 32",
                matrices={"wavefunction_plus": arr},
                profile="config+state",
            )
            proj = load_phoenix(path)
            got = proj.matrices("wavefunction_plus")
            np.testing.assert_array_equal(got, arr)
            self.assertEqual(got.dtype, np.complex128)
            self.assertEqual(proj.runstring, "--N 64 32")
            self.assertEqual(proj.profile, "config+state")
            self.assertEqual(proj.grid["N"], [64, 32])
            self.assertEqual(proj.schema_version, 1)
            self.assertEqual(set(proj.matrices()), {"wavefunction_plus"})

    def test_real_dtype_preserved(self):
        arr = np.random.rand(16, 16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.phoenix")
            PhoenixProject.save(
                path,
                matrices={"potential": arr},
                precision="fp32",
                profile="config+state",
            )
            got = load_phoenix(path).matrices("potential")
            np.testing.assert_array_equal(got, arr)
            self.assertEqual(got.dtype, np.float32)

    def test_state_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.phoenix")
            state = {"t": 12.5, "dt": 0.05, "iteration": 250,
                     "rng": {"engine": "philox", "seed": 42, "step": 250}}
            PhoenixProject.save(path, runstring="--tmax 100",
                                state=state, profile="config+state")
            proj = load_phoenix(path)
            got = proj.state()
            self.assertEqual(got, state)

    def test_config_only_has_no_matrices_or_state(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.phoenix")
            PhoenixProject.save(path, runstring="--tmax 5",
                                matrices={"wavefunction_plus": np.zeros((8, 8))},
                                state={"t": 1.0},
                                profile="config-only")
            proj = load_phoenix(path)
            self.assertEqual(proj.profile, "config-only")
            self.assertEqual(proj.members["matrices"], [])
            self.assertIsNone(proj.state())
            self.assertEqual(set(proj.matrices()), set())

    def test_full_snapshot_round_trip(self):
        snap = np.arange(12, dtype=np.float64).reshape(3, 4)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.phoenix")
            PhoenixProject.save(
                path,
                runstring="--N 4 3",
                matrices={"wavefunction_plus": np.zeros((3, 4), complex)},
                snapshots=[{"id": "0001", "label": "t=1", "time": 1.0,
                            "matrices": {"wavefunction_plus": snap}}],
                profile="full",
            )
            proj = load_phoenix(path)
            snapshots = proj.snapshots()
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0]["label"], "t=1")
            np.testing.assert_array_equal(snapshots[0]["matrices"]["wavefunction_plus"], snap)

    def test_newer_schema_rejected(self):
        import json
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "new.phoenix")
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("manifest.json", json.dumps({"schema_version": 99}))
                zf.writestr("config.runstring", "--N 8 8")
            with self.assertRaises(ValueError):
                load_phoenix(path)


if __name__ == "__main__":
    unittest.main()
