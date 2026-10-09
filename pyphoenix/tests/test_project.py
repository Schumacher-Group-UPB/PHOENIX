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
            self.assertEqual(proj.schema_version, 2)
            self.assertEqual(proj.matrix_format, "npy")
            self.assertEqual(set(proj.matrices()), {"wavefunction_plus"})

    def test_ash_and_txt_matrix_formats(self):
        arr = (np.random.rand(8, 8) + 1j * np.random.rand(8, 8)).astype(np.complex128)
        for fmt, ext in (("ash", ".ash"), ("txt", ".txt")):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, f"m_{fmt}.phoenix")
                PhoenixProject.save(
                    path,
                    runstring="--N 8 8",
                    matrices={"wavefunction_plus": arr},
                    profile="config+state",
                    matrix_format=fmt,
                )
                proj = load_phoenix(path)
                self.assertEqual(proj.matrix_format, fmt)
                got = proj.matrices("wavefunction_plus")
                np.testing.assert_allclose(got, arr, rtol=0, atol=0)
                self.assertEqual(got.dtype, np.complex128)
                # The member carries the chosen extension.
                import zipfile
                with zipfile.ZipFile(path) as zf:
                    self.assertIn("matrices/wavefunction_plus" + ext, zf.namelist())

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
            # state.json carries a `resume_ready` flag alongside the clock/RNG.
            self.assertTrue(got.pop("resume_ready"))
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
            self.assertEqual(proj.members["state"], "absent")
            self.assertIsNone(proj.state())
            self.assertEqual(set(proj.matrices()), set())

    def test_execution_mode_and_panels_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "em.phoenix")
            PhoenixProject.save(
                path,
                runstring="--N 8 8",
                matrices={"psi": np.zeros((8, 8), complex)},
                state={"t": 1.0},
                execution_mode="fused",
                panels_json='{"panel": 1}',
                profile="config+state",
            )
            proj = load_phoenix(path)
            # execution_mode parity with the C++ writer.
            self.assertEqual(proj.execution_mode, "fused")
            self.assertEqual(proj.manifest["execution_mode"], "fused")
            # config+state does not carry layout/panels, so the checklist is honest.
            self.assertEqual(proj.manifest["members"]["panels"], "absent")
            self.assertEqual(proj.manifest["members"]["state"], "present")
            self.assertEqual(proj.manifest["members"]["matrices"], ["psi"])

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

    def test_system_definition_round_trip(self):
        from pyphoenix.project import hash_system
        text = "-- System --\nname : gpscalar\nversion : 1\n"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sys.phoenix")
            PhoenixProject.save(
                path,
                runstring="--system gpscalar gamma_c 0.2",
                system_name="gpscalar",
                system_definition=text,
                profile="config-only",
            )
            proj = load_phoenix(path)
            self.assertEqual(proj.system_name, "gpscalar")
            self.assertEqual(proj.system_definition, text)
            self.assertEqual(proj.system_hash, hash_system(text))
            # The manifest records the member as present.
            self.assertEqual(proj.manifest["members"]["system_definition"], "present")
            self.assertEqual(proj.manifest["system"]["definition"], "present")
            # The hash matches the C++ FNV-1a implementation.
            self.assertEqual(hash_system(""), "cbf29ce484222325")
            self.assertEqual(hash_system("a"), "af63dc4c8601ec8c")

    def test_no_system_definition(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "nosys.phoenix")
            PhoenixProject.save(path, runstring="--system gpscalar", profile="config-only")
            proj = load_phoenix(path)
            self.assertEqual(proj.system_name, "")
            self.assertIsNone(proj.system_definition)
            self.assertEqual(proj.manifest["members"]["system_definition"], "absent")


if __name__ == "__main__":
    unittest.main()
