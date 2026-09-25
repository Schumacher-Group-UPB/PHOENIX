"""Tests for Simulation / RunHandle / RunResult.

A fake PHOENIX executable (a Windows ``.cmd`` or a POSIX script) prints progress
and writes a matrix so the full launch path can be exercised without a GPU.
"""

import os
import stat
import subprocess
import sys
import tempfile
import unittest

from pyphoenix.config import RunConfig
from pyphoenix.runner import RunHandle, Simulation

_FAKE_PY = '''\
import os
import sys


def main(argv):
    if "--help" in argv:
        print("Compiled into this binary: cuda, vulkan.")
        return 0
    path = "."
    for i, arg in enumerate(argv):
        if arg == "--path" and i + 1 < len(argv):
            path = argv[i + 1]
    os.makedirs(path, exist_ok=True)
    print("Current System: gpscalar")
    print("T = 0.5")
    with open(os.path.join(path, "scalar.txt"), "w", encoding="utf-8") as fh:
        fh.write("index t\\n0 0\\n1 0.5\\n")
    with open(os.path.join(path, "wavefunction_plus.txt"), "w", encoding="utf-8") as fh:
        fh.write("# SIZE 2 2 LX 1 LY 1 DX 1 DY 1 TIME 0.5 :: PHOENIX_ MATRIX\\n1 0\\n0 1\\n")
    print("Time per ps: 0.01")
    print("Runtime: 0.5")
    if "--fail" in argv:
        return 2
    return 0


sys.exit(main(sys.argv[1:]))
'''


def _make_fake(tmpdir):
    script = os.path.join(tmpdir, "fake_phoenix.py")
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(_FAKE_PY)
    if os.name == "nt":
        launcher = os.path.join(tmpdir, "PHOENIX_fake.cmd")
        with open(launcher, "w", encoding="utf-8") as handle:
            handle.write('@"%s" "%s" %%*\n' % (sys.executable, script))
    else:
        launcher = os.path.join(tmpdir, "PHOENIX_fake")
        with open(launcher, "w", encoding="utf-8") as handle:
            handle.write('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, script))
        os.chmod(launcher, os.stat(launcher).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return launcher


class _FakePopen:
    """A minimal Popen double for RunHandle lifecycle tests."""

    def __init__(self, lines, rc=0, hang=False):
        self.stdout = iter(lines)
        self.stderr = iter([])
        self._rc = rc
        self._hang = hang
        self.terminated = False

    def poll(self):
        return None if self._hang else self._rc

    def wait(self, timeout=None):
        if self._hang:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0)
        return self._rc

    def terminate(self):
        self.terminated = True
        self._hang = False

    def kill(self):
        self.terminated = True
        self._hang = False


class RunHandleTest(unittest.TestCase):
    def _handle(self, tmpdir, lines, rc=0, hang=False, record=False):
        cfg = RunConfig(system="gpscalar", N=[4, 4], workspace=tmpdir)
        return RunHandle(_FakePopen(lines, rc=rc, hang=hang), cfg,
                         ["PHOENIX", "--system", "gpscalar"], tmpdir, binary=None,
                         doprint=False, record=record)

    def test_wait_builds_result_and_parses_progress(self):
        with tempfile.TemporaryDirectory() as d:
            handle = self._handle(d, ["Current System: gpscalar\n", "T = 0.5\n",
                                      "Time per ps: 0.01\n"])
            result = handle.wait()
            self.assertTrue(result.ok)
            self.assertEqual(result.returncode, 0)
            self.assertIn("Current System", result.stdout)
            self.assertEqual(handle.progress.get("t"), 0.5)

    def test_nonzero_rc_raises_for_status(self):
        with tempfile.TemporaryDirectory() as d:
            result = self._handle(d, ["boom\n"], rc=2).wait()
            self.assertFalse(result.ok)
            with self.assertRaises(RuntimeError):
                result.raise_for_status()

    def test_cancel_terminates(self):
        with tempfile.TemporaryDirectory() as d:
            handle = self._handle(d, [], hang=True)
            self.assertIsNone(handle.poll())
            handle.cancel(grace=0.1)
            self.assertTrue(handle._process.terminated)


class SimulationTest(unittest.TestCase):
    def test_blocking_run_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            binary = _make_fake(d)
            sim = Simulation(binary=binary, workspace=os.path.join(d, "out"), debug=False)
            result = sim.run({"system": "gpscalar", "N": [4, 4]}, check=True, doprint=False)
            self.assertTrue(result.ok, result.stderr)
            self.assertTrue(os.path.isfile(os.path.join(result.path, "wavefunction_plus.txt")))
            self.assertEqual(result.load("wavefunction").shape, (2, 2))
            self.assertIn("scalar.txt", os.listdir(result.path))

    def test_start_wait_and_progress_callback(self):
        with tempfile.TemporaryDirectory() as d:
            binary = _make_fake(d)
            sim = Simulation(binary=binary, workspace=os.path.join(d, "out"))
            samples = []
            handle = sim.start({"system": "gpscalar", "N": [4, 4]}, check=True,
                               doprint=False, progress=samples.append)
            result = handle.wait()
            self.assertTrue(result.ok)
            self.assertTrue(samples)

    def test_failing_run(self):
        with tempfile.TemporaryDirectory() as d:
            binary = _make_fake(d)
            sim = Simulation(binary=binary, workspace=os.path.join(d, "out"))
            cfg = RunConfig(system="gpscalar", N=[4, 4], extra=["--fail"])
            result = sim.run(cfg, check=False, doprint=False)
            self.assertEqual(result.returncode, 2)
            with self.assertRaises(RuntimeError):
                result.raise_for_status()

    def test_default_no_project_token(self):
        with tempfile.TemporaryDirectory() as d:
            binary = _make_fake(d)
            sim = Simulation(binary=binary, workspace=os.path.join(d, "out"))
            cfg = sim._build_config({"system": "gpscalar", "N": [4, 4]})
            argv = cfg.to_argv(sim.binary(), default_project_none=(cfg.project is None))
            self.assertNotIn("--project", argv)


if __name__ == "__main__":
    unittest.main()
