"""Tests for pyphoenix.sweep (M3): grid expansion, parallel execution, scheduling.

A fake PHOENIX executable (a Windows ``.cmd`` or a POSIX script wrapping a small
Python program) records its argv/environment and writes a matrix so the whole
process-pool path is exercised without a GPU.
"""

import json
import os
import stat
import sys
import tempfile
import time
import unittest

from pyphoenix.config import RunConfig
from pyphoenix.sweep import Sweep, SweepResult, parameter_sweep, run_many


def _has_xarray():
    try:
        import xarray  # noqa: F401
        return True
    except ImportError:
        return False


_FAKE_PY = r'''
import json
import os
import sys
import time


def _opts(argv):
    out = {}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[token] = argv[i + 1]
        i += 1
    return out


def main(argv):
    if "--help" in argv:
        print("Compiled into this binary: cuda, vulkan.")
        print("fp16 fp32 fp64")
        return 0

    opts = _opts(argv)
    path = opts.get("--path", ".")
    os.makedirs(path, exist_ok=True)

    counter = os.path.join(path, "attempts")
    attempts = 0
    if os.path.isfile(counter):
        try:
            attempts = int(open(counter).read().strip() or "0")
        except ValueError:
            attempts = 0
    attempts += 1
    with open(counter, "w") as handle:
        handle.write(str(attempts))

    gate = opts.get("--gate")
    if gate:
        count = int(opts.get("--gate-count", "2"))
        with open(gate, "a") as handle:
            handle.write(str(os.getpid()) + "\n")
        deadline = time.time() + 25.0
        got = 0
        while time.time() < deadline:
            try:
                got = len([line for line in open(gate).read().splitlines() if line.strip()])
            except OSError:
                got = 0
            if got >= count:
                break
            time.sleep(0.03)
        if got < count:
            return 99

    if "--fail-always" in argv:
        return 2
    if "--fail-until" in argv:
        limit = int(argv[argv.index("--fail-until") + 1])
        if attempts <= limit:
            return 2

    start = time.time()
    time.sleep(float(opts.get("--sleep", "0.05")))
    end = time.time()

    with open(os.path.join(path, "scalar.txt"), "w") as handle:
        handle.write("index t\n0 0.0\n1 0.5\n")
    with open(os.path.join(path, "wavefunction_plus.txt"), "w") as handle:
        handle.write("# SIZE 2 2 LX 1 LY 1 DX 1 DY 1 TIME 0.5 :: PHOENIX_ MATRIX\n1 0\n0 1\n")
    with open(os.path.join(path, "meta.json"), "w") as handle:
        json.dump({
            "argv": argv,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": opts.get("--gpu"),
            "start": start,
            "end": end,
            "pid": os.getpid(),
        }, handle)
    print("T = 0.5")
    print("Time per ps: 0.01")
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


def _base(**over):
    config = {"system": ["gpscalar", "gamma_c", 0.15, "R", 0.01],
              "N": [8, 8], "L": [10, 10], "tmax": 1}
    config.update(over)
    return config


def _base_typed(extra=None):
    return RunConfig(system=["gpscalar", "gamma_c", 0.15, "R", 0.01],
                     N=[8, 8], L=[10, 10], tmax=1, extra=list(extra or []))


def _meta(workspace, job_id):
    with open(os.path.join(workspace, job_id, "meta.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _attempts(workspace, job_id):
    path = os.path.join(workspace, job_id, "attempts")
    if not os.path.isfile(path):
        return 0
    return int(open(path, encoding="utf-8").read().strip() or "0")


class GridExpansionTest(unittest.TestCase):
    def test_cartesian_count_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"system.gamma_c": [0.1, 0.2, 0.3],
                                              "tmax": [1, 2]},
                                    workspace=d, devices=[0], dry_run=True, progress=False)
            self.assertEqual(len(sweep.jobs), 6)
            self.assertEqual([j.id for j in sweep.jobs],
                             ["%04d" % i for i in range(1, 7)])
            by_hash = {j.assignments["tmax"]: j for j in sweep.jobs
                       if j.assignments["system.gamma_c"] == 0.1}
            self.assertEqual([by_hash[1].id, by_hash[2].id], ["0001", "0002"])
            for job in sweep.jobs:
                self.assertTrue(os.path.basename(job.path).endswith(job.id))
                self.assertEqual(job.config.workspace, job.path)

    def test_system_list_and_name_form(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"system.gamma_c": [0.2]},
                                    workspace=d, devices=[0], dry_run=True, progress=False)
            argv = sweep.jobs[0].config.to_argv("PHOENIX")
            self.assertEqual(argv[argv.index("gamma_c") + 1], "0.2")
            typed = RunConfig(system="gpscalar")
            sweep2 = parameter_sweep(typed, {"system.gamma_c": [0.3]},
                                     workspace=d, devices=[0], dry_run=True, progress=False)
            self.assertEqual(sweep2.jobs[0].config.params["gamma_c"], 0.3)

    def test_envelope_scalar_and_full_block(self):
        base = _base(envelope=[["pump", 100, "add", "both"],
                               ["initial_state", 1, "add", "both"]])
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(base, {"envelope.pump": [50, 200]},
                                    workspace=d, devices=[0], dry_run=True, progress=False)
            first = sweep.jobs[0].config.to_argv("PHOENIX")
            self.assertEqual(first[first.index("pump") + 1], "50")
            full = parameter_sweep(base, {"envelope.pump": [["pump", 7, "add", "plus"]]},
                                   workspace=d, devices=[0], dry_run=True, progress=False)
            argv = full.jobs[0].config.to_argv("PHOENIX")
            self.assertEqual(argv[argv.index("pump") + 1:argv.index("pump") + 4],
                             ["7", "add", "plus"])

    def test_group_keeps_axes_in_lockstep(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"system.gamma_c": [0.1, 0.2],
                                              "system.R": [1, 2]},
                                    workspace=d, group=True, devices=[0],
                                    dry_run=True, progress=False)
            self.assertEqual(len(sweep.jobs), 2)
            self.assertEqual(sweep.jobs[0].assignments,
                             {"system.gamma_c": 0.1, "system.R": 1})
            with self.assertRaises(ValueError):
                parameter_sweep(_base(), {"system.gamma_c": [0.1, 0.2], "system.R": [1]},
                                workspace=d, group=True, devices=[0],
                                dry_run=True, progress=False)

    def test_dict_value_applied_together(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(
                _base(),
                {"system": [{"gamma_c": 0.1, "R": 1}, {"gamma_c": 0.2, "R": 2}]},
                workspace=d, devices=[0], dry_run=True, progress=False)
            self.assertEqual(len(sweep.jobs), 2)
            argv = sweep.jobs[1].config.to_argv("PHOENIX")
            self.assertEqual(argv[argv.index("gamma_c") + 1], "0.2")
            self.assertEqual(argv[argv.index("R") + 1], "2")

    def test_nested_output_path(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(output={"every": 5, "unit": "ps"}),
                                    {"output.every": [1, 2]},
                                    workspace=d, devices=[0], dry_run=True, progress=False)
            argv = sweep.jobs[0].config.to_argv("PHOENIX")
            self.assertEqual(argv[argv.index("--output") + 1:argv.index("--output") + 3],
                             ["every", "1"])

    def test_callable_evaluated_once(self):
        calls = []

        def axis():
            calls.append(1)
            return [1, 2]

        with tempfile.TemporaryDirectory() as d:
            parameter_sweep(_base(), {"tmax": axis}, workspace=d, devices=[0],
                            dry_run=True, progress=False)
            self.assertEqual(len(calls), 1)

    def test_lean_output_token(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"tmax": [1]}, workspace=d, devices=[0],
                                    dry_run=True, progress=False)
            argv = sweep.jobs[0].config.to_argv("PHOENIX")
            self.assertEqual(argv[argv.index("--output") + 1], "psi")

    def test_preview_returns_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"tmax": [1, 2]}, workspace=d,
                                    devices=[0], dry_run=True, progress=False)
            self.assertEqual(len(sweep.preview()), 2)

    def test_unknown_path_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                parameter_sweep(_base(), {"nope.nope": [1]}, workspace=d, devices=[0],
                                dry_run=True, progress=False)

    def test_cli_spelling_translation(self):
        # `init` must reach the wire as `--initRandom`, not `--init`.
        with tempfile.TemporaryDirectory() as d:
            sweep = parameter_sweep(_base(), {"init": [1e-7]}, workspace=d,
                                    devices=[0], dry_run=True, progress=False)
            argv = sweep.jobs[0].config.to_argv("PHOENIX")
            self.assertIn("--initRandom", argv)
            self.assertNotIn("--init", argv)

    def test_reserved_paths_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for key in ("path", "workspace", "name"):
                with self.assertRaises(ValueError):
                    parameter_sweep(_base(), {key: ["x"]}, workspace=d, devices=[0],
                                    dry_run=True, progress=False)

    def test_empty_run_many_does_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = run_many([], workspace=d, devices=[0], dry_run=True, progress=False)
            self.assertEqual(len(sweep.jobs), 0)
            self.assertEqual(sweep.preview(), [])


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.binary = _make_fake(self.dir)

    def test_sequential_run_collects_results(self):
        ws = os.path.join(self.dir, "seq")
        sweep = parameter_sweep(_base(), {"system.gamma_c": [0.1, 0.2]},
                                workspace=ws, binary=self.binary, devices=[0],
                                workers=1, progress=False)
        result = sweep.result
        self.assertIsInstance(result, SweepResult)
        self.assertEqual(len(result.ok), 2)
        self.assertEqual(len(result.failed), 0)
        self.assertTrue(os.path.isfile(os.path.join(ws, "0001", "wavefunction_plus.txt")))
        self.assertEqual(result.load("0001", query="wavefunction").shape, (2, 2))
        # Every run recorded in the workspace manifest (for resume).
        self.assertIn("manifest.json", os.listdir(ws))

    def test_parallel_runs_overlap(self):
        gate = os.path.join(self.dir, "gate.txt")
        cfg = _base_typed(["--gate", gate, "--gate-count", "2", "--sleep", "0.2"])
        ws = os.path.join(self.dir, "par")
        sweep = parameter_sweep(cfg, {"system.gamma_c": [0.1, 0.2]},
                                workspace=ws, binary=self.binary, devices=[0, 1],
                                workers=2, progress=False)
        self.assertEqual(len(sweep.result.ok), 2, [r.error for r in sweep.result.runs])
        first, second = _meta(ws, "0001"), _meta(ws, "0002")
        self.assertLess(max(first["start"], second["start"]),
                        min(first["end"], second["end"]))

    def test_device_round_robin(self):
        ws = os.path.join(self.dir, "dev")
        sweep = parameter_sweep(_base(), {"tmax": [1, 2, 3, 4]},
                                workspace=ws, binary=self.binary, devices=[0, 1],
                                workers=2, progress=False)
        self.assertEqual(len(sweep.result.ok), 4)
        self.assertEqual([j.device for j in sweep.jobs], [0, 1, 0, 1])
        # Each worker is isolated to one physical device (CUDA_VISIBLE_DEVICES)
        # and therefore addresses it as local ordinal 0.
        for job_id, physical in (("0001", "0"), ("0002", "1"),
                                 ("0003", "0"), ("0004", "1")):
            meta = _meta(ws, job_id)
            self.assertEqual(meta["cuda_visible_devices"], physical)
            self.assertEqual(meta["gpu"], "0")

    def test_resume_skips_completed(self):
        ws = os.path.join(self.dir, "resume")
        grid = {"tmax": [1, 2]}
        parameter_sweep(_base(), grid, workspace=ws, binary=self.binary, devices=[0],
                        workers=1, progress=False)
        before = _attempts(ws, "0001") + _attempts(ws, "0002")
        second = parameter_sweep(_base(), grid, workspace=ws, binary=self.binary,
                                 devices=[0], workers=1, resume=True, progress=False)
        after = _attempts(ws, "0001") + _attempts(ws, "0002")
        self.assertEqual(before, after)
        self.assertEqual(len(second.result.ok), 2)

    def test_retries_recover_transient_failure(self):
        ws = os.path.join(self.dir, "retry")
        sweep = parameter_sweep(_base_typed(["--fail-until", "1"]), {"tmax": [1]},
                                workspace=ws, binary=self.binary, devices=[0],
                                workers=1, retries=1, progress=False)
        run = sweep.result.runs[0]
        self.assertTrue(run.ok, run.error)
        self.assertEqual(run.attempts, 2)

    def test_max_failures_aborts(self):
        ws = os.path.join(self.dir, "failfast")
        sweep = parameter_sweep(_base_typed(["--fail-always"]), {"tmax": [1, 2, 3]},
                                workspace=ws, binary=self.binary, devices=[0],
                                workers=1, max_failures=1, progress=False)
        self.assertTrue(sweep.result.cancelled)
        self.assertEqual(len(sweep.result.failed), 1)
        self.assertEqual(len(sweep.result.cancelled_jobs), 2)

    def test_max_failures_parallel_does_not_run_everything(self):
        # Regression: a materialised tqdm iterator used to consume every future
        # before the failure check, running all jobs despite max_failures=1.
        ws = os.path.join(self.dir, "failfast_par")
        sweep = parameter_sweep(_base_typed(["--fail-always"]),
                                {"tmax": [1, 2, 3, 4]},
                                workspace=ws, binary=self.binary, devices=[0, 1],
                                workers=2, max_failures=1, progress=True)
        attempted = sum(_attempts(ws, j.id) for j in sweep.jobs)
        self.assertLessEqual(attempted, 2)
        self.assertGreaterEqual(len(sweep.result.cancelled_jobs), 2)

    def test_raise_on_error(self):
        ws = os.path.join(self.dir, "raise")
        with self.assertRaises(RuntimeError):
            parameter_sweep(_base_typed(["--fail-always"]), {"tmax": [1]},
                            workspace=ws, binary=self.binary, devices=[0],
                            workers=1, raise_on_error=True, progress=False)

    def test_dry_run_launches_nothing(self):
        ws = os.path.join(self.dir, "dry")
        sweep = parameter_sweep(_base(), {"tmax": [1, 2]}, workspace=ws,
                                binary=self.binary, devices=[0], dry_run=True,
                                progress=False)
        self.assertIsInstance(sweep, Sweep)
        self.assertIsNone(sweep.result)
        self.assertFalse(os.path.exists(os.path.join(ws, "0001")))
        self.assertFalse(os.path.exists(os.path.join(ws, "0002")))

    def test_run_many(self):
        ws = os.path.join(self.dir, "many")
        configs = [RunConfig(system="gpscalar", N=[8, 8], L=[10, 10], tmax=t, seed=s)
                   for t, s in ((1, 11), (2, 22))]
        sweep = run_many(configs, workspace=ws, binary=self.binary, devices=[0],
                         workers=1, tags=[{"kind": "mc"}, {"kind": "mc"}],
                         progress=False)
        self.assertEqual(len(sweep.result.ok), 2)
        self.assertEqual(sweep.result.runs[0].tags.get("kind"), "mc")


class ResultCollectionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.binary = _make_fake(self.dir)
        self.ws = os.path.join(self.dir, "out")
        self.sweep = parameter_sweep(_base(), {"system.gamma_c": [0.1, 0.2]},
                                     workspace=self.ws, binary=self.binary,
                                     devices=[0], workers=1, progress=False)
        self.result = self.sweep.result

    def test_failures_alias(self):
        self.assertEqual(self.result.failures, self.result.failed)

    def test_dataframe_has_swept_coordinate(self):
        frame = self.result.to_dataframe()
        self.assertIn("system__gamma_c", frame.columns)
        self.assertEqual(len(frame), 2)

    def test_tags_frame(self):
        frame = self.result.tags_frame
        self.assertIn("system__gamma_c", frame.columns)

    def test_scalar_stacks_over_jobs(self):
        series = self.result.scalar()
        # xarray is optional; the dict fallback still stacks over the job dim.
        if hasattr(series, "dims"):
            self.assertIn("t", series)
            self.assertEqual(series["t"].shape, (2, 2))
        else:
            self.assertEqual(series["t"].shape, (2, 2))

    def test_ensemble_aggregates(self):
        ensemble = self.result.ensemble(name="wavefunction")
        self.assertEqual(len(ensemble), 2)
        self.assertEqual(ensemble.mean().data.shape, (2, 2))

    def test_save_load_round_trip(self):
        path = self.result.save(os.path.join(self.dir, "sweep"))
        loaded = SweepResult.open(path)
        self.assertEqual([r.id for r in loaded.runs], ["0001", "0002"])
        self.assertIn("system.gamma_c", loaded.grid_axes)

    @unittest.skipUnless(_has_xarray(), "xarray not installed")
    def test_ds_has_coordinates(self):
        ds = self.result.ds
        self.assertIn("system__gamma_c", ds.coords)
        self.assertEqual(list(ds["system__gamma_c"].values), [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
