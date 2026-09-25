"""Tests for the resumable Workspace manifest."""

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

from pyphoenix.config import RunConfig
from pyphoenix.manifest import RunRecord, Workspace, config_hash


class _Result:
    def __init__(self, config, returncode=0, path=""):
        self.config = config
        self.returncode = returncode
        self.path = path
        self.runstring = config.runstring("PHOENIX")
        self.started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.finished = datetime(2026, 1, 1, 0, 0, 12, tzinfo=timezone.utc)
        self.duration = 12.0
        self.system = "gpscalar"
        self.precision = "fp32"
        self.backend = "cuda"
        self.device = 0
        self.tags = {"batch": 1}


class ConfigHashTest(unittest.TestCase):
    def test_ignores_path_and_name(self):
        a = RunConfig(system="gpscalar", N=[64, 64], workspace="/a", name="x")
        b = RunConfig(system="gpscalar", N=[64, 64], workspace="/b", name="y")
        self.assertEqual(config_hash(a), config_hash(b))

    def test_changes_with_physics(self):
        a = RunConfig(system="gpscalar", N=[64, 64])
        b = RunConfig(system="gpscalar", N=[128, 128])
        self.assertNotEqual(config_hash(a), config_hash(b))


class WorkspaceTest(unittest.TestCase):
    def test_record_find_completed_reset(self):
        config = RunConfig(system="gpscalar", N=[64, 64])
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            self.assertEqual(ws.completed(), set())
            record = ws.record(_Result(config, path=d))
            self.assertEqual(record.status, "done")
            self.assertIn(config_hash(config), ws.completed())
            self.assertEqual(ws.find(config).id, record.id)
            self.assertEqual(len(ws.runs), 1)

            # Resume path: a fresh Workspace sees the persisted record.
            ws2 = Workspace(d)
            self.assertIn(config_hash(config), ws2.completed())

            ws2.reset()
            self.assertEqual(ws2.completed(), set())
            self.assertFalse(os.path.exists(os.path.join(d, "manifest.json")))

    def test_failed_run_not_completed(self):
        config = RunConfig(system="gpscalar", N=[64, 64])
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.record(_Result(config, returncode=1, path=d))
            self.assertEqual(ws.completed(), set())
            self.assertEqual(ws.runs[0].status, "failed")

    def test_atomic_write_survives_failed_replace(self):
        config = RunConfig(system="gpscalar", N=[64, 64])
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.record(_Result(config, path=d))
            before = Workspace(d).completed()
            with mock.patch("pyphoenix.manifest.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ws.record(_Result(RunConfig(system="gpscalar", N=[128, 128]), path=d))
            self.assertEqual(Workspace(d).completed(), before)

    def test_corrupt_manifest_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as handle:
                handle.write("{not json")
            self.assertEqual(Workspace(d).runs, [])

    def test_ids_increment(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.record(_Result(RunConfig(system="gpscalar", N=[64, 64]), path=d))
            ws.record(_Result(RunConfig(system="gpscalar", N=[32, 32]), path=d))
            self.assertEqual([r.id for r in ws.runs], ["0001", "0002"])

    def test_to_dataframe(self):
        config = RunConfig(system="gpscalar", N=[64, 64])
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.record(_Result(config, path=d))
            frame = ws.to_dataframe()
            if hasattr(frame, "columns"):
                self.assertIn("config_hash", frame.columns)
            else:
                self.assertIn("config_hash", frame[0])


if __name__ == "__main__":
    unittest.main()
