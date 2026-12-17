import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import experiments as exp


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        root = patch.object(exp, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.drive = self.root / "external"
        self.drive.mkdir()
        self.source = self.drive / "run.ipynb"
        self.target = "experiments/17_12_26_run/17_12_26_run.ipynb"
        self.source.write_text(
            json.dumps(
                {
                    "nbformat": 4,
                    "nbformat_minor": 5,
                    "metadata": {"papermill": {"session": 1}},
                    "cells": [
                        {
                            "cell_type": "code",
                            "metadata": {},
                            "id": "test-cell",
                            "source": ["raise AssertionError()\n"],
                            "execution_count": 1,
                            "outputs": [
                                {
                                    "output_type": "stream",
                                    "name": "stdout",
                                    "text": "saved result 123",
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf8",
        )

    def add(self):
        return exp.add([], self.drive, "run1", "run.ipynb", date="2026-12-17")

    def test_import_keeps_exact_execution_and_exports_offline(self):
        before = self.source.read_bytes()
        rows = self.add()
        exp.validate(rows, self.drive)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(rows[0]["sha256"], hashlib.sha256(before).hexdigest())
        saved = self.root / self.target
        self.assertEqual(saved.read_bytes(), before)
        page = saved.with_suffix(".html")
        text = page.read_text(encoding="utf8")
        self.assertIn("saved result 123", text)
        self.assertIn(rows[0]["sha256"], text)
        self.assertNotIn("<script", text)
        with self.assertRaises(FileExistsError):
            self.add()
        page.write_text(text + " ", encoding="utf8")
        with self.assertRaises(ValueError):
            exp.validate(rows)

    def test_reject_no_execution(self):
        data = json.loads(self.source.read_bytes())
        data["cells"][0].update(execution_count=None, outputs=[])
        self.source.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaises(ValueError):
            self.add()
        self.assertFalse((self.root / self.target).exists())

    def test_prefix_and_separator(self):
        for name in ["fusion.ipynb", "16_12_26fusion.ipynb", "16_12_26_fusion.ipynb"]:
            self.assertEqual(
                exp.dated_path("16_12_26_exp04/" + name),
                "experiments/16_12_26_exp04/16_12_26_fusion.ipynb",
            )

    def test_import_keeps_original_dated_path(self):
        source = "16_12_26_exp04-late_fusion/16_12_26_late_fusion.ipynb"
        original = self.drive / source
        original.parent.mkdir()
        original.write_bytes(self.source.read_bytes())
        rows = exp.add([], self.drive, "NB10", source, date="2026-12-16")
        self.assertEqual(rows[0]["notebook"], "experiments/" + source)
        self.assertTrue((self.root / "experiments" / source).is_file())
        exp.validate(rows, self.drive)

    def test_drive_drift_and_offline_check(self):
        rows = self.add()
        self.source.write_bytes(self.source.read_bytes() + b" ")
        exp.validate(rows)
        with self.assertRaises(ValueError):
            exp.validate(rows, self.drive)

    def test_reject_duplicates_and_missing_score_source(self):
        rows = self.add()
        with self.assertRaises(ValueError):
            exp.validate(rows + rows)
        rows[0]["public_auc"] = "0.95"
        with self.assertRaises(ValueError):
            exp.validate(rows)
        rows[0]["score_source"] = "Kaggle"
        exp.validate(rows)

    def test_reject_path_escape(self):
        for path in (
            "../run.ipynb",
            "/run.ipynb",
            "C:/other.ipynb",
            "a/../../run.ipynb",
        ):
            with self.assertRaises(ValueError):
                exp.relative(self.root, path)


if __name__ == "__main__":
    unittest.main()
