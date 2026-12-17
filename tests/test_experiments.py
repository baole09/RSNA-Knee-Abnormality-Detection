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
        self.target = "experiments/exp07/train.ipynb"
        self.source.write_text(
            json.dumps(
                {
                    "nbformat": 4,
                    "nbformat_minor": 5,
                    "metadata": {"papermill": {"session": 1}},
                    "cells": [
                        {
                            "cell_type": "code",
                            "metadata": {"execution": {}},
                            "source": ["print(123)\n"],
                            "execution_count": 1,
                            "outputs": [{"output_type": "stream", "text": "output"}],
                        }
                    ],
                }
            ),
            encoding="utf8",
        )

    def add(self):
        return exp.add(
            [], self.drive, "run1", "run.ipynb", self.target, date="2026-12-17"
        )

    def test_import_preserves_source_and_removes_outputs(self):
        before = self.source.read_bytes()
        rows = self.add()
        exp.validate(rows, self.drive)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(rows[0]["sha256"], hashlib.sha256(before).hexdigest())
        saved = json.loads((self.root / self.target).read_bytes())
        self.assertEqual(saved["metadata"], {})
        self.assertEqual(saved["cells"][0]["outputs"], [])
        self.assertEqual(saved["cells"][0]["source"], ["print(123)\n"])
        self.assertIsNone(saved["cells"][0]["execution_count"])
        with self.assertRaises(FileExistsError):
            self.add()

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
