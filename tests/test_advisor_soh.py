"""NP-07. Synthetic checks independent of the manuscript archive."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.protocol_validation import advisor_soh


class SOHAdvisorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(5)
        self.x = rng.normal(size=(36, 37)).astype("f4")
        self.y = rng.uniform(0.8, 1.05, 36).astype("f4")

    def run_case(self, name):
        checks = self.root / (name + ".npz")
        np.savez_compressed(checks, X=self.x, y=self.y)
        digest = hashlib.sha256(checks.read_bytes()).hexdigest()
        out = self.root / name
        out.mkdir()
        with patch.multiple(
            advisor_soh, TRAIN_ROWS=32, TEST_ROWS=4, CHECKS_SHA256=digest
        ):
            result = advisor_soh.score_soh(checks, out)
        self.assertEqual(result, json.loads((out / "scores.json").read_text()))
        info = json.loads((out / "provenance.json").read_text())
        self.assertEqual(info["checks_sha256"], digest)
        self.assertEqual(info["baseline"], "ridge_default")
        self.assertEqual(set(result), {"ridge_default", "xgb_default", "rf_default"})
        with (out / "predictions.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["test_row"]) for r in rows], list(range(4)))
        for key, metrics in result.items():
            pred = np.array([float(r[key]) for r in rows])
            target = np.array([float(r["target_ratio"]) for r in rows])
            self.assertAlmostEqual(metrics["mae"], np.abs(pred - target).mean())
            self.assertAlmostEqual(
                metrics["rmse"], np.sqrt(((pred - target) ** 2).mean())
            )
            self.assertEqual(metrics["negative_count"], (pred < 0).sum())
        return result, rows

    def test_test_targets_only_change_the_scores(self):
        before, rows = self.run_case("first")
        self.y[-4:] += 1
        after, changed = self.run_case("second")
        for key in before:
            self.assertNotEqual(before[key]["mae"], after[key]["mae"])
            self.assertEqual([r[key] for r in rows], [r[key] for r in changed])

    def test_different_row_provenance_rejected(self):
        source = self.root / "untrusted.npz"
        source.write_bytes(b"not a valid NPZ")
        out = self.root / "run"
        out.mkdir()
        with self.assertRaisesRegex(ValueError, "audited"):
            advisor_soh.score_soh(source, out)
        self.assertFalse(list(out.iterdir()))

    def test_protect_existing_outputs(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            advisor_soh.score_soh(self.root / "unused", self.root / "missing")
        original = self.root / "scores.json"
        original.write_text("{}")
        with self.assertRaisesRegex(ValueError, "empty"):
            advisor_soh.score_soh(self.root / "unused", self.root)
        self.assertEqual(original.read_text(), "{}")

    def test_reject_config_drift(self):
        with (
            patch.object(advisor_soh, "SOURCES", {}),
            self.assertRaisesRegex(ValueError, "catalog"),
        ):
            advisor_soh.score_soh(self.root / "unused", self.root)
