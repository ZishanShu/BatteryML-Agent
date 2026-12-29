"""NP-07. Synthetic, cell-disjoint decision and leakage checks."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.protocol_validation.advisor_scoring import score


class AdvisorScoring(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        rng = np.random.default_rng(1)
        self.x = rng.normal(size=(25, 16))
        self.y = 500 + np.arange(25) * 7
        self.ids = [f"train{i}" for i in range(25)]
        self.tests = {
            "primary": (
                rng.normal(size=(3, 16)),
                np.array([501, 601, 550]),
                ["p1", "p2", "p3"],
                [True, False, False],
            ),
            "secondary": (
                rng.normal(size=(2, 16)),
                np.array([900, 901]),
                ["s1", "s2"],
                [True, True],
            ),
        }
        self.models = {"ridge": {"name": "RidgeRULPredictor", "alpha": 1.0}}

    def run_score(self, name):
        folder = self.out / name
        folder.mkdir(exist_ok=True)
        return score(self.x, self.y, self.ids, self.tests, self.models, folder)

    def read(self, name):
        with (self.out / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_label_change_cannot_change_any_fit(self):
        self.models.update(
            {
                "xgb": {
                    "name": "XGBoostRULPredictor",
                    "n_estimators": 3,
                    "max_depth": 2,
                },
                "pcr": {"name": "PCRRULPredictor", "n_components": 12},
                "pls": {"name": "PLSRRULPredictor", "n_components": 3, "scale": False},
            }
        )
        first = self.run_score("a")
        self.tests["primary"][1][:] += 1000
        second = self.run_score("b")
        self.assertEqual(first["winner"], second["winner"])
        self.assertEqual(first["cv_mae"], second["cv_mae"])
        self.assertEqual(self.read("a/folds.csv"), self.read("b/folds.csv"))
        a, b = self.read("a/predictions.csv"), self.read("b/predictions.csv")
        self.assertEqual([r["cell"] for r in a], ["p1", "p2", "p3", "s1", "s2"])
        for key in self.models:
            self.assertEqual([r[key] for r in a], [r[key] for r in b])
            left, right = first["scores"][key], second["scores"][key]
            self.assertNotEqual(left["primary"], right["primary"])
            self.assertEqual(left["secondary"], right["secondary"])
            self.assertEqual(left["observed"]["n"], 2)
            diff = [abs(float(r["label"]) - float(r[key])) for r in a[1:3]]
            self.assertAlmostEqual(left["observed"]["mae_cycles"], np.mean(diff))

    def test_oof_and_frozen_tie_order(self):
        self.models["also_ridge"] = self.models["ridge"].copy()
        results = self.run_score("first")
        self.assertEqual(results["winner"], "ridge")
        self.assertEqual(
            json.loads((self.out / "first/scores.json").read_text()), results
        )
        rows = self.read("first/folds.csv")
        self.assertEqual([r["cell"] for r in rows], self.ids)
        self.assertEqual({int(r["fold"]) for r in rows}, set(range(5)))
        err = [abs(float(r["label"]) - float(r["ridge"])) for r in rows]
        self.assertAlmostEqual(results["cv_mae"]["ridge"], np.mean(err))
        # Perturb only one held-out fold. Neither scaling nor the fit for that
        # fold should use its own targets, even though other folds will change.
        fold = [i for i, r in enumerate(rows) if int(r["fold"]) == 0]
        self.y[fold] += 400
        self.run_score("second")
        new = self.read("second/folds.csv")
        for i in fold:
            self.assertEqual(rows[i]["ridge"], new[i]["ridge"])
        self.assertTrue(any(a["ridge"] != b["ridge"] for a, b in zip(rows, new)))

    def test_empty_observed_subset_and_no_overwrite(self):
        self.tests["primary"][3][:] = [True] * 3
        result = self.run_score("censored")
        self.assertIsNone(result["scores"]["ridge"]["observed"])
        with self.assertRaisesRegex(ValueError, "empty scoring"):
            self.run_score("censored")

    def test_duplicate_cells_rejected(self):
        for cell in ["train0", "p2", "s1"]:
            self.tests["primary"][2][0] = cell
            with self.assertRaisesRegex(ValueError, "overlapping"):
                self.run_score("invalid")

    def test_bad_dimensions_and_nonfinite_values_rejected(self):
        self.x[1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            self.run_score("invalid")
        self.x[1, 1] = 1.0
        self.y[0] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            self.run_score("invalid")
        self.y[0] = 500
        self.x = self.x[:, :-1]
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.run_score("invalid")

    def test_model_cannot_change_workspace(self):
        self.models["ridge"]["workspace"] = "runs/unapproved"
        with self.assertRaisesRegex(ValueError, "Unexpected model"):
            self.run_score("invalid")
