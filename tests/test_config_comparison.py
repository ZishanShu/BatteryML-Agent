"""NP-08 regression tests with synthetic data and offline provider responses."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from batteryml_web.agent import config_comparison as comparison
from batteryml_web.core import lifetime_scoring
from tests.test_config_advisor import CREDS, ROOT, answer, response


def matrices():
    data = {}
    rng = np.random.default_rng(123)
    for split, n in (("train", 41), ("primary", 42)):
        x = rng.normal(size=(n, 5)).astype(np.float32)
        data["X_" + split] = np.pad(x, ((0, 0), (0, 995)))
        data["y_" + split] = np.round(800 + x[:, 2] * 70)
        data["ids_" + split] = np.array([f"cell_{split}_{i}" for i in range(n)])
        data["padded_" + split] = np.arange(n) % 2 == 1
    return data


class TestComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.data = matrices()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.loader = stack.enter_context(
            patch.object(comparison, "load_primary", return_value=self.data)
        )
        self.post = stack.enter_context(
            patch("requests.post", return_value=response(answer("xgb_short")))
        )

    def compare(self, **kwargs):
        return comparison.run_comparison(
            root=ROOT, project=self.project, credentials=CREDS, **kwargs
        )

    def test_approved_request_and_saved_parameters_metrics_and_checksum(self):
        result = self.compare(seed=17)
        self.post.assert_called_once()
        self.loader.assert_called_once()
        self.assertEqual(
            self.post.call_args.args[0], CREDS["base_url"] + "/chat/completions"
        )
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["model"], CREDS["model"])
        self.assertNotIn("cell_primary", str(body))
        self.assertNotIn("cell_train", str(body))
        folder = Path(result["directory"])
        self.assertEqual(folder.parent, self.project / "config_comparisons")
        self.assertEqual(result["archive"], (folder / "comparison.zip").read_bytes())
        with zipfile.ZipFile(io.BytesIO(result["archive"])) as z:
            for name, digest in json.loads(z.read("sha256.json")).items():
                blob = z.read(name)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), digest)
                self.assertNotIn(CREDS["api_key"].encode(), blob)
                self.assertNotIn(CREDS["base_url"].encode(), blob)
                self.assertEqual(blob, (folder / name).read_bytes())
            report = json.loads(z.read("comparison.json"))
            self.assertEqual(report, result["report"])
            self.assertEqual(report["reason"], "Synthetic recommendation.")
            self.assertEqual(report["padded_test_labels"], 21)
            self.assertEqual(len(set(report["draws"])), 3)
            self.assertEqual(report["arms"]["llm"]["choice"], "xgb_short")
            self.assertEqual(report["arms"]["default"]["choice"], "xgb_default")
            selected = json.loads(z.read("selection.json"))
            self.assertEqual(
                report["arms"]["random_search"]["choice"],
                min(report["draws"], key=selected["cv_mae_cycles"].get),
            )
            actual = json.loads(z.read("fitted_parameters.json"))
            self.assertEqual(actual["xgb_short"]["rounds"], 50)
            pred = list(csv.DictReader(z.read("predictions.csv").decode().splitlines()))
            self.assertEqual(
                [r["cell"] for r in pred], self.data["ids_primary"].tolist()
            )
            y = self.data["y_primary"].astype(float)
            for arm, row in report["arms"].items():
                self.assertEqual(row["parameters"]["random_state"], 17)
                self.assertEqual(row["observed_only"]["n"], 21)
                cfg = yaml.safe_load(z.read(arm + ".yaml"))
                self.assertEqual(
                    cfg["model"], report["catalog"][row["choice"]]["model_spec"]
                )
                err = np.asarray([float(r[arm]) for r in pred]) - y
                self.assertAlmostEqual(row["mae_cycles"], np.abs(err).mean())
                self.assertAlmostEqual(row["rmse_cycles"], np.mean(err**2) ** 0.5)
                self.assertAlmostEqual(row["mape_pct"], 100 * np.mean(np.abs(err) / y))
                self.assertAlmostEqual(row["r2"], 1 - np.mean(err**2) / np.var(y))

    def test_one_draw_cannot_use_other_candidates_or_holdout_labels(self):
        self.post.return_value = response(answer("ridge_default"))
        first = self.compare(mode="method", seed=0, budget=1)
        self.data["y_primary"] += 500
        second = self.compare(mode="method", seed=0, budget=1)
        a, b = (Path(result["directory"]) for result in (first, second))
        self.assertNotEqual(a, b)
        for name in ("selection.json", "folds.csv"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
        arms = first["report"]["arms"]
        self.assertEqual(arms["random_search"]["choice"], first["report"]["draws"][0])
        self.assertEqual(arms["llm"]["choice"], "ridge_default")
        self.assertNotEqual(
            arms["llm"]["mae_cycles"], second["report"]["arms"]["llm"]["mae_cycles"]
        )
        self.assertEqual(self.post.call_args_list[0], self.post.call_args_list[1])
        with (
            (a / "predictions.csv").open() as one,
            (b / "predictions.csv").open() as two,
        ):
            for left, right in zip(
                csv.DictReader(one), csv.DictReader(two), strict=True
            ):
                for arm in arms:
                    self.assertEqual(left[arm], right[arm])

    def test_outside_menu_rejection_and_redacted_provider_error(self):
        self.post.return_value = response(answer("../../invalid"))
        with patch.object(lifetime_scoring, "fit") as fit:
            with self.assertRaisesRegex(
                comparison.ComparisonError, "incomplete or outside"
            ):
                self.compare()
            self.post.side_effect = RuntimeError(CREDS["api_key"])
            with self.assertRaises(comparison.ComparisonError) as exc:
                self.compare()
            self.assertNotIn(CREDS["api_key"], str(exc.exception))
            fit.assert_not_called()
        failures = list(self.project.rglob("failure.json"))
        self.assertEqual(len(failures), 2)
        self.assertFalse(list(self.project.rglob("comparison.zip")))
        for file in self.project.rglob("*.json"):
            self.assertNotIn(CREDS["api_key"], file.read_text())

    def test_bad_plan_and_data_stop_before_network(self):
        for kw in (
            {"budget": 0},
            {"budget": 5},
            {"mode": "dataset"},
            {"seed": -1},
            {"seed": 2**31},
            {"preview": {}},
        ):
            with self.assertRaisesRegex(comparison.ComparisonError, "preflight"):
                self.compare(**kw)
        self.loader.assert_not_called()
        self.data["ids_primary"][0] = self.data["ids_train"][0]
        with self.assertRaisesRegex(comparison.ComparisonError, "data"):
            self.compare()
        self.post.assert_not_called()

    def test_random_search_ties_and_undrawn_lower_error(self):
        # With seed 0 the first two draws are medium and default. Do not
        # substitute the LLM-only candidate, even if its CV score is lower.
        names = ["xgb_medium", "xgb_default", "xgb_short"]
        fake = (
            np.arange(41) % 5,
            {k: np.ones(41) for k in names},
            dict(zip(names, [5.0, 5.0, 2.0], strict=True)),
        )
        with patch.object(lifetime_scoring, "cross_validate", return_value=fake):
            report = self.compare(seed=0, budget=2)["report"]
        self.assertEqual(report["draws"], names[:2])
        self.assertEqual(report["arms"]["random_search"]["choice"], "xgb_medium")
        self.assertEqual(report["arms"]["llm"]["choice"], "xgb_short")

    def test_failed_fit_cannot_overwrite_prior_run_or_publish_metrics(self):
        first = self.compare(seed=1, budget=1)
        with (
            patch.object(
                lifetime_scoring, "fit", side_effect=ValueError(CREDS["api_key"])
            ),
            self.assertRaisesRegex(comparison.ComparisonError, "validation"),
        ):
            self.compare()
        (failure,) = self.project.rglob("failure.json")
        self.assertEqual(json.loads(failure.read_text())["stage"], "validation")
        self.assertNotIn(CREDS["api_key"], failure.read_text())
        self.assertFalse((failure.parent / "metrics.csv").exists())
        self.assertEqual(
            (Path(first["directory"]) / "comparison.zip").read_bytes(), first["archive"]
        )
