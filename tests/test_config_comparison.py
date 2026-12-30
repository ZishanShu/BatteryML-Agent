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

PICKS = {
    "xgb_short": "Compact ensemble.",
    "xgb_shallow": "Prefer regularization.",
    "xgb_medium": "Balance depth and learning rate.",
}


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
            patch("requests.post", return_value=response(json.dumps(PICKS)))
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
            self.assertEqual(report["recommendations"], PICKS)
            self.assertIsNone(report["summary"]["llm"]["mae_cycles"]["std"])
            self.assertEqual(report["reason"], PICKS[report["arms"]["llm"]["choice"]])
            self.assertEqual(report["padded_test_labels"], 21)
            self.assertEqual(len(set(report["draws"])), 3)
            self.assertEqual(
                report["arms"]["llm"]["choice"],
                min(PICKS, key=report["cv_mae_cycles"].get),
            )
            self.assertEqual(report["arms"]["default"]["choice"], "xgb_default")
            selected = json.loads(z.read("selection.json"))
            self.assertEqual(
                report["arms"]["random_search"]["choice"],
                min(report["draws"], key=selected["cv_mae_cycles"].get),
            )
            actual = json.loads(z.read("fitted_parameters.json"))
            pick = report["arms"]["llm"]["choice"]
            self.assertEqual(
                actual[pick]["rounds"],
                report["catalog"][pick]["params"]["n_estimators"],
            )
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
            {"seeds": [0, 0]},
            {"seeds": [0, False]},
            {"seeds": [0, 2**31]},
            {"seeds": []},
            {"seeds": range(31)},
            {"seeds": [1], "seed": 1},
            {"refresh": "False"},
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
        self.post.return_value = response(
            json.dumps({"xgb_medium": "Depth", "xgb_short": "Compact"})
        )
        names = ["xgb_medium", "xgb_default", "xgb_short"]
        fake = (
            np.arange(41) % 5,
            {k: np.ones(41) for k in names},
            dict(zip(names, [5.0, 5.0, 2.0], strict=True)),
        )
        with patch.object(lifetime_scoring, "cross_validate", return_value=fake):
            report = self.compare(seed=0, budget=2)["report"]
        self.assertEqual(report["draws"], names[:2])
        # Ties use catalog order even when the default is drawn second.
        self.assertEqual(report["arms"]["random_search"]["choice"], "xgb_default")
        self.assertEqual(report["arms"]["llm"]["choice"], "xgb_short")

    def test_failed_fit_cannot_overwrite_prior_run_or_publish_metrics(self):
        first = self.compare(seed=1, budget=3)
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

    def test_fixed_three_each_aggregate_and_shared_folds(self):
        result = self.compare(seeds=[3, 5, 8])
        self.post.assert_called_once()
        self.loader.assert_called_once()
        report = result["report"]
        self.assertEqual(report["seeds"], [3, 5, 8])
        self.assertEqual(report["llm_requests"], 1)
        runs = report["runs"]
        self.assertEqual(len(runs), 3)
        self.assertEqual(len({tuple(r["draws"]) for r in runs}), 1)
        folder = Path(result["directory"])
        with zipfile.ZipFile(io.BytesIO(result["archive"])) as z:
            self.assertEqual(z.namelist().count("summary.csv"), 1)
            hashes = json.loads(z.read("sha256.json"))
            self.assertEqual(set(z.namelist()), set(hashes) | {"sha256.json"})
            for name, digest in hashes.items():
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), digest)
                self.assertEqual(z.read(name), (folder / name).read_bytes())
                self.assertNotIn(CREDS["api_key"].encode(), z.read(name))
        with (folder / "metrics.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 9)
        folds = []
        for run in runs:
            d = folder / f"seed_{run['seed']}"
            self.assertEqual(run["recommendations"], PICKS)
            self.assertEqual(run["shortlist_source_seed"], 3)
            selection = json.loads((d / "selection.json").read_text())
            self.assertEqual(selection["llm_candidates"], list(PICKS))
            self.assertEqual(len(set(selection["draws"])), 3)
            with (d / "folds.csv").open() as f:
                oof = list(csv.DictReader(f))
            self.assertEqual(len(oof), 41)
            folds.append([r["fold"] for r in oof])
            self.assertEqual(set(folds[-1]), set("01234"))
            for k, mae in run["cv_mae_cycles"].items():
                self.assertAlmostEqual(
                    mae, np.mean([abs(float(r[k]) - float(r["label"])) for r in oof])
                )
            for arm, pool in (("llm", PICKS), ("random_search", run["draws"])):
                self.assertEqual(
                    run["arms"][arm]["choice"],
                    min(
                        [k for k in report["catalog"] if k in pool],
                        key=run["cv_mae_cycles"].get,
                    ),
                )
        self.assertNotEqual(folds[0], folds[1])
        for arm, metrics in report["summary"].items():
            for metric, stats in metrics.items():
                values = [r["arms"][arm][metric] for r in runs]
                self.assertAlmostEqual(stats["mean"], np.mean(values))
                self.assertAlmostEqual(stats["std"], np.std(values, ddof=1))
        for k in ("default", "random_search"):
            diff = np.array(
                [
                    r["arms"]["llm"]["mae_cycles"] - r["arms"][k]["mae_cycles"]
                    for r in runs
                ]
            )
            paired = report["paired"]["llm_minus_" + k]
            self.assertAlmostEqual(paired["std"], np.std(diff, ddof=1))
            self.assertEqual(
                [paired[t] for t in ("wins", "ties", "losses")],
                [(diff < 0).sum(), (diff == 0).sum(), (diff > 0).sum()],
            )

    def test_refresh_both_lists_before_scoring_and_holdout_isolation(self):
        other = {
            "xgb_default": "Reference",
            "xgb_short": "Short",
            "xgb_medium": "Medium",
        }
        self.post.side_effect = [
            response(json.dumps(choices)) for choices in [PICKS, other] * 2
        ]
        events = []
        original_post = self.post.side_effect

        def respond(*args, **kwargs):
            events.append("request")
            return next(original_post)

        self.post.side_effect = respond

        def track(message):
            if "fold 1" in message:
                events.append("cv")
            if "Fitting on all" in message:
                events.append("test")

        first = self.compare(seeds=[0, 1], refresh=True, progress=track)
        self.assertEqual(events[:5], ["request", "request", "cv", "cv", "test"])
        self.data["y_primary"] += 400
        second = self.compare(seeds=[0, 1], refresh=True)
        runs = first["report"]["runs"]
        self.assertEqual(self.post.call_count, 4)
        self.assertEqual([r["recommendations"] for r in runs], [PICKS, other])
        self.assertNotEqual(runs[0]["draws"], runs[1]["draws"])
        for i in range(2):
            a, b = (
                Path(result["directory"]) / f"seed_{i}" for result in (first, second)
            )
            for name in ("folds.csv", "selection.json"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            with (
                (a / "predictions.csv").open() as one,
                (b / "predictions.csv").open() as two,
            ):
                for left, right in zip(
                    csv.DictReader(one), csv.DictReader(two), strict=True
                ):
                    self.assertNotEqual(left.pop("label"), right.pop("label"))
                    self.assertEqual(left, right)

    def test_rejected_second_shortlist_stops_before_cv_no_partial_summary(self):
        self.post.side_effect = [response(json.dumps(PICKS)), response("{}")]
        with patch.object(lifetime_scoring, "fit") as fit:
            with self.assertRaisesRegex(comparison.ComparisonError, "seed 4"):
                self.compare(seeds=[3, 4, 5], refresh=True)
            fit.assert_not_called()
        self.assertEqual(self.post.call_count, 2)
        (path,) = self.project.rglob("failure.json")
        self.assertEqual(json.loads(path.read_text())["seed"], 4)
        self.assertFalse(
            json.loads((path.parent / "seed_4/recommendation.json").read_text())[
                "accepted"
            ]
        )
        self.assertFalse(list(self.project.rglob("summary.csv")))
        self.assertFalse(list(self.project.rglob("comparison.zip")))

    def test_full_catalog_same_choice_even_with_different_order(self):
        self.post.return_value = response(
            json.dumps(dict(PICKS, xgb_default="Reference"))
        )
        report = self.compare(seed=11, budget=4)["report"]
        self.assertEqual(report["arms"]["llm"], report["arms"]["random_search"])
        self.assertEqual(report["paired"]["llm_minus_random_search"]["ties"], 1)

    def test_different_returned_models_cannot_enter_one_average(self):
        first, second = (response(json.dumps(PICKS)) for _ in range(2))
        second.json.return_value["model"] = "different-version"
        self.post.side_effect = [first, second]
        with (
            patch.object(lifetime_scoring, "fit") as fit,
            self.assertRaisesRegex(comparison.ComparisonError, "recommendation"),
        ):
            self.compare(seeds=[0, 1], refresh=True)
        fit.assert_not_called()
        self.assertFalse(list(self.project.rglob("summary.csv")))

    def test_known_sample_sd_and_pairing(self):
        # Deliberately correlated scores. SD of paired differences is not the
        # difference of the marginal SDs or their unpaired quadrature.
        runs = [
            {
                "arms": {
                    arm: {"choice": arm, "mae_cycles": score, "r2": None}
                    for arm, score in zip(
                        ("default", "llm", "random_search"), row, strict=True
                    )
                }
            }
            for row in ((10.0, 8.0, 8.0), (10.0, 10.0, 12.0), (10.0, 12.0, 11.0))
        ]
        result = comparison._aggregate(runs)
        self.assertEqual(
            result["summary"]["llm"]["mae_cycles"], {"mean": 10.0, "std": 2.0}
        )
        self.assertEqual(result["summary"]["default"]["mae_cycles"]["std"], 0.0)
        self.assertIsNone(result["summary"]["llm"]["r2"]["mean"])
        pairs = result["paired"]["llm_minus_random_search"]
        self.assertAlmostEqual(pairs["std"], np.std([0.0, -2.0, 1.0], ddof=1))
        self.assertEqual([pairs[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
