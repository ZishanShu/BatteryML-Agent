"""Offline integration checks for the complete, single-click MATR study."""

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
from openpyxl import load_workbook

from batteryml_web.agent import config_comparison, paper_suite
from batteryml_web.core import lifetime_scoring
from tests.test_config_advisor import CREDS, ROOT, response, sample
from tests.test_config_comparison import PICKS, matrices

METHOD = {"plsr_small": "Simple", "ridge_default": "Linear", "xgb_default": "Tree"}


class TestPaperSuite(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.project = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.loader = stack.enter_context(
            patch.object(config_comparison, "load_primary", return_value=matrices())
        )
        self.post = stack.enter_context(patch("requests.post"))
        self.fit = stack.enter_context(patch.object(lifetime_scoring, "fit"))
        self.cv = stack.enter_context(
            patch.object(
                lifetime_scoring,
                "cross_validate",
                wraps=lifetime_scoring.cross_validate,
            )
        )
        self.menus = {k: sample(mode=k)["choices"] for k in ("xgb", "method")}

    def run_study(self):
        return paper_suite.run_paper_suite(
            root=ROOT, project=self.project, credentials=CREDS, preview=self.menus
        )

    def test_stale_second_menu_rejected_before_network(self):
        self.menus["method"].pop("pcr_default")
        with self.assertRaisesRegex(config_comparison.ComparisonError, "preflight"):
            self.run_study()
        self.loader.assert_not_called()
        self.post.assert_not_called()
        self.assertEqual(list(self.project.iterdir()), [])

    def test_last_shortlist_cannot_silently_fall_back(self):
        self.post.side_effect = [response(json.dumps(PICKS))] * 21 + [response("{}")]
        with self.assertRaisesRegex(
            config_comparison.ComparisonError, "method_refresh"
        ):
            self.run_study()
        self.fit.assert_not_called()
        self.assertEqual(self.post.call_count, 22)
        (failure,) = self.project.rglob("failure.json")
        failure_record = json.loads(failure.read_text())
        self.assertEqual(failure_record["seed"], 9)
        self.assertEqual(failure_record["case"], "method_refresh")
        self.assertTrue(
            (failure.parent / "method_refresh/seed_9/recommendation.json").is_file()
        )
        for name in ["*.zip", "*.xlsx", "summary.csv", "suite.json", "predictions.csv"]:
            self.assertFalse(list(self.project.rglob(name)))

    def test_change_of_model_across_cases_rejected(self):
        changed = response(json.dumps(PICKS))
        changed.json.return_value["model"] = "another-model"
        self.post.side_effect = [response(json.dumps(PICKS)), changed]
        with self.assertRaisesRegex(
            config_comparison.ComparisonError, "recommendation"
        ):
            self.run_study()
        self.fit.assert_not_called()
        self.assertEqual(self.post.call_count, 2)

    def test_complete_study_has_one_input_shared_folds_and_paired_exports(self):
        def reply(*args, **kwargs):
            self.assertEqual(args[0], CREDS["base_url"] + "/chat/completions")
            body = kwargs["json"]
            self.assertEqual(body["model"], CREDS["model"])
            self.assertNotIn("cell_primary", str(body))
            return response(json.dumps(METHOD if "plsr_small" in str(body) else PICKS))

        held_out = set()

        def fit(spec, x, y, test_x, *, seed, fitted=None):
            self.assertEqual(self.post.call_count, 22)
            if len(test_x) == 42:
                self.assertEqual(len(list(self.project.rglob("selection.json"))), 40)
                key = (seed, json.dumps(spec, sort_keys=True))
                self.assertNotIn(key, held_out)
                held_out.add(key)
            else:
                self.assertFalse(held_out)
            return np.repeat(700.0 + seed + len(spec), len(test_x))

        self.post.side_effect = reply
        self.fit.side_effect = fit
        result = self.run_study()
        self.loader.assert_called_once()
        self.assertEqual(self.post.call_count, 22)
        self.assertEqual(self.cv.call_count, 10)
        folder = Path(result["directory"])
        self.assertEqual(result["archive"], (folder / "paper_suite.zip").read_bytes())
        with zipfile.ZipFile(io.BytesIO(result["archive"])) as z:
            checks = json.loads(z.read("sha256.json"))
            self.assertEqual(set(z.namelist()), set(checks) | {"sha256.json"})
            for member, sha in checks.items():
                blob = z.read(member)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), sha)
                self.assertEqual(blob, (folder / member).read_bytes())
                self.assertNotIn(CREDS["api_key"].encode(), blob)
                self.assertNotIn(CREDS["base_url"].encode(), blob)
            report = json.loads(z.read("suite.json"))
            self.assertEqual(report, result["report"])
            self.assertEqual(report["seeds"], list(range(10)))
            self.assertEqual(report["llm_requests"], 22)
            self.assertEqual(report["budget"], 3)
            self.assertEqual(
                list(report["cases"]),
                ["xgb_fixed", "xgb_refresh", "method_fixed", "method_refresh"],
            )
            self.assertEqual(z.read("figures/figure_1.png"), result["figure_png"])
            self.assertEqual(z.read("figures/figure_2.png"), result["selection_png"])
            self.assertEqual(z.read("tables/paper_tables.xlsx"), result["workbook"])
            self.assertIn(
                b"five shuffled training folds", z.read("methods_and_captions.md")
            )
            book = load_workbook(
                io.BytesIO(z.read("tables/paper_tables.xlsx")), read_only=True
            )
            self.assertEqual(len(book.sheetnames), 10)
            book.close()

            def csv_rows(name):
                return list(
                    csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
                )

            for name, n in [
                ("metrics", 120),
                ("shortlists", 240),
                ("paired_by_seed", 40),
                ("summary", 12),
            ]:
                self.assertEqual(len(csv_rows(f"source_data/{name}.csv")), n)
            for seed in range(10):
                folds = []
                for name, case in report["cases"].items():
                    self.assertEqual(case["llm_requests"], 10 if case["refresh"] else 1)
                    run = case["runs"][seed]
                    self.assertEqual(
                        run["shortlist_source_seed"], seed if case["refresh"] else 0
                    )
                    self.assertEqual(
                        run["recommendations"],
                        METHOD if case["scope"] == "method" else PICKS,
                    )
                    rows = csv_rows(f"{name}/seed_{seed}/folds.csv")
                    self.assertEqual(len(rows), 41)
                    folds.append(
                        [(r["cell"], r["fold"], r["xgb_default"]) for r in rows]
                    )
                    self.assertEqual(folds[0], folds[-1])
                    scores = run["cv_mae_cycles"]
                    self.assertEqual(
                        set(scores),
                        {"xgb_default", *run["recommendations"], *run["draws"]},
                    )
                    for arm, field in [
                        ("llm", "recommendations"),
                        ("random_search", "draws"),
                    ]:
                        winner = min(
                            (k for k in case["catalog"] if k in run[field]),
                            key=scores.get,
                        )
                        self.assertEqual(run["arms"][arm]["choice"], winner)
