"""NP-06 and NP-07. No browser, network, dataset or provider required."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from batteryml_web.agent import config_advisor as advisor
from batteryml_web.core.config_task import TASK_RUL, TASK_SOH
from scripts.protocol_validation.advisor_compare import (
    matched_budget,
    paired,
    shortlist,
)
from scripts.protocol_validation.advisor_trials import (
    ROOT,
    collect,
    read_frozen,
    requests_for_trials,
)

CREDS = {
    "model": "local-fixture",
    "base_url": "https://example.invalid/v1",
    "api_key": "never-copy-this-string",
}


def sample(**kw):
    return advisor.build_request(
        ROOT,
        **{
            "mode": "method",
            "dataset": "MATR",
            "task": TASK_RUL,
            "ready": ["MATR"],
            **kw,
        },
    )


def answer(name):
    return json.dumps({"choice": name, "reason": "Synthetic recommendation."})


def response(content, finish="stop"):
    r = Mock(status_code=200)
    r.json.return_value = {
        "model": "local-fixture",
        "choices": [{"finish_reason": finish, "message": {"content": content}}],
    }
    return r


class TestAdvisor(unittest.TestCase):
    def test_all_offers_resolve_against_local_yamls(self):
        for task in (TASK_RUL, TASK_SOH):
            for dataset in advisor.available_datasets(ROOT, task):
                for mode in ("dataset", "method"):
                    req = sample(task=task, dataset=dataset, mode=mode)
                    for key in req["choices"]:
                        result = advisor.resolve(ROOT, req, answer(key))
                        self.assertEqual(result["ready"], result["dataset"] == "MATR")
                        cfg = yaml.safe_load(result["yaml"])
                        base = yaml.safe_load((ROOT / result["config"]).read_text())
                        base["model"].update(result["params"])
                        self.assertEqual(cfg, base)
                        self.assertEqual(result["model_spec"], cfg["model"])
                        self.assertEqual(
                            cfg["train_test_split"]["name"],
                            advisor.DATASETS[result["dataset"]],
                        )

    def test_malformed_and_out_of_scope_never_become_yaml(self):
        req = sample(mode="xgb")
        for text in (
            "{}",
            "[]",
            answer("../../../a"),
            answer("ridge_default"),
            '{"choice":"xgb_default","choice":"xgb_medium","reason":"ambiguous"}',
            '{"choice":"xgb_default","reason":"ok","params":{"max_depth":99}}',
            answer("xgb_short") + " now run this",
            "not json",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                advisor.resolve(ROOT, req, text)
        for change in (
            {"dataset": "HUST"},
            {"task": TASK_SOH},
            {"goal": "other"},
            {"order": "best"},
        ):
            with self.assertRaises(ValueError):
                sample(mode="xgb", **change)

    @patch("requests.post")
    def test_reject_changed_prompt_before_sending(self, post):
        req = sample()
        req["prompt"] += " altered"
        with self.assertRaises(ValueError):
            advisor.recommend(ROOT, req, credentials=CREDS)
        post.assert_not_called()

    @patch("requests.post")
    def test_redacted_reply_and_rejected_truncation(self, post):
        req = sample()
        raw = answer("xgb_medium").replace("Synthetic", CREDS["api_key"])
        post.return_value = response("```json\n" + raw + "\n```")
        result = advisor.recommend(ROOT, req, credentials=CREDS)
        self.assertNotIn(CREDS["api_key"], json.dumps(result))
        self.assertNotIn("example.invalid", json.dumps(result))
        self.assertEqual(result["choice"], "xgb_medium")
        post.return_value = response(answer("xgb_default"), "length")
        with self.assertRaises(advisor.InvalidAdvice) as caught:
            advisor.recommend(ROOT, req, credentials=CREDS)
        self.assertFalse(caught.exception.record["accepted"])

    def test_source_free_text_is_not_in_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "configs/baselines/sklearn/xgb/matr_1.yaml"
            target.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / target.relative_to(root), target)
            cfg = yaml.safe_load(target.read_text())
            cfg["model"]["workspace"] = "sensitive"
            target.write_text(yaml.safe_dump(cfg))
            with self.assertRaises(ValueError):
                advisor.catalog(root, "MATR", TASK_RUL, "xgb")

    @patch("requests.post")
    def test_collection_locks_trials_and_keeps_rejections(self, post):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "records"
            trials = dict(requests_for_trials())
            post.side_effect = [
                response(
                    "invalid"
                    if key == "method_standard"
                    else answer(next(iter(req["choices"])))
                )
                for key, req in trials.items()
            ]
            collect(out, CREDS)
            self.assertEqual(post.call_count, 9)
            selections = read_frozen(out)
            self.assertIsNone(selections["method_standard"])
            self.assertEqual(selections["xgb_standard"], "xgb_default")
            with self.assertRaises(FileExistsError):
                collect(out, CREDS)
            (out / "xgb_standard.yaml").write_text("altered")
            with self.assertRaises(ValueError):
                read_frozen(out)

    def test_order_controls_only_change_order(self):
        for mode in ("xgb", "method"):
            base = sample(mode=mode)
            for order in ("reverse", "rotate"):
                changed = sample(mode=mode, order=order)
                self.assertEqual(base["choices"], changed["choices"])
                self.assertNotEqual(base["prompt"], changed["prompt"])
                self.assertCountEqual(
                    base["prompt"].splitlines(), changed["prompt"].splitlines()
                )
                self.assertNotIn("MATR_b", changed["prompt"])

    def test_matched_budget_uses_training_mae_for_selection(self):
        picks = {"method_standard": "b", "method_reverse": "b", "method_rotate": "a"}
        cv = {"a": 3.0, "b": 4.0, "c": 2.0}
        keys, selected = shortlist(picks, cv)
        self.assertEqual((keys, selected), (["a", "b"], "a"))
        report = {
            "cv_mae": cv,
            "scores": {
                k: {"primary": {"mae_cycles": v}}
                for k, v in {"a": 10.0, "b": 1.0, "c": 5.0}.items()
            },
        }
        result = matched_budget(keys, report)
        self.assertEqual(result["subsets"], 3)
        self.assertEqual(result["strictly_better_than_shortlist"], 2)
        self.assertAlmostEqual(result["mean_primary_mae"], 20 / 3)
        self.assertIsNone(matched_budget([], report))
        same = np.array([1.0, 2.0, 3.0])
        self.assertEqual(
            paired(same, same, same)["paired_cell_bootstrap_95"], [0.0, 0.0]
        )
