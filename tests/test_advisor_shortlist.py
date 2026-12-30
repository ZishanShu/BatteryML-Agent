"""One provider request per shortlist, with offline fixtures and real presets."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from batteryml_web.agent import config_advisor as advisor
from tests.test_config_advisor import CREDS, ROOT, answer, response, sample

PICKS = {
    "xgb_medium": "Intermediate depth.",
    "xgb_short": "Fewer trees.",
    "xgb_shallow": "Stronger regularization.",
}


@patch("requests.post")
class TestShortlist(unittest.TestCase):
    def test_record_matches_wire_prompt_and_each_resolved_yaml(self, post):
        req = sample(mode="xgb")
        before = json.dumps(req)
        post.return_value = response("```json\n" + json.dumps(PICKS) + "\n```")
        result = advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)
        post.assert_called_once()
        self.assertEqual(json.dumps(req), before)
        record = result["record"]
        self.assertTrue(record["accepted"])
        self.assertEqual(record["budget"], 3)
        self.assertEqual(record["choices"], list(PICKS))
        self.assertEqual(record["reasons"], PICKS)
        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual(
            messages,
            [
                {"role": role, "content": record["request"][key]}
                for role, key in (("system", "system"), ("user", "prompt"))
            ],
        )
        self.assertIn("exactly 3", messages[0]["content"])
        for private in ("MATR_b", "configs/", "data/processed/", CREDS["api_key"]):
            self.assertNotIn(private, str(messages))
        self.assertEqual([e["choice"] for e in result["items"]], list(PICKS))
        for entry in result["items"]:
            key = entry["choice"]
            self.assertEqual(entry["reason"], PICKS[key])
            self.assertEqual(
                yaml.safe_load(entry["yaml"])["model"],
                req["choices"][key]["model_spec"],
            )
            self.assertEqual(
                hashlib.sha256(entry["yaml"].encode()).hexdigest(),
                record["yaml_hashes"][key],
            )

    def test_singleton_maps_preserve_ids_and_never_collapse_duplicates(self, post):
        req = sample(mode="xgb")
        rows = [{key: value} for key, value in PICKS.items()]
        for valid in (rows, [PICKS]):
            post.return_value = response(json.dumps(valid))
            result = advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)
            self.assertEqual(result["record"]["reasons"], PICKS)
        for invalid in ([rows[0], rows[1], rows[0]], [PICKS, rows[1], rows[2]]):
            post.return_value = response(json.dumps(invalid))
            with self.assertRaises(advisor.InvalidAdvice):
                advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)

    def test_one_choice_keeps_original_prompt(self, post):
        req = sample(mode="method")
        post.return_value = response(answer("ridge_default"))
        out = advisor.recommend_many(ROOT, req, credentials=CREDS, budget=1)
        post.assert_called_once()
        self.assertEqual(out["record"]["request"], req)
        self.assertEqual(out["record"]["choices"], ["ridge_default"])
        self.assertEqual(out["record"]["choice"], "ridge_default")
        self.assertEqual(len(out["items"]), 1)

    def test_reject_duplicate_missing_injected_or_incomplete_picks(self, post):
        req = sample(mode="xgb")
        for text, finish in [
            (
                '{"xgb_short":"first","xgb_short":"repeated","xgb_default":"ok","xgb_medium":"ok"}',
                "stop",
            ),
            ('{"xgb_short":"first","xgb_default":"second"}', "stop"),
            (json.dumps(PICKS | {"xgb_default": "unexpected"}), "stop"),
            (json.dumps(PICKS | {"xgb_short": {"max_depth": 999}}), "stop"),
            (json.dumps(PICKS | {"xgb_short": "  "}), "stop"),
            (json.dumps(PICKS | {"xgb_short": "a" * 501}), "stop"),
            (json.dumps(PICKS).replace("xgb_short", "ridge_default"), "stop"),
            (json.dumps(PICKS).replace("xgb_short", "../../outside"), "stop"),
            (json.dumps(PICKS) + " prose", "stop"),
            (json.dumps(PICKS), "length"),
            (json.dumps(list(PICKS)), "stop"),
        ]:
            with self.subTest(text=text, finish=finish):
                post.reset_mock()
                post.return_value = response(text, finish)
                with self.assertRaises(advisor.InvalidAdvice) as exc:
                    advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)
                post.assert_called_once()
                self.assertFalse(exc.exception.record["accepted"])
                self.assertNotIn("choices", exc.exception.record)

    def test_bad_budget_and_modified_request_never_contact_provider(self, post):
        req = sample(mode="xgb")
        for budget in (-1, 0, 5, True, 3.0):
            with self.assertRaises(ValueError):
                advisor.recommend_many(ROOT, req, credentials=CREDS, budget=budget)
        req["prompt"] += " secret benchmark score"
        with self.assertRaises(ValueError):
            advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)
        post.assert_not_called()

    def test_method_scope_and_redacted_rationales(self, post):
        req = sample(mode="method")
        raw = {
            "xgb_short": CREDS["api_key"],
            "plsr_small": "Fewer components.",
            "ridge_default": "Linear shrinkage.",
        }
        post.return_value = response(json.dumps(raw))
        out = advisor.recommend_many(ROOT, req, credentials=CREDS, budget=3)
        self.assertNotIn(CREDS["api_key"], json.dumps(out))
        self.assertNotIn("example.invalid", json.dumps(out))
        self.assertEqual(out["record"]["choices"], list(raw))
        self.assertNotIn("one model and settings", out["record"]["request"]["prompt"])

    def test_menu_changed_during_call_rejects_whole_selection(self, post):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "configs/baselines/sklearn/xgb/matr_1.yaml"
            target.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / target.relative_to(root), target)
            req = advisor.build_request(
                root, dataset="MATR", task=advisor.TASK_RUL, mode="xgb", ready=["MATR"]
            )

            def changed(*args, **kwargs):
                target.write_bytes(target.read_bytes() + b"\n")
                return response(json.dumps(PICKS))

            post.side_effect = changed
            with self.assertRaises(advisor.InvalidAdvice):
                advisor.recommend_many(root, req, credentials=CREDS, budget=3)
