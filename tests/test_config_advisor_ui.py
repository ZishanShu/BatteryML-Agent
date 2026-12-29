"""NP-06. Run Model widget checks with real YAML resolution and no external traffic."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from tests.test_quick_experience_fixes import AppTest, _RunModelHarness


@unittest.skipIf(AppTest is None, "Streamlit testing unavailable")
class TestAdvisorPanel(_RunModelHarness, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.post = self.stack.enter_context(patch("requests.post"))
        self.page = self.open_run_model(cuda_ok=False)
        self.assertTrue(self.page.button(key="advisor_request").disabled)
        self.page.session_state["llm_base_url"] = "https://example.invalid/v1"
        self.page.session_state["llm_api_key"] = "fake-credential-for-tests"
        self.page.session_state["llm_model"] = "synthetic"
        self.select(self.page, "run_model_select", "xgb")
        self.post.assert_not_called()

    def ask(self, choice):
        answer = json.dumps({"choice": choice, "reason": "Synthetic suggestion."})
        self.post.return_value = Mock(status_code=200)
        self.post.return_value.json.return_value = {
            "model": "synthetic",
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
        }
        self.page.button(key="advisor_request").click().run()
        self.assertHealthy(self.page)
        self.assertFalse(self.calls)

    def test_select_registered_config_by_explicit_approval_only(self):
        page = self.page
        previous = self.command(page)
        self.select(page, "advisor_goal", "simple")
        self.ask("ridge_default")
        self.assertEqual(self.command(page), previous)
        proposal = page.session_state["run_advisor_result"]["proposal"]
        self.assertEqual(proposal["record"]["request"]["goal"], "simple")
        self.assertNotIn("fake-credential-for-tests", json.dumps(proposal))
        self.assertNotIn("example.invalid", json.dumps(proposal))
        self.assertIn(
            "low model complexity",
            self.post.call_args.kwargs["json"]["messages"][-1]["content"],
        )
        self.assertEqual(
            len(
                [
                    d
                    for d in page.get("download_button")
                    if d.key in {"advisor_record", "advisor_yaml"}
                ]
            ),
            2,
        )
        page.button(key="advisor_apply").click().run()
        self.assertHealthy(page)
        self.assertEqual(self.value(page, "run_model_select"), "ridge")
        self.assertIn("ridge/matr_1.yaml", self.command(page))
        self.assertEqual(self.post.call_count, 1)
        self.assertFalse(self.calls)

    def test_parameter_override_survives_review_and_staging(self):
        page = self.page
        self.select(page, "advisor_mode", "xgb")
        self.ask("xgb_shallow")
        proposed = page.session_state["run_advisor_result"]["proposal"]
        original = Path(__file__).resolve().parents[1] / proposed["config"]
        before = original.read_bytes()
        self.assertNotIn("advisor_apply", [button.key for button in page.button])
        self.assertFalse(list(self.project.rglob("*.yaml")))
        self.assertEqual(yaml.safe_load(proposed["yaml"])["model"]["max_depth"], 2)
        page.button(key="advisor_stage").click().run()
        self.assertHealthy(page)
        target = Path(self.value(page, "quick_config_selector"))
        self.assertIn(self.project, target.parents)
        self.assertEqual(
            yaml.safe_load(target.read_text()), yaml.safe_load(proposed["yaml"])
        )
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(self.post.call_count, 1)
        self.assertFalse(self.calls)

    def test_planning_only_for_missing_dataset_and_clear_stale_results(self):
        page = self.page
        self.select(page, "advisor_mode", "dataset")
        self.select(page, "advisor_goal", "transfer")
        self.ask("HUST")
        self.assertIn("Prepare HUST", " ".join(str(msg.value) for msg in page.info))
        self.assertFalse(
            {"advisor_apply", "advisor_stage"} & {b.key for b in page.button}
        )
        self.select(page, "advisor_goal", "replication")
        self.assertNotIn("run_advisor_result", page.session_state)
        self.assertEqual(self.post.call_count, 1)
        self.ask("MATR")
        self.assertIn("run_advisor_result", page.session_state)
        self.ask("../../outside")
        self.assertNotIn("run_advisor_result", page.session_state)
        self.assertNotIn("advisor_apply", [b.key for b in page.button])
        self.assertEqual(self.post.call_count, 3)
        self.assertFalse(self.calls)

    def test_changed_source_or_provider_invalidates_prior_selection(self):
        page = self.page
        self.ask("ridge_default")
        page.session_state["llm_model"] = "changed"
        page.run()
        self.assertNotIn("run_advisor_result", page.session_state)
        self.ask("ridge_default")
        with patch(
            "batteryml_web.agent.recommendation_panel._unchanged", return_value=False
        ):
            page.button(key="advisor_apply").click().run()
        self.assertHealthy(page)
        self.assertNotIn("run_advisor_result", page.session_state)
        self.assertEqual(self.value(page, "run_model_select"), "xgb")
        self.assertEqual(self.post.call_count, 2)
        self.assertFalse(self.calls)
