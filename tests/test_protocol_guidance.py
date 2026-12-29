"""NP-01. Use the repository's Streamlit harness with a local transport stub."""

import json
import unittest
from unittest.mock import Mock, patch

from scripts.protocol_validation import guidance
from tests.test_quick_experience_fixes import AppTest, _RunModelHarness


class GuidanceChecks(unittest.TestCase):
    def test_catalog_and_split(self):
        cases = guidance.configurations()
        p, s = cases["primary"], cases["secondary"]
        self.assertEqual((p["n_train"], p["n_test"], s["n_test"]), (41, 42, 40))
        self.assertEqual(p["train_ids"], s["train_ids"])
        self.assertTrue(set(p["test_ids"]).isdisjoint(s["test_ids"]))
        self.assertNotIn("MATR_b2c1", p["test_ids"])
        for case in (p, s):
            self.assertIn(case["splitter"], case["request"]["user"])
            self.assertNotIn(str(guidance.ROOT), case["request"]["user"])

    def test_positional_argument(self):
        probe = guidance.parser_check("configs/baselines/sklearn/xgb/matr_1.yaml")
        self.assertEqual(probe["exit_code"], 2)
        self.assertIn("--config", probe["request"]["user"])
        self.assertEqual(probe["failed_args"][2:], probe["corrected_args"][1:])
        self.assertFalse(probe["training_dispatched"])
        self.assertTrue(probe["parsed"]["train"] and probe["parsed"]["eval"])


@unittest.skipIf(AppTest is None, "requires Streamlit testing")
class GuidanceButtons(_RunModelHarness, unittest.TestCase):
    def test_explicit_split_is_shared_by_summary_guidance_and_command(self):
        page = self.open_run_model(cuda_ok=False)
        self.select(page, "run_model_select", "xgb")
        self.assertIn("clo.yaml", self.command(page))
        page.session_state["llm_base_url"] = "https://example.invalid/v1"
        page.session_state["llm_api_key"] = "test-session-credential"
        page.session_state["llm_model"] = "unit-test"
        with patch("requests.post") as post:
            post.return_value = Mock(status_code=200)
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": "test"}}]
            }
            for index, split in ((1, "Primary"), (2, "Secondary")):
                path = (
                    guidance.ROOT / f"configs/baselines/sklearn/xgb/matr_{index}.yaml"
                )
                self.select(page, "run_config_select", path)
                self.assertEqual(post.call_count, index - 1)
                page.button(key="run_model_explain_config").click().run()
                self.assertHealthy(page)
                self.assertIn(f" run {path} --workspace ", self.command(page))
                shown = [
                    m.value
                    for m in page.markdown
                    if m.value.startswith("**Config path:**")
                ]
                self.assertEqual(shown, [f"**Config path:** `{path}`"] * 2)
                prompt = post.call_args.kwargs["json"]["messages"][-1]["content"]
                self.assertIn(path.name, prompt)
                self.assertIn(f"MATR{split}TestTrainTestSplitter", prompt)
        self.assertFalse(self.calls)

    def test_explicit_actions_use_one_store_and_export_only_redacted_exchanges(self):
        from batteryml_web.core import project_context

        # The UI uses a synthetic project. No endpoint is ever contacted.
        self.stack.enter_context(
            patch.object(project_context, "PROJECTS_ROOT", str(self.tmp))
        )
        post = self.stack.enter_context(patch("requests.post"))
        key = "test-session-credential"
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {
            "id": "transport-test",
            "model": "unit-test",
            "choices": [{"message": {"content": "offline test marker " + key}}],
        }
        log = self.tmp / "error.log"
        log.write_text(f"token=test-secret\n{key}\nunrecognized arguments: --config")
        page = self.open_run_model(cuda_ok=False)
        page.session_state["llm_base_url"] = "https://example.invalid/v1"
        page.session_state["llm_api_key"] = key
        page.session_state["llm_model"] = "unit-test"
        page.session_state["last_run_log_path"] = str(log)
        page.session_state["last_run_status"] = "failed"
        self.select(page, "run_model_select", "xgb")
        post.assert_not_called()
        for i, (button, panel) in enumerate(
            (
                ("explain_config", "config"),
                ("suggest_config", "config"),
                ("explain_command", "command"),
                ("explain_error", "debug"),
                ("suggest_next_action", "debug"),
            ),
            start=1,
        ):
            page.button(key="run_model_" + button).click().run()
            self.assertHealthy(page)
            self.assertEqual(post.call_count, i, button)
            kwargs = post.call_args.kwargs
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + key)
            raw = page.session_state[f"run_model_{panel}_llm_output_exchange"]
            self.assertNotIn(key, raw)
            self.assertNotIn("test-secret", raw)
            self.assertNotIn("example.invalid", raw)
            record = json.loads(raw)
            self.assertEqual(record["messages"], kwargs["json"]["messages"])
            self.assertEqual(record["model"], "unit-test")
            self.assertEqual(record["review_status"], "pending")
            if panel == "debug":
                self.assertIn("--config", raw)
        page.run()
        self.assertEqual(post.call_count, 5)
        post.return_value = Mock(status_code=401, text=f"authentication failed: {key}")
        page.button(key="run_model_explain_error").click().run()
        self.assertHealthy(page)
        self.assertNotIn("run_model_debug_llm_output_exchange", page.session_state)
        self.assertNotIn(key, page.session_state["run_model_debug_llm_output"])
        self.assertFalse(self.calls)
        for path in self.tmp.rglob("*.md"):
            self.assertNotIn(key, path.read_text())
