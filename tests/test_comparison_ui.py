"""NP-08. Exercise the Streamlit controls with a synthetic backend and no network."""

import unittest
from unittest.mock import patch

from batteryml_web.agent import config_comparison
from tests.test_quick_experience_fixes import REPO_ROOT, AppTest, _RunModelHarness

PRESET = REPO_ROOT / "configs/baselines/sklearn/xgb/matr_1.yaml"


@unittest.skipIf(AppTest is None, "Streamlit testing unavailable")
class TestComparisonPanel(_RunModelHarness, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.post = self.stack.enter_context(patch("requests.post"))
        self.run_comparison = self.stack.enter_context(
            patch.object(
                config_comparison, "run_comparison", side_effect=self.synthetic
            )
        )
        page = self.page = self.open_run_model(cuda_ok=False)
        self.select(page, "run_model_select", "xgb")
        self.select(page, "run_config_select", PRESET)
        self.assertTrue(page.button(key="comparison_run").disabled)
        page.session_state["llm_base_url"] = "https://example.invalid/v1"
        page.session_state["llm_api_key"] = "synthetic-test-key"
        page.session_state["llm_model"] = "synthetic"
        page.run()
        self.assertHealthy(page)
        self.assertFalse(page.button(key="comparison_run").disabled)
        self.run_comparison.assert_not_called()
        self.post.assert_not_called()

    def synthetic(self, **kwargs):
        kwargs["progress"]("Synthetic training stage")
        metrics = {
            "mae_cycles": 2.0,
            "rmse_cycles": 2.0,
            "mape_pct": 1.0,
            "r2": None,
            "delta_mae_cycles": 0.0,
            "acc15_pct": 100.0,
        }
        return {
            "directory": str(self.project / "config_comparisons" / "synthetic"),
            "archive": b"synthetic comparison",
            "report": {
                "model": "synthetic",
                "returned_model": "synthetic-version",
                "reason": "**synthetic rationale**",
                "padded_test_labels": 2,
                "draws": ["xgb_short"],
                "arms": {
                    arm: {"choice": choice, **metrics}
                    for arm, choice in zip(
                        ("default", "llm", "random_search"),
                        ("xgb_default", "xgb_medium", "xgb_short"),
                    )
                },
            },
        }

    def click(self):
        self.page.button(key="comparison_run").click().run()
        self.assertHealthy(self.page)
        self.assertFalse(self.calls)
        self.post.assert_not_called()

    def assert_cleared(self):
        self.assertNotIn("run_comparison_result", self.page.session_state)
        self.assertNotIn(
            "comparison_download", [d.key for d in self.page.get("download_button")]
        )

    def test_one_click_forwards_shared_settings_and_preserves_download_on_rerun(self):
        page = self.page
        page.number_input(key="run_seed_input").set_value(17).run()
        before = self.command(page)
        self.click()
        args = self.run_comparison.call_args.kwargs
        self.assertEqual(args["project"], self.project)
        self.assertEqual((args["mode"], args["seed"], args["budget"]), ("xgb", 17, 3))
        self.assertEqual(len(args["preview"]), 4)
        self.assertEqual(
            args["credentials"],
            {
                "base_url": "https://example.invalid/v1",
                "api_key": "synthetic-test-key",
                "model": "synthetic",
            },
        )
        page.run()
        self.assertHealthy(page)
        self.run_comparison.assert_called_once()
        self.assertEqual(self.command(page), before)
        self.assertIn("**synthetic rationale**", [t.value for t in page.text])
        self.assertIn(
            "comparison_download", [d.key for d in page.get("download_button")]
        )
        table = next(t.value for t in page.dataframe if "Δ MAE" in t.value)
        self.assertEqual(
            list(table["Selection"]), ["BatteryML default", "LLM", "Random Search"]
        )
        self.assertNotIn(
            "synthetic-test-key", repr(page.session_state["run_comparison_result"])
        )
        page.session_state["llm_model"] = "another-model"
        page.run()
        self.assert_cleared()
        self.run_comparison.assert_called_once()

    def test_method_budget_and_clear_on_failure_or_selector_change(self):
        page = self.page
        self.select(page, "comparison_mode", "method")
        page.number_input(key="comparison_budget").set_value(1).run()
        self.click()
        args = self.run_comparison.call_args.kwargs
        self.assertEqual((args["mode"], args["budget"]), ("method", 1))
        self.assertEqual(len(args["preview"]), 9)
        self.run_comparison.side_effect = config_comparison.ComparisonError(
            "Synthetic failure"
        )
        self.click()
        self.assert_cleared()
        self.assertIn("Synthetic failure", [e.value for e in page.error])
        self.run_comparison.side_effect = self.synthetic
        self.click()
        self.select(page, "run_device_select", "cuda")
        self.assert_cleared()
        self.assertNotIn("comparison_run", [b.key for b in page.button])
        self.select(page, "run_device_select", "cpu")
        self.select(page, "run_config_select", PRESET.with_name("matr_2.yaml"))
        self.assertNotIn("comparison_run", [b.key for b in page.button])
        self.assertEqual(self.run_comparison.call_count, 3)

    def test_stale_approval_and_missing_project_cannot_dispatch(self):
        page = self.page
        page.session_state["comparison_preview"] = "prior-menu"
        self.click()
        self.assert_cleared()
        self.assertTrue(any("settings changed" in m.value for m in page.warning))
        page.session_state["project_root"] = None
        page.run()
        self.assertHealthy(page)
        self.assertTrue(page.button(key="comparison_run").disabled)
        self.run_comparison.assert_not_called()
