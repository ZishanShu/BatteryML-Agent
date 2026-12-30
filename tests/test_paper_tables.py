"""Offline checks for manuscript and source-data exports."""

import csv
import io
import statistics
import unittest

from openpyxl import load_workbook

from batteryml_web.agent.config_comparison import _aggregate
from batteryml_web.agent.paper_tables import render_tables


def _fixture():
    cases = {}
    for scope in ("xgb", "method"):
        for refresh in (False, True):
            runs = []
            for seed in range(10):
                mae = {
                    "default": 12.0,
                    "llm": 10.0 + seed,
                    "random_search": 12.0 + seed,
                }
                arms = {
                    name: {
                        "n": 42,
                        "choice": name,
                        "mae_cycles": error,
                        "rmse_cycles": error + 1,
                        "mape_pct": error / 10,
                        "r2": None,
                        "acc15_pct": 95,
                        "observed_only": {"n": 21, "mae_cycles": error - 1},
                    }
                    for name, error in mae.items()
                }
                runs.append(
                    {
                        "seed": seed,
                        "shortlist_source_seed": seed if refresh else 0,
                        "draws": ["default", "unused", "random_search"],
                        "recommendations": {
                            "llm": "\t\ufeff=1+1",
                            "default": "  +2",
                            "unused": "line\x00break",
                        },
                        "cv_mae_cycles": {
                            "llm": 1.0,
                            "default": 4.0,
                            "unused": 3.0,
                            "random_search": 2.0,
                        },
                        "arms": arms,
                    }
                )
            case = scope + ("_refresh" if refresh else "_fixed")
            cases[case] = {
                "scope": scope,
                "refresh": refresh,
                "budget": 3,
                "seeds": list(range(10)),
                "padded_test_labels": 21,
                "runs": runs,
                "catalog": runs[0]["cv_mae_cycles"],
                **_aggregate(runs),
            }
    return cases


class TestPaperTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = render_tables(_fixture())

    def rows(self, key):
        return list(
            csv.DictReader(io.StringIO(self.files[key + ".csv"].decode("utf-8-sig")))
        )

    def test_paired_errors_and_unrounded_source_values(self):
        main = self.rows("tables/table_1")
        self.assertEqual(len(main), 4)
        self.assertEqual(main[0]["LLM"], "14.50 ± 3.03")
        self.assertEqual(main[0]["Δ MAE"], "−2.00 ± 0.00")
        self.assertEqual(main[0]["W/T/L"], "10W 0T 0L")
        self.assertEqual(self.rows("tables/table_2")[0]["R²"], "—")
        self.assertIn(rb"MAPE (\%)", self.files["tables/table_2.tex"])
        self.assertIn(rb"$\Delta$ MAE", self.files["tables/table_1.tex"])
        self.assertEqual(len(self.rows("source_data/metrics")), 120)
        pairs = self.rows("source_data/paired_by_seed")
        self.assertEqual(len(pairs), 40)
        self.assertEqual(
            {float(row["llm_minus_random_search"]) for row in pairs}, {-2.0}
        )
        sensitive = self.rows("source_data/observed_only_summary")[1]
        self.assertEqual(
            float(sensitive["mae_cycles_std"]), statistics.stdev(range(10))
        )
        self.assertEqual(float(sensitive["mae_cycles_mean"]), 13.5)
        self.assertEqual(sensitive["n"], "21")

    def test_presets_and_safe_spreadsheet_text(self):
        rows = self.rows("source_data/shortlists")
        self.assertEqual(len(rows), 240)
        self.assertEqual(
            [r["reason"] for r in rows[:3]], ["'=1+1", "'+2", "line break"]
        )
        counts = self.rows("source_data/preset_counts")
        zero = next(
            row for row in counts if row["arm"] == "llm" and row["preset"] == "unused"
        )
        self.assertEqual(
            (zero["shortlisted_count"], zero["selected_count"]), ("10", "0")
        )
        workbook = load_workbook(io.BytesIO(self.files["tables/paper_tables.xlsx"]))
        self.assertEqual(workbook["metrics"].max_row, 121)
        self.assertEqual(workbook["table_1"]["D3"].value, "14.50 ± 3.03")
        self.assertEqual(workbook["shortlists"]["H2"].data_type, "s")
        self.assertEqual(workbook["shortlists"]["H2"].value, "'=1+1")
        self.assertEqual(workbook["metrics"]["F2"].data_type, "n")
