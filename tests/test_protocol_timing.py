"""Synthetic test records only. No human observations are shipped."""

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.protocol_validation.timing import BASE, DELTAS, OUTCOMES, RAW, run


def pair(op="P1", trial=1, delta=-1, status="eligible", order="AB"):
    row = {"operator": op, "trial": trial, "order": order, "status": status}
    for route in order:
        if status == "unpaired" and route == order[1]:
            continue
        row["run_" + route] = f"{op}_{trial}_{route}"
        row["outcome_" + route] = "complete"
        offset = delta if route == "B" else 0
        row[route + "_steps"] = 10 + offset
        row[route + "_config_s"] = 20 + 2 * offset
        row[route + "_active_s"] = 30 + 3 * offset
    if status == "eligible":
        row.update(zip(DELTAS, [delta, 2 * delta, 3 * delta]))
    if status == "unfinished":
        row["outcome_A"] = "failed"
        row["outcome_B"] = "incomplete"
    return row


class ObserverTests(unittest.TestCase):
    def summarize(self, rows, legacy=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.csv"
            header = BASE if legacy else BASE + RAW + OUTCOMES
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=header, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            return run(path, Path(tmp))

    def test_each_operator_has_equal_weight(self):
        result = self.summarize(
            [pair(), pair(trial=2, delta=-3), pair("P2", delta=4, order="BA")]
        )
        self.assertEqual(result["eligible_pairs"], 3)
        self.assertEqual(result["eligible_operators"], 2)
        self.assertEqual(result["eligible_orders"], {"AB": 2, "BA": 1})
        self.assertEqual(
            result["summary"]["B_minus_A_steps"], {"q1": -0.5, "median": 1, "q3": 2.5}
        )
        self.assertEqual(result["summary"]["B_minus_A_config_s"]["median"], 2)
        self.assertEqual(result["summary"]["B_minus_A_active_s"]["median"], 3)

    def test_unverified_or_incomplete_pairs_cannot_enter_summary(self):
        result = self.summarize(
            [
                pair(status="unpaired", order="BA"),
                pair("P2", status="unfinished"),
                pair("P3", status="unchecked"),
                pair("P4", status="unverified_match"),
            ]
        )
        self.assertEqual(result["excluded_pairs"], 4)
        self.assertEqual(result["eligible_operators"], 0)
        self.assertEqual(result["route_outcomes"]["A_failed"], 1)
        self.assertEqual(result["route_outcomes"]["B_incomplete"], 1)
        self.assertIsNone(result["summary"])

    def test_legacy_deltas_report_no_estimated_raw_times(self):
        result = self.summarize([pair()], legacy=True)
        self.assertIsNone(result["route_outcomes"])
        self.assertEqual(set(result["summary"]), set(DELTAS))
        self.assertIsNone(result["summary"]["B_minus_A_steps"]["q1"])

    def test_inconsistent_data_rejected(self):
        for key, value in [
            ("operator", "<invalid>"),
            ("order", "AA"),
            ("outcome_A", "failed"),
            ("B_minus_A_steps", "0.5"),
            ("B_minus_A_config_s", "nan"),
            ("A_config_s", "30"),
            ("run_B", "different"),
            ("B_minus_A_active_s", "99"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summarize([{**pair(), key: value}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.summarize([pair(), pair()])
