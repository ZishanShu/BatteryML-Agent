"""Protect direction of paired contrasts and counts in the suite figures."""

import unittest

import numpy as np

from batteryml_web.agent.config_comparison import _aggregate
from batteryml_web.agent.paper_figures import _performance, _selection


def _example():
    runs = []
    for seed in range(10):
        runs.append(
            {
                "seed": seed,
                "recommendations": {"a": "", "b": "", "c": ""},
                "draws": ["b", "c", "d"],
                "arms": {
                    "default": {"mae_cycles": 33, "choice": "a"},
                    "llm": {"mae_cycles": 10 + seed, "choice": "a" if seed else "b"},
                    "random_search": {"mae_cycles": 17, "choice": "b"},
                },
            }
        )
    return {"runs": runs, "catalog": list("abcd"), **_aggregate(runs)}


class TestComparisonFigures(unittest.TestCase):
    def test_signed_differences_and_diamonds(self):
        report = _example()
        plot = _performance([report] * 4)
        self.addCleanup(plot.clear)
        bottom = plot.axes[1]
        dots = [line for line in bottom.lines if line.get_marker() == "o"]
        self.assertEqual(len(dots), 4)
        np.testing.assert_array_equal(dots[0].get_ydata(), np.arange(10) - 7)
        mean = next(line for line in bottom.lines if line.get_marker() == "D")
        self.assertEqual(mean.get_ydata()[0], -2.5)

    def test_reuse_counts_and_unavailable_presets(self):
        xgb = _example()
        method = {**xgb, "catalog": [*xgb["catalog"], "e"]}
        plot = _selection([xgb, xgb, method, method])
        self.addCleanup(plot.clear)
        shortlists, chosen = [
            np.ma.asarray(ax.collections[0].get_array()).reshape(5, 8)
            for ax in plot.axes
        ]
        self.assertTrue(shortlists.mask[4, 0])
        self.assertEqual(shortlists[4, 4], 0)
        self.assertEqual(shortlists[0, 0], 10)
        self.assertEqual(chosen[0, 0], 9)
        np.testing.assert_array_equal(shortlists.sum(axis=0), [30] * 8)
        np.testing.assert_array_equal(chosen.sum(axis=0), [10] * 8)
