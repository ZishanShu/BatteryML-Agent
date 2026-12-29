"""NP-03b. Exercise the native feature path and matched controls without raw data."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.protocol_validation.soh import CHANNELS, _cohort, _matched, _predict


class MatchedControls(unittest.TestCase):
    def test_matches_exact_cycle_in_same_cell_and_handles_gaps(self):
        target, prev = _matched(["a", "b", "a", "b", "a"], [15, 10, 10, 20, 25])
        self.assertEqual(target.tolist(), [0])
        self.assertEqual(prev.tolist(), [2])
        with self.assertRaisesRegex(ValueError, "unique"):
            _matched(["a", "a", "a"], [10, 10, 15])

    def test_training_scaling_and_ridge(self):
        # Sample SD of 1, 2, 3 is 1. Centered fit has slope 2 / (2+1).
        x = np.arange(1.0, 4.0).reshape(-1, 1)
        y = x.ravel()
        pred = _predict(x, y, np.array([[4.0], [1e8]]))
        self.assertAlmostEqual(pred[0], 2 + 2 * (2 / 3))
        self.assertAlmostEqual(pred[0], _predict(5 * x + 2, y, np.array([[22.0]]))[0])

    def test_matched_labels_are_never_shifted(self):
        cycles = np.array([10, 15, 20, 25])
        train, test = np.repeat("a", 4), np.repeat("b", 4)
        lag = _matched(train, cycles), _matched(test, cycles)
        x = np.random.default_rng(5).normal(size=(4, 37))
        y = np.array([1.0, 0.9, 0.8, 0.7])
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "controls.csv"
            _cohort(dest, x, x, y, y, test, cycles, lag=lag)
            with dest.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual([int(r["target_cycle"]) for r in rows], cycles[1:].tolist())
        self.assertEqual([float(r["target_ratio"]) for r in rows], y[1:].tolist())
        self.assertEqual(
            [int(r["lagged_input_cycle"]) for r in rows], cycles[:-1].tolist()
        )
        np.testing.assert_allclose(
            [float(r["lag_5_cycles"]) for r in rows], _predict(x[:-1], y[1:], x[:-1])
        )


class NativeSignalControls(unittest.TestCase):
    def setUp(self):
        from batteryml.data import BatteryData, CycleData
        from batteryml.feature.soh_cycle import SOHVoltageCurveFeatureExtractor
        from batteryml.label.soh import CycleSOHLabelAnnotator

        self.extractor = SOHVoltageCurveFeatureExtractor()
        self.annotator = CycleSOHLabelAnnotator(min_cycle=10, cycle_stride=5)
        # Discharge-only synthetic traces, exactly 1 A and timestamps in seconds.
        self.cell = BatteryData(
            "demo",
            cycle_data=[
                CycleData(
                    i,
                    voltage_in_V=[3.6, 3.1, 2.0],
                    current_in_A=[-1.0] * 3,
                    time_in_s=[0, 1800 * q, 3600 * q],
                    discharge_capacity_in_Ah=[0, q / 2, q],
                )
                for i, q in [(1, 1.0), (10, 0.75), (11, 0.5)]
            ],
        )

    def row(self):
        return self.extractor.process_cell_cycles(self.cell, [10])[0].numpy()

    def label(self):
        y, cycles = self.annotator.process_cell_cycles(self.cell)
        self.assertEqual(cycles, [10])
        return y.item()

    def test_capacity_perturbation_changes_target_only_and_future_is_unused(self):
        original = self.row()
        self.assertEqual(self.label(), 0.75)
        self.cell.cycle_data[1].discharge_capacity_in_Ah = [0, 0.25, 0.5]
        self.assertEqual(self.label(), 0.5)
        np.testing.assert_array_equal(self.row(), original)
        self.cell.cycle_data.pop()
        np.testing.assert_array_equal(self.row(), original)

    def test_completed_discharge_can_encode_capacity_indirectly(self):
        row = self.row()
        self.assertEqual(len(row), 37)
        self.assertEqual(self.extractor.describe()["summary_channels"], CHANNELS[32:])
        np.testing.assert_allclose(row[32:], [2.9, 2.0, 3.6, 1, 2700])
        # This identity is specific to the constant-current discharge fixture.
        self.assertEqual(row[35] * row[36] / 3600, self.label())
        self.cell.cycle_data[1].time_in_s[-1] += 300
        np.testing.assert_array_equal(self.row()[:-1], row[:-1])
        self.assertEqual(self.row()[-1], 3000)

    def test_earlier_observation_requires_rebuilding_the_voltage_grid(self):
        row = self.row()
        self.cell.cycle_data[1].voltage_in_V.pop()
        self.assertNotEqual(self.row()[31], row[31])
        self.assertNotEqual(self.row()[15], row[15])
