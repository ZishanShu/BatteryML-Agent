"""NP-03a/05. Synthetic adversarial checks, no downloads or private inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from batteryml import BatteryData, CycleData, VoltageCapacityMatrixFeatureExtractor
from scripts.protocol_validation import archive, matr
from scripts.protocol_validation.lifetime import scores


class ProtocolLifetime(unittest.TestCase):
    def test_cutoff_and_controls(self):
        extractor = VoltageCapacityMatrixFeatureExtractor(
            diff_base=8,
            max_cycle_index=98,
            cycles_to_keep=98,
            use_precalculated_qdlin=True,
        )
        values = np.linspace(0, 1, 1000)
        cell = BatteryData(
            "fixture",
            cycle_data=[
                CycleData(i + 1, Qdlin=values * i / 100, discharge_capacity_in_Ah=[1.1])
                for i in range(110)
            ],
        )
        features, checks = matr.intervention(cell, extractor)
        self.assertEqual(tuple(features.shape), (1, 1000))
        self.assertEqual(checks["future"], 0)
        self.assertEqual(checks["truncate"], 0)
        self.assertGreater(checks["selected_98"], 0)

        class Leak:
            def process_cell(self, c):
                return (
                    extractor.process_cell(c)
                    + c.cycle_data[-1].discharge_capacity_in_Ah[0]
                )

        with self.assertRaisesRegex(ValueError, "Window controls"):
            matr.intervention(cell, Leak())
        self.assertEqual(cell.cycle_data[-1].discharge_capacity_in_Ah, [1.1])

    def test_continuations_are_not_new_cells(self):
        self.assertEqual(list(matr.sources("MATR_b1c2")), [(1, 2), (2, 9)])
        with self.assertRaises(ValueError):
            list(matr.sources("MATR_b2c9"))
        with self.assertRaises(ValueError):
            list(matr.sources("MATR_b3c7"))

    def test_saved_state_and_refit_are_distinct(self):
        vals = torch.tensor([1.0, 2.0, 3.0, 10.0])
        z = matr.compare_soh_scale(
            vals, 3, ([0.0, 1.0, 2.0], [9.0]), np.array([1.0]), np.array([1.0])
        )
        self.assertTrue(z["archive_transform_exact"])
        self.assertFalse(z["train_refit_allclose_1e_5"])
        self.assertAlmostEqual(z["train_refit_mean_max_abs"], 1.0)

    def test_finite_targets_percentage_and_offset(self):
        d = scores([200, 300], [230, 240])
        self.assertEqual(d["within_15pct"], 1)
        self.assertAlmostEqual(d["mape_pct"], 17.5)
        offset = scores([100, 200], [130, 140])
        self.assertGreater(offset["mape_pct"], d["mape_pct"])
        self.assertEqual(offset["mae_cycles"], d["mae_cycles"])
        for bad in ([], [0], [1, -3], [float("nan")]):
            with self.assertRaises(ValueError):
                scores(bad, bad)
        with self.assertRaises(ValueError):
            scores([1], [1, 2])

    def test_archive_rejects_unknown_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "not_study_data.zip"
            p.write_bytes(b"not the archive")
            with self.assertRaises(ValueError):
                archive.read_v3(p)

    def test_public_fits_keep_holdout_labels_out(self):
        from scripts.protocol_validation.public_matr import evaluate

        rng = np.random.default_rng(1)
        x = torch.tensor(rng.normal(size=(19, 24)), dtype=torch.float32)
        rows = [
            {"split": split, "label": 350 + i * 7, "padded": i in (1, 17)}
            for i, split in enumerate(["train"] * 16 + ["primary"] * 2 + ["secondary"])
        ]
        changed = [dict(r) for r in rows]
        changed[16]["label"] = 2345
        first = evaluate(x, rows)
        second = evaluate(x, changed)
        self.assertEqual(first["native"]["train"], 16)
        self.assertEqual(first["crossings_only_refit"]["train"], 15)
        self.assertEqual(first["crossings_only_refit"]["primary"]["xgb"]["n"], 1)
        self.assertNotIn("crossings_only_refit_xgb", rows[17])
        self.assertEqual(first["native"]["secondary"], second["native"]["secondary"])
        self.assertNotEqual(first["native"]["primary"], second["native"]["primary"])
        for left, right in zip(rows[16:], changed[16:]):
            for k in ("xgb", "PLSR", "Ridge_1", "PCR"):
                self.assertEqual(left["native_" + k], right["native_" + k])
