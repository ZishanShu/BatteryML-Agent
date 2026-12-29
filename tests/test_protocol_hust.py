"""NP-04. Exercise HUST input checks and cycle identity on synthetic cells."""

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.protocol_validation.hust import KnownFrames, prepare, record, scores


class HUSTValidation(unittest.TestCase):
    def test_wrong_hash_fails_before_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "our_data.zip"
            source.write_bytes(b"not the published zip")
            target = source.parent / "processed"
            with self.assertRaisesRegex(ValueError, "published HUST"):
                prepare(source, target)
            self.assertFalse(target.exists())

    def test_unlisted_pickle_global_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected class"):
            KnownFrames(io.BytesIO(b"cbuiltins\nstr\n.")).load()

    def test_error_tolerance_includes_equality(self):
        values = scores(np.array([100, 100, 100]), np.array([85, 115, 116]))
        self.assertEqual(values["n_within_15pct"], 2)

    def test_projection_preserves_native_features_and_target(self):
        from batteryml import BatteryData, CycleData

        # Synthetic analogues of a regular cell and a two-cycle offset.
        for first, crossing in ((1, 110), (3, None)):
            with self.subTest(first=first), tempfile.TemporaryDirectory() as temp:
                src = Path(temp) / "cell.pkl"
                out = src.parent / "projected"
                out.mkdir()
                cycles = [
                    CycleData(
                        cycle_number=n,
                        current_in_A=[-1.0] * 3,
                        voltage_in_V=[3.6, 2.8, 2.0],
                        discharge_capacity_in_Ah=[
                            0.0,
                            0.5 - n / 1000,
                            0.8 if n == crossing else 1.0,
                        ],
                    )
                    for n in range(first, first + 120)
                ]
                BatteryData(
                    cell_id="cell",
                    cycle_data=cycles,
                    nominal_capacity_in_Ah=1.0,
                    min_voltage_limit_in_V=2.0,
                    max_voltage_limit_in_V=3.6,
                ).dump(src)
                row = record(src, out)
                self.assertTrue(row["exact_x"] and row["exact_y"])
                self.assertEqual((row["base"], row["end"]), (first + 8, first + 98))
                self.assertEqual(row["crossing_cycle"], crossing)
                self.assertEqual(row["label"], 111 if crossing else 122)
                kept = BatteryData.load(out / src.name).cycle_data
                self.assertIsNone(kept[0].voltage_in_V)
                self.assertIsNotNone(kept[98].voltage_in_V)
                self.assertIsNotNone(kept[99 - first].voltage_in_V)
