"""Exercise the native MATR split and early features using tiny synthetic cells."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from batteryml import BatteryData, CycleData, VoltageCapacityMatrixFeatureExtractor
from batteryml_web.core.comparison_data import REFERENCE, check_reference, load_primary


def _cell(name):
    cycles = [
        CycleData(cycle_number=i, discharge_capacity_in_Ah=[1.1]) for i in range(1, 102)
    ]
    for index, value in ((8, 1.0), (98, 0.75), (99, 0.5)):
        cycles[index].additional_data["Qdlin"] = [value] * 1000
    return BatteryData(name, cycle_data=cycles, nominal_capacity_in_Ah=1.1)


class ComparisonData(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.ref = self.root / REFERENCE
        self.ref.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / REFERENCE, self.ref)
        self.data = self.root / "data/processed/MATR"
        self.data.mkdir(parents=True)

    def test_native_split_and_future_intervention(self):
        for b in (1, 2):
            for i in range(48):
                name = f"MATR_b{b}c{i}"
                _cell(name).dump(self.data / f"{name}.pkl")
        native = VoltageCapacityMatrixFeatureExtractor.process_cell

        def check_prefix(extractor, cell):
            self.assertEqual(len(cell.cycle_data), 99)
            return native(extractor, cell)

        with patch.object(
            VoltageCapacityMatrixFeatureExtractor, "process_cell", check_prefix
        ):
            arrays = load_primary(self.root)
        self.assertEqual(arrays["X_train"].shape, (41, 1000))
        self.assertEqual(arrays["X_primary"].shape, (42, 1000))
        self.assertEqual(arrays["X_train"].dtype, np.float32)
        self.assertEqual(arrays["ids_train"][0], "MATR_b1c1")
        self.assertEqual(arrays["ids_primary"][0], "MATR_b1c0")
        self.assertNotIn("MATR_b2c1", arrays["ids_primary"])
        self.assertTrue(set(arrays["ids_train"]).isdisjoint(arrays["ids_primary"]))
        np.testing.assert_array_equal(arrays["X_primary"], -0.25)
        np.testing.assert_array_equal(arrays["y_primary"], 103)
        self.assertTrue(arrays["padded_primary"].all())

        changed = _cell("MATR_b1c0")
        changed.cycle_data[99].additional_data["Qdlin"] = [0.123] * 1000
        changed.cycle_data[99].discharge_capacity_in_Ah = [0.75]
        changed.dump(self.data / "MATR_b1c0.pkl")
        after = load_primary(self.root)
        np.testing.assert_array_equal(after["X_primary"], arrays["X_primary"])
        self.assertEqual(after["y_primary"][0], 101)
        self.assertFalse(after["padded_primary"][0])

    def test_config_drift_and_missing_cells(self):
        with self.assertRaisesRegex(ValueError, "Missing MATR"):
            load_primary(self.root)
        self.ref.write_bytes(
            self.ref.read_bytes().replace(b"diff_base: 8", b"diff_base: 9")
        )
        with self.assertRaisesRegex(ValueError, "reference"):
            check_reference(self.root)

    def test_reject_redirected_pickle_directory(self):
        self.data.rmdir()
        self.data.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "inside the processed"):
            load_primary(self.root)

    def test_reject_aliases_and_mislabelled_cells(self):
        for b in (1, 2):
            for i in range(48):
                (self.data / f"MATR_b{b}c{i}.pkl").touch()
        alias = self.data / "MATR_b1c1_copy.pkl"
        alias.touch()
        with self.assertRaisesRegex(ValueError, "original"):
            load_primary(self.root)
        alias.unlink()
        _cell("MATR_b1c0").dump(self.data / "MATR_b1c1.pkl")
        with self.assertRaisesRegex(ValueError, "Cell ID"):
            load_primary(self.root)
        bad = _cell("MATR_b1c1")
        bad.cycle_data[98].cycle_number = 100
        bad.dump(self.data / "MATR_b1c1.pkl")
        with self.assertRaisesRegex(ValueError, "sequence"):
            load_primary(self.root)
        bad = _cell("MATR_b1c1")
        bad.cycle_data[98].additional_data.clear()
        bad.dump(self.data / "MATR_b1c1.pkl")
        with self.assertRaisesRegex(ValueError, "Qdlin"):
            load_primary(self.root)
