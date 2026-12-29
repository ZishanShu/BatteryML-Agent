"""NP-07 synthetic cache integrity tests. No download, model or inference required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.protocol_validation import advisor_data


class AdvisorData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = {}
        for split, names in advisor_data.groups().items():
            n = len(names)
            cls.reference[f"ids_{split}"] = np.asarray(names)
            cls.reference[f"X_{split}"] = np.zeros((n, 1000), dtype=np.float32)
            cls.reference[f"y_{split}"] = np.arange(200, 200 + n, dtype=np.float32)
            cls.reference[f"padded_{split}"] = np.arange(n) < advisor_data.PADDED[split]

    def test_split_and_safe_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "dataset.npz"
            np.savez_compressed(file, **self.reference)
            data = advisor_data.load(Path(root))
            self.assertEqual(len(data), 12)
            for split, count in [("train", 41), ("primary", 42), ("secondary", 40)]:
                self.assertEqual(data[f"X_{split}"].shape, (count, 1000))
            self.assertEqual(
                len(
                    set(np.concatenate([data[f"ids_{k}"] for k in advisor_data.PADDED]))
                ),
                123,
            )
            self.assertNotIn("MATR_b2c1", data["ids_primary"])

    def test_reject_inconsistent_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "dataset.npz"
            np.savez_compressed(file, **self.reference)
            file.with_name("manifest.json").write_text('{"dataset_sha256":"mismatch"}')
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                advisor_data.load(file)

    def test_invalid_fields(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "dataset.npz"
            changes = [
                ("ids_primary", self.reference["ids_primary"][::-1]),
                ("ids_secondary", self.reference["ids_secondary"].astype(object)),
                ("X_train", np.zeros((41, 999), dtype=np.float32)),
                ("X_secondary", np.full((40, 1000), np.inf, dtype=np.float32)),
                ("y_primary", np.full(42, 100.0)),
                ("y_primary", np.full(42, 500.5)),
                ("y_primary", np.full(42, np.nan)),
                ("y_primary", np.ones((42, 1))),
                ("padded_train", np.zeros(41, dtype=bool)),
                ("padded_secondary", np.ones(40, dtype=int)),
                ("extra", np.array([])),
            ]
            for field, value in changes:
                with self.subTest(field=field):
                    np.savez_compressed(file, **{**self.reference, field: value})
                    with self.assertRaises(ValueError):
                        advisor_data.load(file)
