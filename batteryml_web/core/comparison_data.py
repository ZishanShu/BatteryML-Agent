"""One unscaled MATR primary matrix shared by every comparison arm."""

from __future__ import annotations

import hashlib
import re
from copy import copy
from pathlib import Path

import numpy as np
import yaml

REFERENCE = "configs/baselines/sklearn/xgb/matr_1.yaml"
# Same reference as scripts.protocol_validation.advisor_data, allowing CRLF checkouts.
_DIGEST = "ce3e35629429b988426d0a0b9da867e7c4411a949715dad61597b5684483a0f7"


def check_reference(root: Path) -> dict:
    """Refuse a modified baseline, split, observation window or target."""
    raw = (root / REFERENCE).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("Restore the reference MATR primary XGBoost configuration.")
    return yaml.safe_load(raw)


def _primary_paths(directory: Path):
    from batteryml import MATRPrimaryTestTrainTestSplitter

    if not directory.is_dir():
        raise ValueError("Preprocess MATR before comparing configurations.")
    if directory.parent.resolve() not in directory.resolve().parents:
        raise ValueError("MATR must resolve inside the processed data directory.")
    # The native splitter indexes only the second underscore-separated field.
    # Do not silently accept collisions such as MATR_b1c1_copy.pkl.
    for path in directory.glob("*.pkl"):
        if (
            not re.fullmatch(r"MATR_b[1-4]c[0-9]+", path.stem)
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ValueError("Expected original processed MATR cell files.")
    try:
        train, primary = MATRPrimaryTestTrainTestSplitter(str(directory)).split()
    except KeyError as exc:
        raise ValueError("Missing MATR primary cells. Reprocess MATR.") from exc
    ids = [p.stem for p in train + primary]
    if len(train) != 41 or len(primary) != 42 or len(set(ids)) != 83:
        raise ValueError("Unexpected or overlapping MATR primary split.")
    return {"train": train, "primary": primary}


def _row(path, extractor, annotator):
    from batteryml import BatteryData

    # Only trusted, locally preprocessed inputs. Do not accept uploaded pickles.
    cell = BatteryData.load(str(path))
    if cell.cell_id != path.stem:
        raise ValueError(f"Cell ID does not match {path.name}")
    # MATR preprocessing drops source cycle 1. Processed positions 8 and 98
    # correspond to source cycles 10 and 100. Only the label sees later cycles.
    early = copy(cell)
    early.cycle_data = cell.cycle_data[:99]
    if [c.cycle_number for c in early.cycle_data] != list(range(1, 100)):
        raise ValueError(f"Invalid early-cycle sequence for {path.stem}")
    for index in (8, 98):
        if np.shape(early.cycle_data[index].additional_data.get("Qdlin")) != (1000,):
            raise ValueError(f"Missing or invalid early Qdlin for {path.stem}")
    x = extractor.process_cell(early).detach().float().numpy().ravel()
    y = annotator.process_cell(cell).item()
    if x.shape != (1000,) or not np.isfinite(x).all() or not np.isfinite(y) or y <= 100:
        raise ValueError(f"Invalid features or cycle-life label for {path.stem}")
    # RULLabelAnnotator starts at 1 and adds one extra step only if no EOL occurs.
    return x, y, y == len(cell.cycle_data) + 2


def load_primary(root: Path) -> dict[str, np.ndarray]:
    """Use BatteryML's native splitter, extractor and annotator, one cell at a time."""
    from batteryml import RULLabelAnnotator, VoltageCapacityMatrixFeatureExtractor

    cfg = check_reference(root)
    groups = _primary_paths(root / cfg["train_test_split"]["cell_data_path"])
    params = {k: v for k, v in cfg["feature"].items() if k != "name"}
    extractor = VoltageCapacityMatrixFeatureExtractor(**params)
    annotator = RULLabelAnnotator()
    arrays = {}
    for split, paths in groups.items():
        rows = [_row(path, extractor, annotator) for path in paths]
        features, labels, padded = zip(*rows)
        arrays[f"X_{split}"] = np.stack(features)
        arrays[f"y_{split}"] = np.asarray(labels, dtype=np.float32)
        arrays[f"ids_{split}"] = np.asarray([p.stem for p in paths])
        arrays[f"padded_{split}"] = np.asarray(padded, dtype=bool)
    return arrays
