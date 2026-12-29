"""NP-07. Extract unscaled MATR matrices for the fixed recommendation experiment."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import yaml

from batteryml import RULLabelAnnotator, VoltageCapacityMatrixFeatureExtractor

from .guidance import configurations
from .lifetime import ROOT
from .matr import FILES, intervention, read_cell, sha, sources

BATCHES = (*FILES, "MATR_batch_20180412.mat")
PADDED = {"train": 20, "primary": 21, "secondary": 40}
CONFIGS = {
    "primary": "ce3e35629429b988426d0a0b9da867e7c4411a949715dad61597b5684483a0f7",
    "secondary": "65cff0cd37c246a42d6000146ecc072002a55b1339ea685da620deeda6a562a0",
}


def groups(cfg=None):
    if cfg is None:
        cfg = configurations()
    if {k: v["sha256"] for k, v in cfg.items()} != CONFIGS:
        raise ValueError("Reference MATR configuration changed")
    names = {
        "train": cfg["primary"]["train_ids"],
        **{k: v["test_ids"] for k, v in cfg.items()},
    }
    records = [
        r
        for ids in names.values()
        for name in ids
        for r in sources(name, secondary=True)
    ]
    if len(records) != len(set(records)):
        raise ValueError("Physical source overlap")
    return names


def load(path: Path):
    """Validate the fixed split and return arrays without deserializing objects."""
    path = Path(path)
    if path.is_dir():
        path = path / "dataset.npz"
    manifest = path.with_name("manifest.json")
    if manifest.is_file() and path.name == "dataset.npz":
        info = json.loads(manifest.read_text())
        if (
            info.get("dataset_sha256") != sha(path)
            or info.get("config_sha256") != CONFIGS
        ):
            raise ValueError("Input matrix or configuration fingerprint mismatch")
    with np.load(path, allow_pickle=False) as z:
        expected = {f"{k}_{s}" for s in PADDED for k in ("X", "y", "ids", "padded")}
        if sorted(z.files) != sorted(expected):
            raise ValueError("Unexpected matrix fields")
        data = {k: z[k] for k in expected}
    for split, names in groups().items():
        x, y, ids, padded = (
            data[f"{key}_{split}"] for key in ("X", "y", "ids", "padded")
        )
        n = len(names)
        if ids.dtype.kind != "U" or not np.array_equal(ids, names):
            raise ValueError(f"{split} IDs differ from the reference order")
        if x.shape != (n, 1000) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {split} feature matrix")
        if (
            y.shape != (n,)
            or y.dtype.kind not in "if"
            or not np.isfinite(y).all()
            or (y <= 100).any()
            or (y != np.floor(y)).any()
        ):
            raise ValueError(f"Invalid {split} cycle labels at cutoff 100")
        if (
            padded.shape != (n,)
            or padded.dtype != np.bool_
            or padded.sum() != PADDED[split]
        ):
            raise ValueError(f"Unexpected {split} padding")
    return data


def prepare(raw, out):
    configs = configurations()
    names = groups(configs)
    cfg = yaml.safe_load((ROOT / configs["primary"]["path"]).read_text())
    options = cfg["feature"]
    options.pop("name")
    extract = VoltageCapacityMatrixFeatureExtractor(**options)
    annotate = RULLabelAnnotator()
    data, checks = {}, {}
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(raw / k, "r")) for k in BATCHES]
        for split, ids in names.items():
            features, targets, padding = [], [], []
            for name in ids:
                cell, counters = read_cell(handles, name, lifetime_only=True)
                if not np.array_equal(counters[:99], np.arange(2, 101)):
                    raise ValueError(f"Unverified physical cutoff for {name}")
                x, checks[name] = intervention(cell, extract)
                y = annotate.process_cell(cell).item()
                threshold = cell.nominal_capacity_in_Ah * annotate.eol_soh
                crossing = next(
                    (
                        j + 2
                        for j, c in enumerate(cell.cycle_data)
                        if max(c.discharge_capacity_in_Ah) <= threshold
                    ),
                    None,
                )
                if y != (len(cell.cycle_data) + 2 if crossing is None else crossing):
                    raise ValueError(f"Unexpected endpoint for {name}")
                features.append(x.numpy().ravel())
                targets.append(y)
                padding.append(crossing is None)
                if len(checks) % 10 == 0:
                    print(len(checks), name, flush=True)
            data[f"X_{split}"] = np.stack(features)
            data[f"y_{split}"] = np.array(targets, dtype=np.float32)
            data[f"ids_{split}"] = np.asarray(ids)
            data[f"padded_{split}"] = np.asarray(padding)
    path = out / "dataset.npz"
    np.savez_compressed(path, **data)
    load(path)
    info = {
        "config_sha256": CONFIGS,
        "dataset_sha256": sha(path),
        "cutoff": 100,
        "source_sha256": {k: sha(raw / k) for k in BATCHES},
        "padded": PADDED,
        "source_counters_2_through_100_verified": len(checks),
        "feature_max_absolute_deltas": checks,
    }
    (out / "manifest.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if ROOT in out.parents and ROOT / "runs" not in out.parents:
        parser.error("Use a new folder under runs/ or outside this checkout")
    out.mkdir(parents=True, exist_ok=False)
    prepare(args.raw, out)


if __name__ == "__main__":
    main()
