"""NP-07. Optional retrospective comparison on archived observed-cycle SOH rows."""

import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from batteryml import DataBundle, ZScoreDataTransformation
from batteryml.builders import MODELS
from batteryml_web.agent.config_advisor import catalog
from batteryml_web.core.config_task import TASK_SOH

ROOT = Path(__file__).resolve().parents[2]
# The audited NP-03b matrix has no ID columns. Pin its exact row order and values.
CHECKS_SHA256 = "d9899b0e5001763140ad08a3c06d91e0ee76874fba213f60915a1007d00fe988"
TRAIN_ROWS = 5570
TEST_ROWS = 6116
SOURCES = {
    "ridge_default": "08af95436908650b343742b7e2997d14ed6865d058feb56d092cba024f4addbe",
    "xgb_default": "333272f82f4b69abbf5b7c6bfc7b71ef8716a00d7f3c5ea58cae257be13b8745",
    "rf_default": "0e60f5486a6c6be0422c8580ee050e0d99383efe503dbee3492bcf05419eadc6",
}


def _read(checks):
    data = checks.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKS_SHA256:
        raise ValueError("Expected the audited NP-03b soh_raw_checks.npz")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        x, y = z["X"], z["y"]
    if (
        x.shape != (TRAIN_ROWS + TEST_ROWS, 37)
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Unexpected SOH matrix")
    return torch.from_numpy(x), torch.from_numpy(y)


def _predict(spec, x, y, test_x):
    label_scale = ZScoreDataTransformation()
    bundle = DataBundle(
        x,
        y,
        test_x,
        torch.zeros(len(test_x)),
        feature_transformation=ZScoreDataTransformation(),
        label_transformation=label_scale,
    )
    model = MODELS.build(spec)
    model.fit(bundle)
    pred = label_scale.inverse_transform(model.predict(bundle)).detach().cpu().numpy()
    if pred.shape != (len(test_x),) or not np.isfinite(pred).all():
        raise ValueError("Invalid SOH prediction vector")
    return pred.astype(float)


def score_soh(checks: Path, out: Path) -> dict:
    """Fit each fixed catalog entry once. Both policies share its prediction vector."""
    checks, out = Path(checks), Path(out)
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError("Expected an empty SOH output directory")
    entries = catalog(ROOT, "MATR", TASK_SOH, "method")
    if {k: v["source_sha256"] for k, v in entries.items()} != SOURCES:
        raise ValueError("The fixed MATR SOH catalog has changed")
    x, y = _read(checks)
    configs = {}
    predictions = {}
    for key, entry in entries.items():
        spec = dict(entry["model_spec"])
        if key in ("xgb_default", "rf_default"):
            spec.update(random_state=0, n_jobs=1)
        configs[key] = spec
        predictions[key] = _predict(
            spec, x[:TRAIN_ROWS], y[:TRAIN_ROWS], x[TRAIN_ROWS:]
        )
    target = y[TRAIN_ROWS:].numpy().astype(float)
    result = {}
    for key, pred in predictions.items():
        err = pred - target
        result[key] = {
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "negative_count": int((pred < 0).sum()),
        }
    with (out / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "target_ratio", *predictions])
        writer.writerows(
            zip(range(TEST_ROWS), target, *predictions.values(), strict=True)
        )
    info = {
        "scope": "Optional retrospective observed-cycle SOH estimation. Fixed default models, one fit each, no tuning or clipping.",
        "checks_sha256": CHECKS_SHA256,
        "config_sha256": SOURCES,
        "models": configs,
        "baseline": "ridge_default",
        "train_rows": TRAIN_ROWS,
        "test_rows": TEST_ROWS,
        "index": "Zero-based test_row maps to source row train_rows + test_row, in the audited NP-03b order.",
        "units": "SOH ratio",
        "preprocessing": "Training-only Z-scores for 37 features and ratio target. Full-cycle signals can encode indirect capacity information.",
        "versions": {
            k: version(k) for k in ("torch", "numpy", "scikit-learn", "xgboost")
        },
    }
    for name, summary in (("scores", result), ("provenance", info)):
        with (out / (name + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return result
