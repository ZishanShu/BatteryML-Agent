"""NP-07. Matched, training-only model selection and cell-level evaluation."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from batteryml import DataBundle, ZScoreDataTransformation
from batteryml.builders import MODELS

from .lifetime import scores

_ALLOWED = {
    "XGBoostRULPredictor": {"n_estimators", "max_depth", "learning_rate", "reg_lambda"},
    "RidgeRULPredictor": {"alpha"},
    "PLSRRULPredictor": {"n_components", "scale"},
    "PCRRULPredictor": {"n_components"},
}


def _cohort(features, labels, ids):
    x = np.asarray(features)
    y = np.asarray(labels)
    cells = list(ids)
    if (
        x.ndim != 2
        or not x.size
        or y.shape != (len(x),)
        or len(cells) != len(x)
        or any(not isinstance(c, str) or not c.strip() for c in cells)
        or x.dtype.kind not in "iuf"
        or y.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (y <= 0).any()
    ):
        raise ValueError(
            "Expected one finite feature row and positive lifetime per cell ID"
        )
    return x, y, cells


def _fit(spec, x, y, test_x):
    """Receive training labels only. Refit every transform on the current fold."""
    params = dict(spec)
    name = params["name"]
    if name in ("XGBoostRULPredictor", "PCRRULPredictor"):
        params["random_state"] = 0
    if name == "XGBoostRULPredictor":
        params["n_jobs"] = 1
    label_scale = ZScoreDataTransformation()
    data = DataBundle(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32).log(),
        torch.as_tensor(test_x, dtype=torch.float32),
        torch.zeros(len(test_x)),
        feature_transformation=ZScoreDataTransformation(),
        label_transformation=label_scale,
    )
    model = MODELS.build(params)
    model.fit(data)
    pred = model.predict(data).detach().double()
    cycles = label_scale.inverse_transform(pred).exp().cpu().numpy()
    if (
        cycles.shape != (len(test_x),)
        or not np.isfinite(cycles).all()
        or (cycles <= 0).any()
    ):
        raise ValueError(f"Invalid predicted lifetime from {name}")
    return cycles


def _write(path, columns):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def score(X_train, y_train, train_ids, tests, candidates, out):
    """Fit a fixed catalog on raw features and native total lifetimes.

    Pick the lowest pooled out-of-fold MAE. Equal scores retain the first
    catalog entry. The observed subset reuses the full training fit.
    """
    out = Path(out)
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError("Provide an empty scoring directory")
    if not candidates or set(tests) != {"primary", "secondary"}:
        raise ValueError("Expected candidates and both MATR test splits")
    for key, spec in candidates.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in {"split", "cell", "label", "padded", "fold"}
        ):
            raise ValueError("Expected a non-reserved model ID")
        name = spec.get("name")
        if name not in _ALLOWED or set(spec) - {"name"} - _ALLOWED[name]:
            raise ValueError(f"Unexpected model or settings for {key}")
    x, y, ids = _cohort(X_train, y_train, train_ids)
    if len(x) < 5:
        raise ValueError("At least five training cells are required")
    xs, ys, names, flags = [], [], [], []
    for key in ("primary", "secondary"):
        raw_x, raw_y, raw_ids, padded = tests[key]
        tx, ty, tc = _cohort(raw_x, raw_y, raw_ids)
        mask = np.asarray(padded)
        if (
            tx.shape[1] != x.shape[1]
            or mask.shape != ty.shape
            or mask.dtype.kind != "b"
        ):
            raise ValueError(
                f"Incompatible feature dimension or padding flags in {key}"
            )
        xs.append(tx)
        ys.append(ty)
        names.extend(tc)
        flags.extend(mask)
    if len(set(ids + names)) != len(ids) + len(names):
        raise ValueError("Duplicate or overlapping cell IDs")
    folds = list(KFold(n_splits=5, shuffle=True, random_state=0).split(x))
    fold_id = np.empty(len(y), dtype=int)
    oof = {key: np.empty(len(y)) for key in candidates}
    for i, (fit, valid) in enumerate(folds):
        fold_id[valid] = i
        for key, spec in candidates.items():
            oof[key][valid] = _fit(spec, x[fit], y[fit], x[valid])
    cv_mae = {key: scores(y, p)["mae_cycles"] for key, p in oof.items()}
    winner = min(cv_mae, key=cv_mae.get)
    test_x = np.concatenate(xs)
    test_y = np.concatenate(ys)
    primary = np.arange(len(names)) < len(xs[0])
    subsets = {
        "primary": primary,
        "secondary": ~primary,
        "observed": primary & ~np.asarray(flags),
    }
    predictions = {key: _fit(spec, x, y, test_x) for key, spec in candidates.items()}
    report = {
        "cv_mae": cv_mae,
        "winner": winner,
        "scores": {
            key: {
                split: scores(test_y[mask], pred[mask]) if mask.any() else None
                for split, mask in subsets.items()
            }
            for key, pred in predictions.items()
        },
    }
    _write(out / "folds.csv", {"fold": fold_id, "cell": ids, "label": y, **oof})
    _write(
        out / "predictions.csv",
        {
            "split": np.where(primary, "primary", "secondary"),
            "cell": names,
            "label": test_y,
            "padded": flags,
            **predictions,
        },
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
