"""Shared BatteryML cycle-life fits and train-only selection for NP-07 and NP-08."""

import json

import numpy as np
import torch
from sklearn.model_selection import KFold

from batteryml import DataBundle, ZScoreDataTransformation
from batteryml.builders import MODELS


def scores(y, p):
    t = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if (
        t.ndim != 1
        or not t.size
        or t.shape != p.shape
        or not np.isfinite([t, p]).all()
        or np.any(t <= 0)
    ):
        raise ValueError(
            "Expected finite aligned predictions and strictly positive targets"
        )
    e = np.abs(p - t)
    return {
        "n": len(t),
        "mae_cycles": float(e.mean()),
        "rmse_cycles": float(np.sqrt((e**2).mean())),
        "mape_pct": float((e / t).mean() * 100),
        "median_abs_cycles": float(np.median(e)),
        "max_abs_cycles": float(np.max(e)),
        "within_15pct": int((e <= t * 0.15).sum()),
        "acc15_pct": float((e <= t * 0.15).mean() * 100),
    }


def model_parameters(spec, seed):
    """Preserve library defaults except for explicit reproducibility controls."""
    params = dict(spec)
    name = params["name"]
    if name in ("XGBoostRULPredictor", "PCRRULPredictor"):
        params["random_state"] = seed
    if name == "XGBoostRULPredictor":
        params["n_jobs"] = 1
    return params


def fit(spec, x, y, test_x, *, seed=0, fitted=None):
    """Fit every transform on the current training fold. Never take test labels."""
    params = model_parameters(spec, seed)
    name = params["name"]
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
    if fitted is not None:
        # Record the effective defaults, including values resolved by XGBoost.
        if name == "XGBoostRULPredictor":
            booster = model.model.get_booster()
            fitted.update(
                rounds=booster.num_boosted_rounds(),
                config=json.loads(booster.save_config()),
            )
        else:
            fitted.update(
                {
                    k: v
                    for k, v in model.model.get_params(deep=True).items()
                    if type(v) in (int, float, bool, str, type(None))
                }
            )
    pred = model.predict(data).detach().double()
    cycles = label_scale.inverse_transform(pred).exp().cpu().numpy()
    if (
        cycles.shape != (len(test_x),)
        or not np.isfinite(cycles).all()
        or (cycles <= 0).any()
    ):
        raise ValueError(f"Invalid predicted lifetime from {name}")
    return cycles


def cross_validate(candidates, x, y, *, seed, progress=lambda _: None):
    """Pooled out-of-fold errors, with the same shuffled cell folds for each candidate."""
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(x))
    fold_id = np.empty(len(y), dtype=int)
    oof = {key: np.empty(len(y)) for key in candidates}
    for i, (train, valid) in enumerate(folds):
        progress(f"Training-only validation · fold {i + 1} of 5")
        fold_id[valid] = i
        for key, spec in candidates.items():
            oof[key][valid] = fit(spec, x[train], y[train], x[valid], seed=seed)
    cv_mae = {key: scores(y, p)["mae_cycles"] for key, p in oof.items()}
    return fold_id, oof, cv_mae
