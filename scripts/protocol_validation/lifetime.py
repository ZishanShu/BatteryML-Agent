"""Matched MATR1 reference replay and a fresh CPU XGBoost fit on the archived inputs."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from batteryml.data.databundle import DataBundle
from batteryml.models.rul_predictors.xgb import XGBoostRULPredictor

from .archive import ridge

ROOT = Path(__file__).resolve().parents[2]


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


def refit(x, y, xt, yt):
    """Rebuild the actual BatteryML model. Features and labels already transformed."""
    features = [torch.as_tensor(v, dtype=torch.float32) for v in (x, y, xt, yt)]
    model = XGBoostRULPredictor()
    bundle = DataBundle(*features)
    model.fit(bundle)
    return model.predict(bundle).detach().cpu().numpy().astype(float)


def regressors(x, ys, xt):
    """One set of primary split hyperparameters for every test cohort."""
    base = ROOT / "configs/baselines/sklearn"
    cfg = {
        k: yaml.safe_load((base / k / "matr_1.yaml").read_text())
        for k in ["xgb", "pcr", "plsr", "ridge"]
    }
    if any(
        any(v[f] != cfg["xgb"][f] for f in cfg["xgb"] if f != "model")
        for v in cfg.values()
    ):
        raise ValueError("MATR1 cohort or preprocessing settings changed")
    if cfg["xgb"]["model"] != {"name": "XGBoostRULPredictor"}:
        raise ValueError("Unexpected XGBoost options")
    pcr = make_pipeline(
        PCA(n_components=cfg["pcr"]["model"]["n_components"], svd_solver="full"),
        LinearRegression(),
    )
    pls = PLSRegression(
        n_components=cfg["plsr"]["model"]["n_components"],
        scale=cfg["plsr"]["model"]["scale"],
    )
    return {
        "Ridge_1": ridge(x, ys, xt),
        "PCR": pcr.fit(x, ys).predict(xt),
        "PLSR": pls.fit(x, ys).predict(xt),
    }


def run(a, ids, runs, out):
    pred, _, _, mu, sd, ys, x, yt, xt = a

    def inv(z):
        return np.exp(z.reshape(-1) * sd + mu)

    y, train = inv(yt), inv(ys)
    if (y <= 100).any() or (train <= 100).any():
        raise ValueError("The offset analysis requires all lifetimes above 100.")
    saved = inv(pred)
    s = scores(y, saved)
    for k, expected, tol in [
        ("MAE", s["mae_cycles"], 0.001),
        ("RMSE", s["rmse_cycles"], 0.001),
        ("MAPE", s["mape_pct"] / 100, 1e-6),
    ]:
        if abs(runs[0]["metrics"][k] - expected) > tol:
            raise ValueError(
                "Saved " + k + " disagrees with inverse-transformed arrays"
            )
    direct = refit(x, ys, xt, yt)
    pp = {
        "training_median": np.full_like(y, np.median(train)),
        "training_mean": np.full_like(y, train.mean()),
        "XGBoost_saved": saved,
        "XGBoost_refit": inv(direct),
        **{k: inv(v) for k, v in regressors(x, ys, xt).items()},
    }
    errors = (saved - y) ** 2
    worst = np.argsort(-errors)[:2]
    report = {
        "scope": "Stored features. Constants in cycles, fixed regression fits, no tuning.",
        "train": len(train),
        "test": len(y),
        "overlap": len(set(ids[0]) & set(ids[2])),
        "input_shape": list(x.shape),
        "replayed_both_archives": True,
        "fit_vs_saved_max_delta_cycles": float(abs(pp["XGBoost_refit"] - saved).max()),
        "fit_equals_saved_transformed": bool(np.array_equal(pred, direct)),
        "largest_two": [
            {"cell": ids[2][j], "target": y[j], "predicted": saved[j]} for j in worst
        ],
        "largest_two_sse_pct": 100 * errors[worst].sum() / errors.sum(),
        "source_runs": [
            {
                "id": r["run_id"],
                "revision": r["git_commit"],
                "compute_seconds": r["elapsed_seconds"],
            }
            for r in runs[:2]
        ],
        "total_life": {k: scores(y, p) for k, p in pp.items()},
        "conditional_offset_100": {k: scores(y - 100, p - 100) for k, p in pp.items()},
    }
    with (out / "lifetime.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "target_cycles", *pp.keys()])
        w.writerows(zip(ids[2], y, *pp.values()))
    (out / "lifetime.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
