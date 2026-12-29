"""NP-03b. Fixed SOH feature ablations on Supplementary Data 1 v3.

The 36c7acc source describes the requested extractor. The historical run used
cached rows, so associations with named channels are conditional on that mapping.
No raw cycles are reconstructed and the archived predictor is left unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .archive import parse, ridge

REVISION = "36c7acc35f9513279376791e0b3c7e2a1639a27d"
CONFIG_SHA = "08af95436908650b343742b7e2997d14ed6865d058feb56d092cba024f4addbe"
# batteryml/feature/soh_cycle.py, SOHVoltageCurveFeatureExtractor._cycle_block
CHANNELS = [f"voltage_sample_{i:02d}" for i in range(1, 33)] + [
    "voltage_mean",
    "voltage_min",
    "voltage_max",
    "current_abs_mean",
    "duration_in_s",
]
# All slices are zero-based, with the right endpoint excluded.
ARMS = {
    "same_cycle": slice(0, 37),
    "without_duration": slice(0, 36),
    "voltage_only": slice(0, 35),
    "voltage_curve_only": slice(0, 32),
    "duration_only": slice(36, 37),
    "current_and_duration": slice(35, 37),
    "without_voltage_max_exploratory": [i for i in range(37) if i != 34],
}


def _matched(cells, cycles):
    """Index by exact cell and cycle, including when the archive has gaps."""
    keys = list(zip(cells, cycles))
    lookup = {key: i for i, key in enumerate(keys)}
    if len(keys) != len(lookup) or len(cells) != len(cycles):
        raise ValueError("Each SOH row needs a unique (cell, cycle) key")
    pairs = [
        (i, lookup[c, t - 5]) for i, (c, t) in enumerate(keys) if (c, t - 5) in lookup
    ]
    if not pairs:
        raise ValueError("No exact same-cell five-cycle pairs")
    return np.array(pairs, dtype=int).T


def _predict(train, y, test):
    """Ridge with alpha 1, unpenalized intercept and training-only scaling.

    Re-standardizing stored z values cancels a positive affine transformation
    up to rounding. It cannot remove dependencies in the original raw signals.
    """
    center, scale = train.mean(0), train.std(0, ddof=1)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("A training feature has invalid or zero variance")
    # Fitting directly on ratios is equivalent to affine label scaling and inversion.
    return ridge((train - center) / scale, y, (test - center) / scale)


def _scores(y, pred, cells):
    error = pred - y
    grouped = np.unique(cells, return_inverse=True)[1].reshape(-1)
    cell_mse = np.bincount(grouped, weights=error**2) / np.bincount(grouped)
    sse = float(error @ error)
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "mean_cell_RMSE": float(np.sqrt(cell_mse).mean()),
        "negative_count": int((pred < 0).sum()),
        "top_two_SSE_share": float(np.sort(error**2)[-2:].sum() / sse) if sse else None,
    }


def _cohort(file, x, xt, y, yt, cells, cycles, *, lag=None, saved=None):
    a, b = np.arange(len(y)), np.arange(len(yt))
    if lag is not None:
        (a, prev_a), (b, prev_b) = lag
    pred = {"training_mean": np.full(len(b), y[a].mean())}
    if saved is not None:
        pred["archived"] = saved[b]
    for name, columns in ARMS.items():
        pred[name] = _predict(x[a][:, columns], y[a], xt[b][:, columns])
    if lag is not None:
        pred["lag_5_cycles"] = _predict(x[prev_a], y[a], xt[prev_b])
        pred["lag_5_voltage_curve_only"] = _predict(
            x[prev_a, :32], y[a], xt[prev_b, :32]
        )
    with file.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        fields = {"cell_id": cells[b], "target_cycle": cycles[b], "target_ratio": yt[b]}
        if lag is not None:
            fields["lagged_input_cycle"] = cycles[prev_b]
        writer.writerow([*fields, *pred])
        writer.writerows(zip(*fields.values(), *pred.values()))
    return {
        "n_train": len(a),
        "n_test": len(b),
        "scores": {k: _scores(yt[b], v, cells[b]) for k, v in pred.items()},
    }


def run(archive_path: Path, out: Path) -> dict:
    """Write JSON diagnostics and paired row-level predictions into a fresh output."""
    with ZipFile(archive_path) as z:
        base = "runs/soh_ridge/"
        meta = json.loads(z.read(base + "run.json"))
        config = z.read(base + "config_20261020134639.yaml")
        if (
            meta["git_commit"] != REVISION
            or hashlib.sha256(config).hexdigest() != CONFIG_SHA
        ):
            raise ValueError(
                "SOH revision or feature configuration differs from the study"
            )
        arrays, ids = parse(z.read(base + "predictions_seed_0_20261020134639.pkl"), 2)
    tc, tn, vc, vn = (np.asarray(seq) for seq in ids)
    train_cells, test_cells = set(tc), set(vc)
    if train_cells & test_cells or (len(train_cells), len(test_cells)) != (41, 42):
        raise ValueError("Invalid SOH cell partition")
    for cycles in (tn, vn):
        if np.any((cycles < 10) | (cycles % 5 != 0)):
            raise ValueError("SOH sample violates the MATR cycle policy")
    lag = _matched(tc, tn), _matched(vc, vn)
    if (lag[0].shape, lag[1].shape) != ((2, 5529), (2, 6074)):
        raise ValueError("Unexpected SOH five-cycle cohort")
    p, xm, xs, mu, sd, ys, x, ts, xt = arrays
    # Preserve historical single-precision label inversion and double predictions.
    y = ys * sd + mu
    yt = (ts.astype("f4") * sd.astype("f4") + mu.astype("f4")).astype(float)
    saved = p * sd + mu
    baseline = _scores(yt, saved, vc)
    if not all(
        np.isclose(baseline[key], meta["metrics"][key], atol=1e-8, rtol=0)
        for key in ("MAE", "RMSE")
    ):
        raise ValueError("Archived SOH score replay differs from run.json")
    selected = np.argsort(-np.abs(saved - yt))[:2]
    extremes = []
    for i in selected:
        extremes.append(
            {
                "cell": str(vc[i]),
                "cycle": int(vn[i]),
                "target": yt[i],
                "prediction": saved[i],
                "approx_voltage_max_V": xt[i, 34] * xs[34] + xm[34],
                "voltage_max_z": xt[i, 34],
                "approx_duration_stored_units": xt[i, 36] * xs[36] + xm[36],
            }
        )
    report = {
        "scope": "Local replay and fixed ablations on archived MATR SOH features",
        "commit": REVISION,
        "config_sha256": CONFIG_SHA,
        "run_id": meta["run_id"],
        "label": "Cycle maximum discharge capacity / first valid discharge capacity (ratio)",
        "sampling": "Start at cycle 10, stride 5. An observed-cycle estimate.",
        "train_cells": len(train_cells),
        "test_cells": len(test_cells),
        "overlap": 0,
        "columns_one_based": {str(i): name for i, name in enumerate(CHANNELS, 1)},
        "source": "batteryml/feature/soh_cycle.py and batteryml/label/soh.py at reported commit",
        "feature_trace": (
            "Linear resampling by index over the entire finite voltage trace, then three "
            "voltage summaries, mean absolute current, and last minus first finite timestamp. "
            "MATR copies raw t into time_in_s. Physical time units require source verification."
        ),
        "arm_columns_one_based": {
            k: np.arange(1, 38)[v].tolist() for k, v in ARMS.items()
        },
        "lag_arms": "Exact same-cell t-5 features for t, all columns or columns 1-32.",
        "ridge": "alpha=1, intercept, feature scaling refit on each eligible training arm",
        "train_abs_mean_z_max": float(np.abs(x.mean(0)).max()),
        "train_abs_sample_sd_z_minus_1_max": float(np.abs(x.std(0, ddof=1) - 1).max()),
        "approx_train_voltage_max_range_V": [
            x[:, 34].min() * xs[34] + xm[34],
            x[:, 34].max() * xs[34] + xm[34],
        ],
        "largest_archived_errors": extremes,
        "full": _cohort(out / "soh_predictions.csv", x, xt, y, yt, vc, vn, saved=saved),
        "matched": _cohort(out / "soh_matched.csv", x, xt, y, yt, vc, vn, lag=lag),
        "limits": (
            "Cached inputs. Column names follow the requested configuration, not an independent "
            "raw-data replay. All rows retained within each cohort. Only the lag arms use t-5 "
            "to estimate t. Duration, current and the completed trace can encode capacity. "
            "The voltage-maximum removal was motivated by test outliers and is descriptive. "
            "No arm proves absence of leakage or validates pre-discharge prediction."
        ),
    }
    with (out / "soh.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report
