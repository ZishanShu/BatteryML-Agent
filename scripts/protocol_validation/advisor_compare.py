"""NP-07. Score frozen recommendations, fixed defaults and training-only selectors."""

import argparse
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .advisor_data import load
from .advisor_scoring import _fit, score
from .advisor_trials import digest, dump, fresh, read_frozen, requests_for_trials
from .lifetime import scores

BASELINE = "xgb_default"
TRIALS = ("xgb_standard", "method_standard")


def paired(y, pred, reference):
    """Test cells are the sampling units. Retraining uncertainty is excluded."""
    delta = np.abs(pred - y) - np.abs(reference - y)
    sampled = np.random.default_rng(0).choice(delta, size=(10000, len(y)), replace=True)
    low, high = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
    return {
        "delta_mae_cycles": float(delta.mean()),
        "paired_cell_bootstrap_95": [float(low), float(high)],
        "lower_abs_error": int((delta < 0).sum()),
        "higher_abs_error": int((delta > 0).sum()),
        "equal_abs_error": int((delta == 0).sum()),
    }


def comparison(predictions, chosen):
    y = predictions["label"].to_numpy(float)
    base = predictions[BASELINE].to_numpy(float)
    return {
        arm: {
            "choice": key,
            **scores(y, predictions[key].to_numpy(float)),
            **paired(y, predictions[key].to_numpy(float), base),
        }
        if key
        else None
        for arm, key in chosen.items()
    }


def shortlist(choices, cv):
    """Exploratory. Pool distinct method picks, then select by training MAE only."""
    offered = {
        choices["method_" + order] for order in ("standard", "reverse", "rotate")
    }
    keys = [k for k in cv if k in offered]
    return keys, min(keys, key=cv.get) if keys else None


def matched_budget(keys, report):
    """Uniform subsets, without replacement. Score a CV rule with the same number of fits."""
    if not keys:
        return None
    cv = report["cv_mae"]
    winners = [min(subset, key=cv.get) for subset in combinations(cv, len(keys))]
    maes = [report["scores"][key]["primary"]["mae_cycles"] for key in winners]
    chosen_mae = report["scores"][min(keys, key=cv.get)]["primary"]["mae_cycles"]
    return {
        "scope": "Post hoc sensitivity only. Enumerate every equal-size set, choose within each by the same training-only CV rule. Costs count distinct configurations, excluding LLM requests.",
        "keys": keys,
        "subsets": len(winners),
        "mean_primary_mae": float(np.mean(maes)),
        "median_primary_mae": float(np.median(maes)),
        "strictly_better_than_shortlist": sum(m < chosen_mae for m in maes),
        "equal_to_shortlist": sum(m == chosen_mae for m in maes),
    }


def run(data_path, frozen, out, soh_checks=None):
    choices = read_frozen(frozen)
    prompts = dict(requests_for_trials())
    configs = {
        k: v["model_spec"] for k, v in prompts["method_standard"]["choices"].items()
    }
    out = fresh(out)
    data = load(data_path)
    tests = {
        key: tuple(data[f"{prefix}_{key}"] for prefix in ("X", "y", "ids", "padded"))
        for key in ("primary", "secondary")
    }
    x, y = data["X_train"], data["y_train"]
    report = score(x, y, data["ids_train"], tests, configs, out)
    xgb_keys = prompts["xgb_standard"]["choices"]
    cv_xgb = min(xgb_keys, key=report["cv_mae"].get)
    keys, pick = shortlist(choices, report["cv_mae"])
    selected = {
        "default": BASELINE,
        **{trial: choices[trial] for trial in TRIALS},
        "cv_xgb": cv_xgb,
        "cv_method": report["winner"],
        "exploratory_shortlist_cv": pick,
    }
    pred = pd.read_csv(out / "predictions.csv", float_precision="round_trip")
    primary = pred[pred.split == "primary"]
    observed = primary[~primary.padded]
    # Separate post hoc sensitivity. Reuse the choices from the full training protocol.
    # Do not solicit new advice, tune, or replace the headline comparison.
    train = ~data["padded_train"]
    measured = ~data["padded_primary"]
    cases = observed[["cell", "label"]].copy()
    for key in dict.fromkeys(k for k in selected.values() if k):
        cases[key] = _fit(configs[key], x[train], y[train], data["X_primary"][measured])
    cases.to_csv(out / "crossings_only_refit.csv", index=False)
    comparisons = {
        key: comparison(frame, selected)
        for key, frame in {
            "primary": primary,
            "observed": observed,
            "secondary": pred[pred.split == "secondary"],
            "crossings_only_refit": cases,
        }.items()
    }
    order = {}
    for mode in ("xgb", "method"):
        order[mode] = []
        for label in ("standard", "reverse", "rotate"):
            key = choices[mode + "_" + label]
            order[mode].append(
                {
                    "order": label,
                    "choice": key,
                    "primary_mae_cycles": report["scores"][key]["primary"]["mae_cycles"]
                    if key
                    else None,
                }
            )
    summary = {
        "trials": choices,
        "comparisons": comparisons,
        "order_sensitivity": order,
        "exploratory_equal_budget": matched_budget(keys, report),
        "primary_endpoint": "Mean absolute error in total-life cycles on all 42 primary cells using native labels. Lower is better.",
        "scope": "Retrospective. The advisor sees task metadata only. Primary contains 21 padded labels, secondary contains 40 of 40. Observed reuses the 41-cell fit. Crossings-only refit uses 21 training cells and the same model choices. Intervals resample paired held-out cells, conditional on these fits.",
        "lock_sha256": digest(frozen / "lock.json"),
        "data_sha256": digest(
            data_path / "dataset.npz" if data_path.is_dir() else data_path
        ),
        "packages": {
            k: version(k)
            for k in ["numpy", "torch", "xgboost", "pandas", "scikit-learn"]
        },
    }
    if soh_checks:
        from .advisor_soh import score_soh

        folder = out / "soh"
        folder.mkdir()
        values = score_soh(soh_checks, folder)
        summary["soh"] = {
            "default": values["ridge_default"],
            "selected": values.get(choices["soh_method"]),
            "choice": choices["soh_method"],
        }
    dump(out / "comparison.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "frozen", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--soh-checks", type=Path, help="Optional audited NP-03b soh_raw_checks.npz"
    )
    args = p.parse_args()
    results = run(args.data, args.frozen, args.out, args.soh_checks)
    for arm, stats in results["comparisons"]["primary"].items():
        if stats:
            print(arm, stats["choice"], round(stats["mae_cycles"], 3))
        else:
            print(arm, "No valid recommendation")


if __name__ == "__main__":
    main()
