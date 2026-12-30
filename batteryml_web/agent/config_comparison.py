"""NP-08. One explicitly approved, project-local MATR primary comparison."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from batteryml_web.core.comparison_data import check_reference, load_primary
from batteryml_web.core.config_task import TASK_RUL
from batteryml_web.core.config_validator import validate_config

from . import config_advisor as advisor

BASELINE = "xgb_default"


class ComparisonError(RuntimeError):
    """Safe to display. Provider exceptions may contain credentials or raw replies."""


class _Archive:
    """Only package bytes produced by this click, never a recursive project export."""

    def __init__(self, project):
        if not project.is_dir():
            raise ValueError("Missing project")
        parent = project / "config_comparisons"
        parent.mkdir(exist_ok=True)
        if parent.is_symlink() or parent.resolve().parent != project.resolve():
            raise ValueError("Invalid comparison directory")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 - Python 3.10
        self.path = parent / f"matr_{stamp}_{uuid.uuid4().hex[:12]}"
        self.path.mkdir(mode=0o700)
        self.files = {}

    def save(self, name, payload):
        if name.endswith(".json"):
            payload = (
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
        data = payload.encode("utf-8")
        with (self.path / name).open("xb") as f:
            f.write(data)
        self.files[name] = data

    def csv(self, name, columns):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
        self.save(name, stream.getvalue())

    def finish(self):
        self.save(
            "sha256.json",
            {k: hashlib.sha256(v).hexdigest() for k, v in self.files.items()},
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in self.files.items():
                z.writestr(name, data)
        payload = buf.getvalue()
        with (self.path / "comparison.zip").open("xb") as f:
            f.write(payload)
        return payload


def _plan(root, credentials, seed, mode, budget, preview):
    if not all(
        str(credentials.get(k) or "").strip() for k in ("base_url", "api_key", "model")
    ):
        raise ValueError("Missing connection settings")
    if mode not in ("xgb", "method") or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid strategy or seed")
    reference = check_reference(root)
    request = advisor.build_request(
        root, dataset="MATR", task=TASK_RUL, mode=mode, ready=["MATR"], goal="accuracy"
    )
    menu = request["choices"]
    if preview is not None and list(preview.items()) != list(menu.items()):
        raise ValueError("The approved menu changed")
    if type(budget) is not int or not 1 <= budget <= len(menu):
        raise ValueError("Invalid search budget")
    configs = {}
    for key, entry in menu.items():
        cfg = {**reference, "model": entry["model_spec"]}
        # The project can only use the pinned non-model sections. The loader
        # below checks the actual data at root, independent of the process cwd.
        if not validate_config(cfg, require_data=False)["valid"]:
            raise ValueError("Invalid candidate")
        configs[key] = cfg
    if configs[BASELINE] != reference:
        raise ValueError("Changed default")
    order = np.random.default_rng(seed).permutation(len(menu))
    draws = [list(menu)[i] for i in order[:budget]]
    return request, configs, draws


def _data_info(data):
    info = {}
    ids = set()
    for split, n in (("train", 41), ("primary", 42)):
        digest = hashlib.sha256()
        for key, shape in (
            ("ids", (n,)),
            ("X", (n, 1000)),
            ("y", (n,)),
            ("padded", (n,)),
        ):
            arr = data[f"{key}_{split}"]
            if arr.shape != shape or arr.dtype.hasobject:
                raise ValueError("Unexpected MATR input")
            digest.update(arr.dtype.str.encode())
            digest.update(arr.tobytes())
        names = data[f"ids_{split}"].tolist()
        if len(set(names)) != n or ids.intersection(names):
            raise ValueError("Cell overlap")
        ids.update(names)
        info[split] = {
            "cells": names,
            "padded": int(data[f"padded_{split}"].sum()),
            "matrix_sha256": digest.hexdigest(),
        }
    return info


def _select(out, data, configs, draws, recommended, seed, progress):
    from batteryml_web.core.lifetime_scoring import cross_validate, model_parameters

    # Validation MAEs for baseline and LLM are diagnostic. Only sampled
    # candidates can win Random Search, and ties retain the first draw.
    candidates = {k: configs[k]["model"] for k in [*draws, BASELINE, recommended]}
    fold, oof, mae = cross_validate(
        candidates, data["X_train"], data["y_train"], seed=seed, progress=progress
    )
    winner = min(draws, key=mae.get)
    choices = {"default": BASELINE, "llm": recommended, "random_search": winner}
    out.csv(
        "folds.csv",
        {
            "cell": data["ids_train"],
            "fold": fold,
            "label": data["y_train"],
            "padded": data["padded_train"],
            **oof,
        },
    )
    # Persist decisions and executable settings before any holdout prediction.
    out.save(
        "selection.json",
        {
            "choices": choices,
            "draws": draws,
            "cv_mae_cycles": mae,
            "fit_parameters": {
                k: model_parameters(v, seed) for k, v in candidates.items()
            },
        },
    )
    for arm, key in choices.items():
        out.save(f"{arm}.yaml", yaml.safe_dump(configs[key], sort_keys=False))
    return choices, mae


def _evaluate(out, data, configs, choices, cv_mae, seed, progress):
    from batteryml_web.core.lifetime_scoring import fit, model_parameters, scores

    predictions, fitted = {}, {}
    for key in dict.fromkeys(choices.values()):
        progress(f"Fitting on all training cells · {key}")
        fitted[key] = {}
        predictions[key] = fit(
            configs[key]["model"],
            data["X_train"],
            data["y_train"],
            data["X_primary"],
            seed=seed,
            fitted=fitted[key],
        )
    out.save("fitted_parameters.json", fitted)
    y = data["y_primary"].astype(float)
    observed = ~data["padded_primary"]
    out.csv(
        "predictions.csv",
        {
            "cell": data["ids_primary"],
            "label": y,
            "padded": ~observed,
            **{arm: predictions[key] for arm, key in choices.items()},
        },
    )
    baseline = scores(y, predictions[BASELINE])["mae_cycles"]
    total_ss = float(np.sum((y - y.mean()) ** 2))
    rows, arms = [], {}
    for arm, key in choices.items():
        pred = predictions[key]
        result = scores(y, pred)
        result["r2"] = (
            1.0 - float(np.sum((pred - y) ** 2)) / total_ss if total_ss else None
        )
        result["delta_mae_cycles"] = result["mae_cycles"] - baseline
        result["cv_mae_cycles"] = cv_mae[key]
        rows.append({"arm": arm, "choice": key, **result})
        arms[arm] = {
            "choice": key,
            **result,
            "parameters": model_parameters(configs[key]["model"], seed),
            "observed_only": scores(y[observed], pred[observed])
            if observed.any()
            else None,
        }
    out.csv("metrics.csv", {k: [row[k] for row in rows] for k in rows[0]})
    return arms


def _versions():
    import sklearn
    import torch
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


def run_comparison(
    *,
    root: Path,
    project: Path,
    credentials: dict,
    seed=0,
    mode="xgb",
    budget=3,
    preview=None,
    progress=lambda _: None,
):
    """Run once on the session connection. Fail closed on invalid or missing advice."""
    out = None
    stage = "preflight"
    hint = "Check the active project, LLM settings, reference presets, seed and draw count."
    try:
        request, configs, draws = _plan(root, credentials, seed, mode, budget, preview)
        out = _Archive(project)
        plan = {
            "run_id": out.path.name,
            "dataset": "MATR",
            "split": "primary",
            "target": "total cycle life",
            "primary_metric": "MAE (cycles)",
            "seed": seed,
            "device": "cpu",
            "scope": mode,
            "baseline": BASELINE,
            "llm_requests": 1,
            "budget": budget,
            "draws": draws,
            "catalog": request["choices"],
            "rule": "Uniform without replacement. Lowest pooled train-only five-fold MAE. First draw breaks ties.",
            "versions": _versions(),
        }
        out.save("plan.json", plan)

        stage = "data"
        hint = "Check the 83 trusted, locally preprocessed MATR primary files in Prepare Data."
        progress("Loading the fixed MATR split and extracting early-cycle features")
        data = load_primary(root)
        info = _data_info(data)
        out.save("split.json", info)

        stage = "recommendation"
        hint = "Check the LLM connection and its support for JSON replies. No model was fitted."
        progress("Requesting one configuration from LLM Assistant")
        try:
            result = advisor.recommend(root, request, credentials=credentials)
        except advisor.InvalidAdvice as exc:
            hint = "The LLM reply was incomplete or outside the approved catalog. No model was fitted."
            out.save("recommendation.json", exc.record)
            raise
        record = result["record"]
        if yaml.safe_load(result["yaml"]) != configs[result["choice"]]:
            raise ValueError("Recommendation differs from approved preset")
        out.save("recommendation.json", {**record, "reason": result["reason"]})

        stage = "validation"
        hint = (
            "Training-only cross-validation failed. Check data and model dependencies."
        )
        choices, cv_mae = _select(
            out, data, configs, draws, result["choice"], seed, progress
        )
        stage = "evaluation"
        hint = "The final fit or evaluation failed. Check the saved selections and model dependencies."
        arms = _evaluate(out, data, configs, choices, cv_mae, seed, progress)
        stage = "export"
        hint = "Check project permissions and free disk space."
        progress("Saving predictions, metrics and configuration records")
        report = {
            **plan,
            "model": record["model"],
            "returned_model": record["returned_model"],
            "reason": result["reason"],
            "arms": arms,
            "padded_test_labels": info["primary"]["padded"],
            "interpretation": "Negative delta MAE favors the selected preset. Padded labels are included. Observed-only scores reuse the same fits.",
        }
        out.save("comparison.json", report)
        return {"directory": str(out.path), "archive": out.finish(), "report": report}
    except Exception as exc:  # noqa: BLE001 - sanitize all provider and fit errors
        # Never persist exception text, credentials, headers or provider error bodies.
        if out is not None:
            try:
                out.save(
                    "failure.json", {"stage": stage, "error_type": type(exc).__name__}
                )
            except OSError:
                pass
            hint += f" See config_comparisons/{out.path.name}/."
        raise ComparisonError(f"Comparison stopped during {stage}. {hint}") from None
