"""NP-08. One explicitly approved, project-local MATR primary comparison."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import statistics
import uuid
import zipfile
from collections import Counter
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


class _Files:
    """Write a seed directory into one shared, comparison-local archive."""

    def __init__(self, root, prefix, files):
        self.path = root / prefix
        self.prefix = prefix
        self.files = files

    def save(self, name, payload):
        if name.endswith(".json"):
            payload = (
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
        data = payload.encode("utf-8")
        with (self.path / name).open("xb") as f:
            f.write(data)
        self.files[self.prefix + name] = data

    def csv(self, name, columns):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
        self.save(name, stream.getvalue())


class _Archive(_Files):
    """Only package bytes produced by this click, never a recursive project export."""

    def __init__(self, project):
        if not project.is_dir():
            raise ValueError("Missing project")
        parent = project / "config_comparisons"
        parent.mkdir(exist_ok=True)
        if parent.is_symlink() or parent.resolve().parent != project.resolve():
            raise ValueError("Invalid comparison directory")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 - Python 3.10
        root = parent / f"matr_{stamp}_{uuid.uuid4().hex[:12]}"
        root.mkdir(mode=0o700)
        super().__init__(root, "", {})

    def seed_directory(self, seed):
        folder = _Files(self.path, f"seed_{seed}/", self.files)
        folder.path.mkdir()
        return folder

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


def _seed_list(seed, seeds):
    if seeds is None:
        seeds = [0 if seed is None else seed]
    elif seed is not None:
        raise ValueError("Provide either seed or seeds")
    if (
        not isinstance(seeds, (list, tuple, range))
        or not 1 <= len(seeds) <= 30
        or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected 1 to 30 distinct integer seeds in range")
    return list(seeds)


def _plan(root, credentials, mode, budget, preview):
    if not all(
        str(credentials.get(k) or "").strip() for k in ("base_url", "api_key", "model")
    ):
        raise ValueError("Missing connection settings")
    if mode not in ("xgb", "method"):
        raise ValueError("Invalid strategy")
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
    return request, configs


def _draw(configs, seed, budget):
    keys = list(configs)
    order = np.random.default_rng(seed).permutation(len(keys))
    return [keys[i] for i in order[:budget]]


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

    # Share folds and duplicate fits. A strategy cannot win with a candidate
    # outside its own shortlist, even if the diagnostic baseline scores better.
    eligible = {BASELINE, *draws, *recommended}
    candidates = {k: v["model"] for k, v in configs.items() if k in eligible}
    fold, oof, mae = cross_validate(
        candidates, data["X_train"], data["y_train"], seed=seed, progress=progress
    )

    def winner(shortlist):
        # Iterate in the common catalog order, independent of either proposal order.
        return min((k for k in candidates if k in shortlist), key=mae.get)

    choices = {
        "default": BASELINE,
        "llm": winner(recommended),
        "random_search": winner(draws),
    }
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
            "seed": seed,
            "choices": choices,
            "llm_candidates": list(recommended),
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
    arms = {}
    for arm, key in choices.items():
        pred = predictions[key]
        result = scores(y, pred)
        result["r2"] = (
            1.0 - float(np.sum((pred - y) ** 2)) / total_ss if total_ss else None
        )
        result["delta_mae_cycles"] = result["mae_cycles"] - baseline
        result["cv_mae_cycles"] = cv_mae[key]
        arms[arm] = {
            "choice": key,
            **result,
            "parameters": model_parameters(configs[key]["model"], seed),
            "observed_only": scores(y[observed], pred[observed])
            if observed.any()
            else None,
        }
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


def _stats(values):
    """No imputed zero variance for a single seed or undefined metric."""
    if any(v is None for v in values):
        return {"mean": None, "std": None}
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def _aggregate(runs):
    summary, frequencies, paired = {}, {}, {}
    for arm, example in runs[0]["arms"].items():
        rows = [run["arms"][arm] for run in runs]
        frequencies[arm] = dict(Counter(row["choice"] for row in rows))
        summary[arm] = {
            key: _stats([row[key] for row in rows])
            for key in example
            if key not in ("choice", "parameters", "observed_only", "n")
        }
    for reference in ("default", "random_search"):
        deltas = [
            run["arms"]["llm"]["mae_cycles"] - run["arms"][reference]["mae_cycles"]
            for run in runs
        ]
        paired[f"llm_minus_{reference}"] = {
            **_stats(deltas),
            "wins": sum(d < 0 for d in deltas),
            "ties": sum(d == 0 for d in deltas),
            "losses": sum(d > 0 for d in deltas),
        }
    return {"summary": summary, "paired": paired, "choice_counts": frequencies}


def _write_rows(out, name, rows):
    out.csv(name, {k: [row[k] for row in rows] for k in rows[0]})


def _metrics(out, runs):
    rows = []
    for run in runs:
        for arm, result in run["arms"].items():
            row = {
                k: v
                for k, v in result.items()
                if k not in ("parameters", "observed_only")
            }
            rows.append({"seed": run["seed"], "arm": arm, **row})
    _write_rows(out, "metrics.csv", rows)


def _export(out, plan, info, runs):
    aggregate = _aggregate(runs)
    rows = []
    for arm, measures in aggregate["summary"].items():
        row = {"arm": arm, "n_seeds": len(runs)}
        for metric, stats in measures.items():
            row.update({f"{metric}_{name}": value for name, value in stats.items()})
        rows.append(row)
    _write_rows(out, "summary.csv", rows)
    _write_rows(
        out,
        "paired_mae.csv",
        [
            {"contrast": name, "n_seeds": len(runs), **values}
            for name, values in aggregate["paired"].items()
        ],
    )
    _metrics(out, runs)
    report = {
        **plan,
        **aggregate,
        "runs": runs,
        "model": runs[0]["model"],
        "returned_model": runs[0]["returned_model"],
        "padded_test_labels": info["primary"]["padded"],
        "interpretation": (
            "Negative paired MAE favors the LLM. Sample SD across seeds uses n-1 "
            "and is unavailable for one seed. All seeds reuse the same held-out cells. "
            "Observed-only scores reuse the full fits."
        ),
    }
    if len(runs) == 1:
        # Preserve the original flat result and file paths for single-seed callers.
        report.update(runs[0])
    out.save("comparison.json", report)
    return {"directory": str(out.path), "archive": out.finish(), "report": report}


def run_comparison(
    *,
    root: Path,
    project: Path,
    credentials: dict,
    seed=None,
    seeds=None,
    refresh=False,
    mode="xgb",
    budget=3,
    preview=None,
    progress=lambda _: None,
):
    """Approve equal candidate counts. Freeze every selection before scoring test cells."""
    out = current = None
    stage = "preflight"
    hint = "Check the active project, LLM settings, reference presets, seeds and candidate count."
    try:
        seeds = _seed_list(seed, seeds)
        if type(refresh) is not bool:
            raise ValueError("Expected a boolean refresh option")
        request, configs = _plan(root, credentials, mode, budget, preview)
        out = _Archive(project)
        sources = seeds if refresh else seeds[:1]
        draws = {s: _draw(configs, s, budget) for s in sources}
        plan = {
            "run_id": out.path.name,
            "dataset": "MATR",
            "split": "primary",
            "target": "total cycle life",
            "primary_metric": "MAE (cycles)",
            "seeds": seeds,
            "device": "cpu",
            "scope": mode,
            "baseline": BASELINE,
            "refresh": refresh,
            "llm_requests": len(sources),
            "budget": budget,
            "draws_by_source": {str(s): v for s, v in draws.items()},
            "catalog": request["choices"],
            "rule": (
                "K distinct presets per strategy. Random draws are uniform without replacement. "
                "Shared training-only five-fold MAE pooled by cell. Catalog order breaks ties. "
                "Fixed shortlists use the first seed for the draw. The seed does not control provider sampling."
            ),
            "versions": _versions(),
        }
        out.save("plan.json", plan)

        stage = "data"
        hint = "Check the 83 trusted, locally preprocessed MATR primary files in Prepare Data."
        progress("Loading the fixed MATR split and extracting early-cycle features")
        data = load_primary(root)
        info = _data_info(data)
        out.save("split.json", info)
        folders = {s: out.seed_directory(s) if len(seeds) > 1 else out for s in seeds}

        # Collect all model replies before any training, including in refresh mode.
        stage = "recommendation"
        hint = "Check the LLM connection, returned model and support for JSON replies. No model was fitted."
        records = {}
        for i, current in enumerate(sources, 1):
            progress(
                f"LLM shortlist {i} of {len(sources)} · requesting {budget} distinct presets"
            )
            try:
                result = advisor.recommend_many(
                    root, request, credentials=credentials, budget=budget
                )
            except advisor.InvalidAdvice as exc:
                hint = f"The LLM reply was incomplete or outside the approved catalog. Expected {budget} different presets. No model was fitted."
                folders[current].save("recommendation.json", exc.record)
                raise
            record = result["record"]
            for item in result["items"]:
                if yaml.safe_load(item["yaml"]) != configs[item["choice"]]:
                    raise ValueError("Recommendation differs from approved preset")
            records[current] = record
            folders[current].save("recommendation.json", record)
            if record["returned_model"] != records[seeds[0]]["returned_model"]:
                raise ValueError("Model changed between requests")

        stage = "validation"
        hint = (
            "Training-only cross-validation failed. Check data and model dependencies."
        )
        selected = {}
        for current in seeds:
            source = current if refresh else seeds[0]
            folder = folders[current]
            if source != current:
                folder.save("recommendation.json", records[source])
            selected[current] = _select(
                folder,
                data,
                configs,
                draws[source],
                records[source]["choices"],
                current,
                lambda message, s=current: progress(f"Seed {s} · {message}"),
            )

        stage = "evaluation"
        hint = "The final fit or evaluation failed. Check the saved selections and model dependencies."
        runs = []
        for current in seeds:
            folder = folders[current]
            source = current if refresh else seeds[0]
            record = records[source]
            choices, cv_mae = selected[current]
            arms = _evaluate(
                folder,
                data,
                configs,
                choices,
                cv_mae,
                current,
                lambda message, s=current: progress(f"Seed {s} · {message}"),
            )
            run = {
                "seed": current,
                "shortlist_source_seed": source,
                "draws": draws[source],
                "recommendations": record["reasons"],
                "cv_mae_cycles": cv_mae,
                "model": record["model"],
                "returned_model": record["returned_model"],
                "reason": record["reasons"][choices["llm"]],
                "arms": arms,
            }
            runs.append(run)
            if len(seeds) > 1:
                folder.save("comparison.json", run)
                _metrics(folder, [run])

        stage = "export"
        current = None
        hint = "Check project permissions and free disk space."
        progress("Saving per-seed metrics, paired differences and summary")
        return _export(out, plan, info, runs)
    except Exception as exc:  # noqa: BLE001 - sanitize all provider and fit errors
        # Never persist exception text, credentials, headers or provider error bodies.
        if out is not None:
            try:
                out.save(
                    "failure.json",
                    {"stage": stage, "seed": current, "error_type": type(exc).__name__},
                )
            except OSError:
                pass
            hint += f" See config_comparisons/{out.path.name}/."
        where = f" (seed {current})" if current is not None else ""
        raise ComparisonError(
            f"Comparison stopped during {stage}{where}. {hint}"
        ) from None
