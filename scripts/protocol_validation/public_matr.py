"""Public-only MATR experiment. Keep the same training fit for both test batches."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from batteryml import (
    RULLabelAnnotator,
    VoltageCapacityMatrixFeatureExtractor,
    ZScoreDataTransformation,
)

from .guidance import configurations
from .lifetime import ROOT, refit, regressors, scores
from .matr import FILES, intervention, read_cell, sha, sources


def predict(train, labels, test):
    """Train on this cohort only. The held-out target never enters the fit."""
    xf, yf = ZScoreDataTransformation(), ZScoreDataTransformation()
    xf.fit(train)
    yf.fit(labels.log())
    p = refit(
        xf.transform(train),
        yf.transform(labels.log()),
        xf.transform(test),
        torch.zeros(len(test)),
    )
    z = regressors(
        xf.transform(train).numpy().astype(float),
        yf.transform(labels.log()).numpy().astype(float),
        xf.transform(test).numpy().astype(float),
    )
    z["xgb"] = p
    return {
        k: np.exp(v.ravel() * yf._std.item() + yf._mean.item()) for k, v in z.items()
    }


def evaluate(features, rows):
    groups = np.array([r["split"] for r in rows])
    train = groups == "train"
    observed = np.array([not r["padded"] for r in rows])
    targets = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    if not torch.isfinite(targets).all() or (targets <= 100).any():
        raise ValueError("All trials must be alive at the cutoff")
    report = {}
    for key, eligible in (
        ("native", np.ones(len(rows), bool)),
        ("crossings_only_refit", observed),
    ):
        tr = train & eligible
        te = ~train & eligible
        if tr.sum() < 13 or not te.any():
            report[key] = None
            continue
        preds = predict(features[tr], targets[tr], features[te])
        baseline = float(np.median(targets[tr].numpy()))
        report[key] = {"train": int(tr.sum()), "training_median_cycles": baseline}
        for model, values in preds.items():
            for row, pred in zip(np.asarray(rows)[te], values, strict=True):
                row[key + "_" + model] = float(pred)
        for split in sorted(set(groups[te])):
            take = groups[te] == split
            y = targets[te].numpy()[take].astype(float)
            report[key][split] = {
                **{name: scores(y, values[take]) for name, values in preds.items()},
                "median": scores(y, np.full_like(y, baseline)),
            }
    return report


def run(raw, out, secondary):
    files = [*FILES] + (["MATR_batch_20180412.mat"] if secondary else [])
    configs = configurations()
    cfg = yaml.safe_load((ROOT / configs["primary"]["path"]).read_text())
    opt = cfg["feature"].copy()
    if (
        opt.pop("name") != "VoltageCapacityMatrixFeatureExtractor"
        or cfg["label"] != {"name": "RULLabelAnnotator"}
        or cfg["model"] != {"name": "XGBoostRULPredictor"}
        or configs["primary"]["sha256"]
        != "ce3e35629429b988426d0a0b9da867e7c4411a949715dad61597b5684483a0f7"
    ):
        raise ValueError("Reference configuration changed")
    extract = VoltageCapacityMatrixFeatureExtractor(**opt)
    label = RULLabelAnnotator()
    groups = {
        "train": configs["primary"]["train_ids"],
        "primary": configs["primary"]["test_ids"],
    }
    if secondary:
        groups["secondary"] = configs["secondary"]["test_ids"]
    ids = [
        item
        for group in groups.values()
        for name in group
        for item in sources(name, secondary=secondary)
    ]
    if len(set(ids)) != len(ids):
        raise ValueError("Physical source overlap")
    rows, features = [], []
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(raw / k)) for k in files]
        for split, names in groups.items():
            for name in names:
                cell, counters = read_cell(handles, name, lifetime_only=True)
                if not np.array_equal(counters[:99], np.arange(2, 101)):
                    raise ValueError(f"Unexpected first 100 cycle counters for {name}")
                x, checks = intervention(cell, extract)
                y = label.process_cell(cell).item()
                padded = all(
                    max(c.discharge_capacity_in_Ah)
                    > label.eol_soh * cell.nominal_capacity_in_Ah
                    for c in cell.cycle_data
                )
                if padded and y != len(cell.cycle_data) + 2:
                    raise ValueError("Padding mismatch")
                features.append(x.flatten())
                rows.append(
                    {
                        "cell": name,
                        "split": split,
                        "label": y,
                        "padded": padded,
                        **checks,
                    }
                )
                if len(rows) % 10 == 0:
                    print(len(rows), name, flush=True)
    report = {
        "scope": "Native total-life targets and exploratory complete cases. Conditioning on crossings can select an unrepresentative sample.",
        "source_sha256": {k: sha(raw / k) for k in files},
        "config_sha256": {k: v["sha256"] for k, v in configs.items() if k in groups},
        "padded": {
            k: sum(r["padded"] for r in rows if r["split"] == k) for k in groups
        },
        "metrics": evaluate(torch.stack(features), rows),
    }
    with (out / "cells.csv").open("x", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)
    (out / "public_matr.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--secondary",
        action="store_true",
        help="Include 2018 batch in an independent test split",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if ROOT in out.parents and ROOT / "runs" not in out.parents:
        parser.error("Use a new folder under runs/ or outside this checkout")
    out.mkdir(exist_ok=False, parents=True)
    run(args.raw, out, args.secondary)


if __name__ == "__main__":
    main()
