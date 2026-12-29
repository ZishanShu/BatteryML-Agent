"""NP-03a. Read b1/b2 HDF5 by cell and test the time boundary with native extractors.

No pickle inputs or cache. Only the channels needed by the pinned extractors
are materialized. Like preprocess_MATR.py, append continuation records first,
then omit exactly one leading record per physical cell.
"""

import csv
import hashlib
import json
import re
from copy import copy

import h5py
import numpy as np
import torch
import yaml

from batteryml import (
    BatteryData,
    CycleData,
    RULLabelAnnotator,
    VoltageCapacityMatrixFeatureExtractor,
    ZScoreDataTransformation,
)
from batteryml.feature.soh_cycle import SOHVoltageCurveFeatureExtractor
from batteryml.label.soh import CycleSOHLabelAnnotator, reference_capacity

from .archive import ridge
from .lifetime import ROOT, refit, scores

FILES = ("MATR_batch_20170512.mat", "MATR_batch_20170630.mat")
CONTINUED = {0: 7, 1: 8, 2: 9, 3: 15, 4: 16}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sources(name, *, secondary=False):
    m = re.fullmatch(
        "MATR_b([123])c([0-9]+)" if secondary else "MATR_b([12])c([0-9]+)", name
    )
    if not m:
        raise ValueError("Not a MATR1 ID: " + name)
    batch, index = map(int, m.groups())
    if batch == 2 and index in CONTINUED.values():
        raise ValueError("Continuation is not an independent cell")
    yield batch, index
    if batch == 1 and index in CONTINUED:
        yield 2, CONTINUED[index]


def read_cell(files, name, *, lifetime_only=False):
    cycles = []
    counters = []
    offset = 0
    for batch, idx in sources(name, secondary=len(files) == 3):
        f = files[batch - 1]
        b = f["batch"]
        group = f[b["cycles"][idx, 0]]
        counts = f[b["summary"][idx, 0]]["cycle"][...].ravel()
        arrays = {key: group[key][:, 0] for key in ("V", "I", "t", "Qd", "Qdlin")}
        if len(counts) != len(arrays["Qd"]):
            raise ValueError(f"Unaligned records in {name}")
        for j, counter in enumerate(counts):
            number = offset + j
            if number == 0:
                continue

            def trace(key, f=f, arrays=arrays, j=j):
                return f[arrays[key][j]][...].ravel()

            # Only the SOH sample policy needs V/I/time. Lifetime uses stored Qdlin.
            sampled = not lifetime_only and number >= 10 and number % 5 == 0
            cycle = CycleData(
                cycle_number=number,
                discharge_capacity_in_Ah=trace("Qd"),
                Qdlin=trace("Qdlin"),
                voltage_in_V=trace("V") if sampled else None,
                current_in_A=trace("I") if sampled else None,
                time_in_s=trace("t") if sampled else None,
            )
            cycles.append(cycle)
            counters.append(counter + offset)
        offset += len(counts)
    return BatteryData(
        name,
        cycle_data=cycles,
        nominal_capacity_in_Ah=1.1,
        min_voltage_limit_in_V=2.0,
        max_voltage_limit_in_V=3.5,
    ), np.asarray(counters)


def intervention(cell, extractor):
    """The source-cycle counter is checked separately before this function."""

    def get(seq):
        c = copy(cell)
        c.cycle_data = seq
        return extractor.process_cell(c).detach().float()

    seq = cell.cycle_data
    if len(seq) < 100:
        raise ValueError("Missing future control")
    full = get(seq)
    prefix = get(seq[:99])
    future = seq[:99]
    for c in seq[99:]:
        alt = copy(c)
        alt.additional_data = dict(c.additional_data, Qdlin=np.full(1000, 0.1234))
        alt.discharge_capacity_in_Ah = np.full_like(
            c.discharge_capacity_in_Ah, 1.375, dtype=float
        )
        future.append(alt)

    def delta(other):
        return (full - other).abs().max().item()

    changes = {"truncate": delta(prefix), "future": delta(get(future))}
    for idx in (8, 98):
        test = seq.copy()
        alt = copy(test[idx])
        alt.additional_data = dict(
            alt.additional_data,
            Qdlin=np.asarray(alt.additional_data["Qdlin"]) + 0.03125,
        )
        test[idx] = alt
        changes[f"selected_{idx}"] = delta(get(test))
    if (
        changes["truncate"]
        or changes["future"]
        or min(changes["selected_8"], changes["selected_98"]) <= 0
    ):
        raise ValueError(f"Window controls failed for {cell.cell_id}: {changes}")
    return full, changes


def audit_soh(cell, extractor, annotator):
    y, cycles = annotator.process_cell_cycles(cell)
    x = extractor.process_cell_cycles(cell, cycles)
    ok = torch.isfinite(x).all(dim=1) & torch.isfinite(y)
    x, y = x[ok], y[ok]
    cycles = [c for c, k in zip(cycles, ok) if k]
    altered = copy(cell)
    altered.cycle_data = []
    early = []
    for c in cell.cycle_data:
        a = copy(c)
        a.discharge_capacity_in_Ah = np.full_like(
            c.discharge_capacity_in_Ah, 0.5, dtype=float
        )
        a.additional_data = {}
        altered.cycle_data.append(a)
    if not torch.equal(extractor.process_cell_cycles(altered, cycles), x):
        raise ValueError(
            "SOH inputs changed on capacity replacement for " + cell.cell_id
        )
    for i, number in enumerate(cycles):
        c = cell.cycle_data[number - 1]
        if c.cycle_number != number:
            raise ValueError("Nonsequential SOH index")
        # With history length one, the extracted row must agree on its own.
        one = copy(cell)
        one.cycle_data = [c]
        if not torch.equal(x[i], extractor.process_cell_cycles(one, [number])[0]):
            raise ValueError("Dependence on other cycles")
        v = c.voltage_in_V[:32]
        early.append(v if len(v) == 32 else np.full(32, np.nan))
    return x, y, cycles, np.asarray(early)


def project_xgb(cell, extractor, original, label, dest):
    """Optional small, XGBoost-only replay input for both CLI routes, outside the repo."""
    compact = copy(cell)
    compact.cycle_data = []
    for idx, c in enumerate(cell.cycle_data):
        qdlin = {"Qdlin": c.additional_data["Qdlin"].tolist()} if idx in (8, 98) else {}
        compact.cycle_data.append(
            CycleData(
                c.cycle_number,
                discharge_capacity_in_Ah=[float(max(c.discharge_capacity_in_Ah))],
                **qdlin,
            )
        )
    if (
        not torch.equal(extractor.process_cell(compact).float(), original)
        or RULLabelAnnotator().process_cell(compact).item() != label
    ):
        raise ValueError("Projection changed X or y")
    compact.dump(dest / (cell.cell_id + ".pkl"))


def check_standardized(values, train_size, expected, tag):
    z = ZScoreDataTransformation()
    train = values[:train_size]
    z.fit(train)
    seen = z.transform(values).numpy().reshape(len(values), -1)
    ref = np.concatenate([expected[0], expected[1]]).reshape(len(values), -1)
    delta = float(np.max(abs(seen - ref)))
    if not np.allclose(seen, ref, atol=1e-5, rtol=1e-5):
        raise ValueError(f"{tag} standardization differs by up to {delta}")
    return delta, seen


def compare_soh_scale(values, train_size, expected, mean, sd):
    """Separate an archived-state replay from a new float32 train-only fit."""
    x = values.numpy().reshape(len(values), -1)
    target = np.concatenate(expected).reshape(len(x), -1)
    archive_z = (x - mean.astype("float32").reshape(1, -1)) / sd.astype(
        "float32"
    ).reshape(1, -1)
    refit = ZScoreDataTransformation()
    refit.fit(values[:train_size])
    current = refit.transform(values).numpy().reshape(len(x), -1)
    return {
        "archive_transform_max_abs_z": float(np.max(abs(archive_z - target))),
        "archive_transform_exact": bool(np.array_equal(archive_z, target)),
        "train_refit_mean_max_abs": float(
            np.max(abs(refit._mean.numpy().ravel() - mean.ravel()))
        ),
        "train_refit_sd_max_abs": float(
            np.max(abs(refit._std.numpy().ravel() - sd.ravel()))
        ),
        "train_refit_max_abs_z": float(np.max(abs(current - target))),
        "train_refit_allclose_1e_5": bool(
            np.allclose(current, target, atol=1e-5, rtol=1e-5)
        ),
    }


def run(raw, out, data, project=False):
    a, ids, s, sids, _runs = data
    cfg = yaml.safe_load(
        (ROOT / "configs/baselines/sklearn/xgb/matr_1.yaml").read_text()
    )
    scfg = yaml.safe_load((ROOT / "configs/soh/ridge/matr.yaml").read_text())

    def opts(section):
        return {k: v for k, v in section.items() if k != "name"}

    features = VoltageCapacityMatrixFeatureExtractor(**opts(cfg["feature"]))
    label = RULLabelAnnotator(**opts(cfg["label"]))
    sx = SOHVoltageCurveFeatureExtractor(**opts(scfg["feature"]))
    sy = CycleSOHLabelAnnotator(**opts(scfg["label"]))
    train_n = len(ids[0])
    cells = ids[0] + ids[2]
    identities = [item for cell in cells for item in sources(cell)]
    if len(identities) != len(set(identities)):
        raise ValueError("Physical source overlap")
    rows, features_all, labels_all = [], [], []
    sohkeys, xs, ys, prefixes = [], [], [], []
    projection = out / "projection_xgb_only"
    if project:
        projection.mkdir()
    with h5py.File(raw / FILES[0]) as first, h5py.File(raw / FILES[1]) as second:
        for i, name in enumerate(cells):
            cell, counters = read_cell([first, second], name)
            rec = cell.cycle_data
            # Verify all source counters through the cutoff, not just the two endpoints.
            if not np.array_equal(counters[:99], np.arange(2, 101)):
                raise ValueError(f"Unverified physical cutoff: {name} {counters[:12]}")
            x, deltas = intervention(cell, features)
            y = label.process_cell(cell).item()
            crossing = next(
                (
                    j
                    for j, c in enumerate(rec)
                    if max(c.discharge_capacity_in_Ah)
                    <= cell.nominal_capacity_in_Ah * label.eol_soh
                ),
                None,
            )
            expected = (len(rec) + 2) if crossing is None else crossing + 2
            if y != expected:
                raise ValueError("Counting mismatch: " + name)
            if project:
                project_xgb(cell, features, x, y, projection)
            features_all.append(x)
            labels_all.append(y)
            xx, yy, cycles, early = audit_soh(cell, sx, sy)
            sohkeys.extend((name, c) for c in cycles)
            xs.append(xx)
            ys.append(yy)
            prefixes.append(early)
            qref, _ = reference_capacity(cell)
            rows.append(
                dict(
                    cell=name,
                    split="train" if i < train_n else "test",
                    records=len(rec) + 1,
                    source_at_8=counters[8],
                    source_at_98=counters[98],
                    counter_breaks=int(np.sum(np.diff(counters) != 1)),
                    **deltas,
                    label=y,
                    padded=crossing is None,
                    reference_capacity=qref,
                    soh_rows=len(yy),
                )
            )
            if (i + 1) % 10 == 0:
                print(f"MATR: {i + 1}/{len(cells)} cells", flush=True)
    with (out / "matr_cells.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    if sohkeys != list(zip(sids[0] + sids[2], sids[1] + sids[3])):
        raise ValueError("SOH row identities disagree")
    raw_y = torch.tensor(labels_all, dtype=torch.float32)
    drift, mat = check_standardized(
        torch.stack(features_all), train_n, (a[6], a[8]), "lifetime X"
    )
    dy, scaled_y = check_standardized(
        torch.log(raw_y), train_n, (a[5], a[7]), "lifetime log y"
    )
    pred = refit(
        mat[:train_n], scaled_y[:train_n, 0], mat[train_n:], scaled_y[train_n:, 0]
    )
    test_y = raw_y[train_n:].numpy().astype(float)
    test_pred = np.exp(pred * a[4] + a[3])
    n = len(sids[0])
    dsoh = compare_soh_scale(torch.cat(xs), n, (s[6], s[8]), s[1], s[2])
    dtarget = compare_soh_scale(torch.cat(ys), n, (s[5], s[7]), s[3], s[4])
    short = np.vstack(prefixes)
    np.savez_compressed(
        out / "soh_raw_checks.npz",
        X=torch.cat(xs).numpy(),
        y=torch.cat(ys).numpy(),
        prefix=short,
    )
    with (out / "source_scaling.json").open("x") as f:
        json.dump({"X": dsoh, "y": dtarget}, f, indent=2)
    if any(d["archive_transform_max_abs_z"] > 1e-5 for d in (dsoh, dtarget)):
        raise ValueError(
            "Archived SOH transformation mismatch. Inspect source_scaling.json."
        )

    # Index-based fixed length, no full-cycle resampling, duration or summary channels.
    z = torch.cat(ys).numpy().astype(float)
    mask = np.isfinite(short).all(axis=1)
    tr = np.where(mask[:n])[0]
    te = n + np.where(mask[n:])[0]
    mu, sd = short[tr].mean(axis=0), short[tr].std(axis=0, ddof=1)
    short = (short - mu) / np.maximum(sd, 1e-8)
    sp = ridge(short[tr], z[tr], short[te])
    err = sp - torch.cat(ys).numpy()[te]
    unpadded = np.array([not row["padded"] for row in rows[train_n:]])
    p_train = sum(r["padded"] for r in rows[:train_n])
    p_test = sum(r["padded"] for r in rows[train_n:])
    report = {
        "source_sha256": {k: sha(raw / k) for k in FILES},
        "cells": len(cells),
        "train": train_n,
        "test": len(cells) - train_n,
        "padded_train": p_train,
        "padded_test": p_test,
        "source_counter_breaks": sum(r["counter_breaks"] for r in rows),
        "physical_10_and_100_verified": len(cells),
        "window_controls_passed": len(cells),
        "max_delta_X": drift,
        "max_delta_log_y": dy,
        "saved_prediction_max_delta_z": float(abs(pred - a[0]).max()),
        "observed_crossings_only": scores(test_y[unpadded], test_pred[unpadded])
        if unpadded.any()
        else None,
        "soh_rows": len(sohkeys),
        "soh_capacity_replacement_unchanged": True,
        "soh_single_cycle_equal": True,
        "soh_input_scaling": dsoh,
        "soh_label_scaling": dtarget,
        "soh_first_32_samples": {
            "train": len(tr),
            "test": len(te),
            "MAE": float(abs(err).mean()),
            "RMSE": float(np.sqrt((err**2).mean())),
            "negative": int((sp < 0).sum()),
        },
        "limitations": "Stored Qdlin provenance upstream of the MAT files is not tested. Full-cycle SOH remains an observation, and the prefix uses samples, not a fixed time or state-of-charge.",
    }
    (out / "matr.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
