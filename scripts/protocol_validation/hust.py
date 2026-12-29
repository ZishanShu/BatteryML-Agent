"""NP-04. HUST v2 validation with two uncached Quick experience AppTest runs.

Run in a trusted, committed BatteryML-Agent checkout:
    python -m scripts.protocol_validation.hust --raw-zip /path/to/our_data.zip --output /new/private/folder

The exact published ZIP is required. The run creates a local checkout and stores
private derived records and the UI manifests there. Allow 6 GB of free space.
The projected checkout is dedicated to HUST XGBoost only. Never use it for
other models or SOH. Metrics over padded labels are diagnostic only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from zipfile import ZipFile

SHA256 = "071d24617153693b0d29059568525e620f6af6512acc9d00c98c7adcf15125db"
ALLOW = {
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("builtins", "slice"),
}


CONFIG_SHA256 = "6c7b2baa3969abeb3553541dbb73f756b4116b291bc0bafc137ca48a0c9b8817"


class KnownFrames(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOW:
            raise ValueError(f"Unexpected class {module}.{name}")
        return super().find_class(module, name)


def prepare(raw_zip: Path, out: Path):
    """[STATIC] Verify the exact archive, process one member at a time, never extract to the source."""
    from batteryml.preprocess import preprocess_HUST as native

    with raw_zip.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError("Not the published HUST v2 archive.")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Expected empty destination, got {out}")
    out.mkdir(parents=True, exist_ok=True)
    processor = native.HUSTPreprocessor(output_dir=out, silent=True)
    with ZipFile(raw_zip) as z, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        names = ["our_data/" + cell + ".pkl" for cell in native.DISCHARGE_RATES]
        if len(names) != 77 or sorted(z.namelist()) != sorted(names + ["our_data/"]):
            raise ValueError("Unexpected archive members.")
        previous = native.pickle
        try:
            native.pickle = types.SimpleNamespace(
                load=lambda stream: KnownFrames(stream).load()
            )
            for index, name in enumerate(names, 1):
                with (
                    ZipFile(Path(tmp) / "hust_data.zip", "w") as single,
                    z.open(name) as src,
                    single.open(name, "w") as dst,
                ):
                    shutil.copyfileobj(src, dst, 2 << 20)
                got = processor.process(tmp)
                if got != (1, 0):
                    raise RuntimeError(str(got))
                print(index, name, flush=True)
        finally:
            native.pickle = previous


def record(src, out):
    import torch

    from batteryml import (
        BatteryData,
        RULLabelAnnotator,
        VoltageCapacityMatrixFeatureExtractor,
    )

    cell = BatteryData.load(src)
    if src.stem != cell.cell_id:
        raise ValueError("Cell ID mismatch")
    cycles = cell.cycle_data
    where = {c.cycle_number: i for i, c in enumerate(cycles)}
    if len(where) != len(cycles):
        raise ValueError("Duplicate cycle numbers")

    def features(i, j):
        return VoltageCapacityMatrixFeatureExtractor(
            diff_base=i, max_cycle_index=j, cycles_to_keep=j
        ).process_cell(cell)

    before = features(8, 98)
    if not torch.isfinite(before).all() or tuple(before.shape) != (1, 1000):
        raise ValueError("Feature shape or finiteness")
    labeler = RULLabelAnnotator()
    y = labeler.process_cell(cell).item()
    crossing = next(
        (
            c.cycle_number
            for c in cycles
            if max(c.discharge_capacity_in_Ah) <= 0.8 * cell.nominal_capacity_in_Ah
        ),
        None,
    )
    for j, c in enumerate(cycles):
        if j not in (8, 98) and c.cycle_number not in (9, 99, 10, 100):
            c.discharge_capacity_in_Ah = [max(c.discharge_capacity_in_Ah)]
            c.voltage_in_V = c.current_in_A = c.charge_capacity_in_Ah = c.time_in_s = (
                None
            )
    dst = out / src.name
    if dst.exists():
        raise FileExistsError(dst)
    cell.dump(dst)
    cell = BatteryData.load(dst)
    after = features(8, 98)
    ycheck = labeler.process_cell(cell).item()
    if not torch.equal(before, after) or y != ycheck:
        raise ValueError(f"{src.name} differs after projecting")
    row = {
        "cell_id": src.stem,
        "full_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "projected_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "n_cycles": len(cycles),
        "first_cycle": cycles[0].cycle_number,
        "last_cycle": cycles[-1].cycle_number,
        "base": cycles[8].cycle_number,
        "end": cycles[98].cycle_number,
        "crossing_cycle": crossing,
        "label": y,
        "label_difference_if_observed": (
            y - crossing if crossing is not None else None
        ),
        "exact_x": True,
        "exact_y": True,
    }
    return row


def project(srcdir, out, report):
    from batteryml.preprocess.preprocess_HUST import DISCHARGE_RATES

    out.mkdir(parents=True, exist_ok=True)
    with report.open("x", newline="") as f:
        for i, cell in enumerate(DISCHARGE_RATES):
            path = srcdir / f"HUST_{cell}.pkl"
            row = record(path, out)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                i + 1, cell, row["end"], row["label"], row["crossing_cycle"], flush=True
            )


def run_ui(out):
    from streamlit.testing.v1 import AppTest

    root = Path.cwd()
    if len(list((root / "data/processed/HUST").glob("*.pkl"))) != 77:
        raise ValueError("Expected 77 isolated HUST inputs")
    runs = root / "runs"
    app = root / "batteryml_web/app.py"
    manifests = []
    for attempt in (1, 2):
        cache = root / "cache"
        if cache.exists() and any(cache.iterdir()):
            raise FileExistsError("Expected no cache before a validation run")
        old = set(runs.rglob("run.json"))
        at = AppTest.from_file(str(app), default_timeout=500).run()
        at.selectbox(key="quick_dataset_selector").select("HUST").run()
        expected = {
            "dataset": "HUST",
            "task": "RUL prediction",
            "model": "xgb",
            "device": "cpu",
            "config": str(root / "configs/baselines/sklearn/xgb/hust.yaml"),
        }
        for field, value in expected.items():
            selector = "quick_" + field + "_selector"
            if at.selectbox(key=selector).value != value:
                at.selectbox(key=selector).select(value).run()
        observed = {
            f: at.selectbox(key="quick_" + f + "_selector").value for f in expected
        }
        button = at.button(key="home_quick_run_experiment")
        if at.exception or observed != expected or button.disabled:
            raise RuntimeError(
                f"Preflight failed: {observed} {list(at.exception)} {list(at.error)}"
            )
        print("Quick experience", attempt, observed, flush=True)
        button.click().run(timeout=500)
        matches = set(runs.rglob("run.json")) - old
        if len(matches) != 1 or at.exception:
            raise RuntimeError(
                f"Unexpected run set {matches}, {list(at.exception)}, {list(at.error)}"
            )
        manifest = matches.pop()
        obj = json.loads(manifest.read_text())
        print(manifest, obj.get("status"), obj.get("metrics"), flush=True)
        if str(obj.get("status", "")).upper() != "COMPLETED" or not obj.get("metrics"):
            raise RuntimeError(f"See {manifest.parent} for details")
        if "Load datasets from cache" in (manifest.parent / "output.log").read_text():
            raise ValueError("Unexpected cache hit")
        if cache.exists():
            cache.rename(out / f"cache_{attempt}")
        manifests.append(manifest)
        at.button(key="home_quick_open_review").click().run()
        if (
            at.exception
            or at.error
            or at.session_state["current_step"] != "review_results"
        ):
            raise RuntimeError("Could not open review page")
        print("Review opened", attempt, flush=True)
    (out / "ui_runs.json").write_text(
        json.dumps([str(m.relative_to(root)) for m in manifests], indent=2) + "\n"
    )
    return manifests


def scores(y, p):
    import numpy as np

    ae = np.abs(y - p)
    return {
        "n": len(y),
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(np.mean(ae**2))),
        "MAPE_ratio": float((ae / y).mean()),
        "n_within_15pct": int((ae <= 0.15 * y).sum()),
    }


def summarize(out):
    import numpy as np
    import torch

    from batteryml import BatteryData, VoltageCapacityMatrixFeatureExtractor

    # [NP-04] This routine is private to the two runs produced in a fresh checkout.
    with (out / "projection.csv").open() as f:
        rows = {r["cell_id"]: r for r in csv.DictReader(f)}
    manifests = [Path(s) for s in json.loads((out / "ui_runs.json").read_text())]
    if len(set(manifests)) != 2 or len(rows) != 77:
        raise ValueError("Expected two completed runs and 77 cells")
    for row in rows.values():
        if (
            not row["crossing_cycle"]
            and float(row["label"]) != int(row["n_cycles"]) + 2
        ):
            raise ValueError("Unexpected non-crossing label offset")
    results = []
    previous = None
    for manifest in manifests:
        run = json.loads(manifest.read_text())
        (config,) = manifest.parent.glob("config_*.yaml")
        if (
            hashlib.sha256(config.read_bytes()).hexdigest() != CONFIG_SHA256
            or run.get("dataset") != "HUST"
            or run.get("device") != "cpu"
            or run.get("model_key") != "xgb"
            or str(run.get("seed")) != "0"
            or not {"--train", "--eval"}.issubset(run["command"])
        ):
            raise ValueError("Unexpected HUST configuration or execution command")
        (path,) = manifest.parent.glob("predictions_seed_0_*.pkl")
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        data = obj["data"]
        tr, ts = data.train_data, data.test_data
        train = tr.sample_index.cell_ids
        test = ts.sample_index.cell_ids
        if (
            (len(train), len(test)) != (55, 22)
            or set(train) & set(test)
            or set(train + test) != set(rows)
        ):
            raise ValueError("Unexpected split")

        def inv(v, data=data):
            return (
                data.label_transformation.inverse_transform(v)
                .numpy()
                .astype(float)
                .reshape(-1)
            )

        y = inv(ts.label)
        yt = inv(tr.label)
        p = inv(obj["prediction"])
        for labels, ids in ((y, test), (yt, train)):
            if not np.allclose(
                labels, [float(rows[i]["label"]) for i in ids], rtol=0, atol=0.002
            ):
                raise ValueError("Label mismatch")
        if not np.isfinite(p).all() or not np.all(y > 0):
            raise ValueError("Invalid values")
        s = scores(y, p)
        for k, tol in [("MAE", 0.001), ("RMSE", 0.001), ("MAPE", 0.000001)]:
            if abs(s[k if k != "MAPE" else "MAPE_ratio"] - run["metrics"][k]) > tol:
                raise ValueError(f"Metric mismatch {k}")
        current = (
            train,
            test,
            tr.feature,
            ts.feature,
            tr.label,
            ts.label,
            obj["prediction"],
        )
        if previous is not None and (
            previous[:2] != current[:2]
            or not all(torch.equal(a, b) for a, b in zip(previous[2:], current[2:]))
        ):
            raise ValueError("Runs differ")
        previous = current
        results.append(
            {
                "run_id": run["run_id"],
                "git_commit": run.get("git_commit"),
                "metrics": run["metrics"],
                "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "elapsed_seconds": run.get("elapsed_seconds"),
            }
        )
    idx = test.index("HUST_7-5")
    cell = BatteryData.load(Path("data/processed/HUST/HUST_7-5.pkl"))
    (model_path,) = manifest.parent.glob("[0-9]*.ckpt")
    with model_path.open("rb") as f:
        fitted = pickle.load(f)

    def predict_cell(i, j):
        x = VoltageCapacityMatrixFeatureExtractor(
            diff_base=i, max_cycle_index=j, cycles_to_keep=j
        ).process_cell(cell)
        z = data.feature_transformation.transform(x.float()[None, ...])
        return float(inv(torch.tensor(fitted.predict(z.view(1, -1).numpy())))[0])

    if abs(predict_cell(8, 98) - p[idx]) > 0.001:
        raise ValueError("Could not replay HUST_7-5")
    indices = {c.cycle_number: i for i, c in enumerate(cell.cycle_data)}
    p_fixed = p.copy()
    p_fixed[idx] = predict_cell(indices[9], indices[99])
    crossing = {
        name: sum(bool(rows[i]["crossing_cycle"]) for i in ids)
        for name, ids in [("train", train), ("test", test)]
    }
    from importlib.metadata import version

    report = {
        "versions": {
            x: version(x)
            for x in (
                "torch",
                "xgboost",
                "numpy",
                "numba",
                "scikit-learn",
                "streamlit",
                "pandas",
                "pyarrow",
            )
        },
        "mendeley_doi": "10.17632/nsc7hnsg4s.2",
        "config_sha256": CONFIG_SHA256,
        "source_sha256": SHA256,
        "train": list(train),
        "test": list(test),
        "n_exact_projected": len(rows),
        "n_observed_crossings": crossing,
        "n_padded": {
            "train": len(train) - crossing["train"],
            "test": len(test) - crossing["test"],
        },
        "cell_ids_past_100": [i for i, r in rows.items() if int(r["end"]) > 100],
        "native_scores": s,
        "mean_control": scores(y, yt.mean()),
        "median_control": scores(y, np.median(yt)),
        "fixed_9_99_scores": scores(y, p_fixed),
        "held_out_7_5": {
            "label": float(y[idx]),
            "native_11_101": float(p[idx]),
            "fixed_9_99": float(p_fixed[idx]),
        },
        "runs": results,
        "equal_tensors": True,
        "scope": "Two automated Streamlit AppTest runs using projected inputs, no human timing. Native metrics compare to BatteryML labels, including padding. The isolated 9/99 sensitivity holds the trained model fixed and replaces only the inputs of HUST_7-5.",
    }
    with (out / "held_out.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cell_id",
                "label",
                "prediction",
                "residual",
                "APE_pct",
                "prediction_physical_9_99",
                "crossing_observed",
            ]
        )
        w.writerows(
            (i, a, b, b - a, 100 * abs(a - b) / a, c, bool(rows[i]["crossing_cycle"]))
            for i, a, b, c in zip(test, y, p, p_fixed)
        )
    (out / "hust.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2)[-1800:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw-zip",
        required=True,
        type=Path,
        help="Mendeley DOI 10.17632/nsc7hnsg4s.2, our_data.zip",
    )
    p.add_argument(
        "--output", required=True, type=Path, help="New directory outside this checkout"
    )
    args = p.parse_args()
    repo = Path.cwd().resolve()
    out = args.output.resolve()
    raw = args.raw_zip.resolve(strict=True)
    config = Path("configs/baselines/sklearn/xgb/hust.yaml")
    if not (repo / config).is_file() or out == repo or repo in out.parents:
        p.error("Run from the repository root with --output outside the checkout.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    out.mkdir(parents=True, exist_ok=False)
    clone = out / "quick"
    subprocess.run(
        ["git", "clone", "--no-local", "--no-checkout", str(repo), str(clone)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(clone), "checkout", "--detach", commit], check=True
    )
    os.chdir(clone)
    sys.path.insert(0, str(clone))
    os.environ["PYTHONPATH"] = (
        str(clone) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    if hashlib.sha256(config.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("HUST config differs from the validated version")
    source = out / "full_processed"
    prepare(raw, source)
    project(source, clone / "data/processed/HUST", out / "projection.csv")
    run_ui(out)
    summarize(out)


if __name__ == "__main__":
    main()
