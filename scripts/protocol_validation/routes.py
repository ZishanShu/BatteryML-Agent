"""NP-02. Isolated numerical parity check. No human-effort estimates."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .lifetime import ROOT
from .matr import sha

CONFIG = "configs/baselines/sklearn/xgb/matr_1.yaml"
ARGS = [
    "run",
    CONFIG,
    "--workspace",
    "runs/reference_matr_xgb",
    "--train",
    "--eval",
    "--device",
    "cpu",
    "--seed",
    "0",
    "--metric",
    "RMSE,MAE,MAPE",
]


def run(upstream, out, a):
    """Requires a trusted Microsoft BatteryML source checkout. Runs code from it."""
    projection = out / "projection_xgb_only"
    expected = {
        "pred": a[0],
        "X_train": a[6],
        "X_test": a[8],
        "y_train": a[5],
        "y_test": a[7],
    }
    report = {
        "scope": "CPU seed 0, fresh workspace, XGBoost-only projection verified against the native raw extraction. No operator timings.",
        "config_sha256": sha(ROOT / CONFIG),
    }
    for mode, source in [("upstream", upstream), ("quick", ROOT), ("corrected", ROOT)]:
        if sha(source / CONFIG) != report["config_sha256"]:
            raise ValueError("YAMLs differ")
        with TemporaryDirectory(prefix="np_route_") as tmp:
            work = Path(tmp)
            for field in ("batteryml", "configs", "bin") + (
                ("batteryml_web", "scripts", "image") if mode != "upstream" else ()
            ):
                shutil.copytree(
                    source / field,
                    work / field,
                    ignore=shutil.ignore_patterns("__pycache__", ".env*", "*.pyc"),
                )
            shutil.copytree(projection, work / "data/processed/MATR")
            env = dict(
                os.environ,
                PYTHONPATH=tmp + os.pathsep + os.environ.get("PYTHONPATH", ""),
                STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
            )

            def execute(*args, work=work, env=env, mode=mode, tmp=tmp):
                result = subprocess.run(
                    [sys.executable, *args],
                    cwd=work,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=480,
                    check=False,
                )
                with (out / (mode + ".log")).open("a") as f:
                    f.write(result.stdout.replace(tmp, "<isolated-workspace>"))
                if result.returncode != 0:
                    raise RuntimeError(f"{mode} failed: {result.stdout[-1500:]}")
                if "Load datasets from cache" in result.stdout:
                    raise ValueError("Unexpected cache hit")

            if mode == "upstream":
                execute("-m", "bin.batteryml", *ARGS)
            if mode == "corrected":
                execute("batteryml_web/core/run_batteryml_cli.py", *ARGS)
            # The upstream checkout does not have the validation module.
            shutil.copyfile(
                Path(__file__).with_name("route_worker.py"), work / "extract_result.py"
            )
            execute("extract_result.py", mode, CONFIG)
            with np.load(work / "observed.npz", allow_pickle=False) as v:
                for k, value in expected.items():
                    if v[k].shape != value.shape or not np.allclose(
                        v[k], value, atol=1e-5, rtol=1e-5
                    ):
                        raise ValueError(f"{mode} {k} differs from reference")
                report[mode] = {
                    "command": ARGS
                    if mode != "quick"
                    else "Quick experience via AppTest",
                    "metrics": json.loads((work / "metrics.json").read_text()),
                    "max_abs_difference_z": {
                        k: float(np.max(abs(v[k] - value)))
                        for k, value in expected.items()
                    },
                    "pipeline_sha256": sha(source / "batteryml/pipeline.py"),
                }
    (out / "routes.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
