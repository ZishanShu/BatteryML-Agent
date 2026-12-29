"""Run the opt-in manuscript checks. Keep all data and results outside Git."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from . import archive, guidance, lifetime, matr, routes, soh, timing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        required=True,
        type=Path,
        help="unmodified Supplementary_Data_1_v3.zip",
    )
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument(
        "--matr-raw",
        type=Path,
        help="directory with the first two original MATR batch files",
    )
    p.add_argument(
        "--trusted-upstream",
        type=Path,
        help="execute a trusted Microsoft BatteryML checkout on the verified projection (requires --matr-raw)",
    )
    p.add_argument("--pairs", type=Path, help="optional real observer pairs.csv")
    args = p.parse_args()
    if args.trusted_upstream and not args.matr_raw:
        p.error("--trusted-upstream needs --matr-raw")
    out = args.out.resolve()
    if lifetime.ROOT in out.parents and lifetime.ROOT / "runs" not in out.parents:
        p.error("Write under runs/<new-folder> or outside the checkout")
    if not args.archive.is_file():
        p.error("Missing archive")
    out.mkdir(exist_ok=False, parents=True)
    manifest = {
        "status": "started",
        "diagnostics": [],
        "completed": [],
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in [
                "numpy",
                "scikit-learn",
                "torch",
                "xgboost",
                "h5py",
                "numba",
                "pandas",
            ]
        },
        "operator_data": bool(args.pairs),
        "raw_matr": bool(args.matr_raw),
        "routes": bool(args.trusted_upstream),
        "inference": False,
        "inputs": {"archive": matr.sha(args.archive)},
    }
    for name, cmd in (
        ("revision", ["rev-parse", "HEAD"]),
        (
            "working_changes",
            [
                "status",
                "--porcelain",
                "--",
                "batteryml",
                "batteryml_web",
                "scripts",
                "configs",
            ],
        ),
    ):
        try:
            manifest[name] = subprocess.check_output(
                ["git", *cmd], cwd=lifetime.ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            manifest[name] = None
    if args.trusted_upstream:
        manifest["packages"].update({k: version(k) for k in ("streamlit", "pyarrow")})
        manifest["inputs"]["web_app"] = matr.sha(lifetime.ROOT / "batteryml_web/app.py")
    if args.pairs:
        manifest["inputs"]["pairs"] = matr.sha(args.pairs)
    sources = [path for path in Path(__file__).parent.glob("*.py")]
    manifest["modules"] = {k.name: matr.sha(k) for k in sorted(sources)}
    try:
        data = archive.read_v3(args.archive)
        guidance.run(args.archive, out)
        manifest["completed"].append("offline_guidance_checks")
        lifetime.run(data[0], data[1], data[-1], out)
        manifest["completed"].append("lifetime")
        soh.run(args.archive, out)
        manifest["completed"].append("soh")
        if args.pairs:
            timing.run(args.pairs, out)
            manifest["completed"].append("observations")
        if args.matr_raw:
            audit = matr.run(
                args.matr_raw, out, data, project=bool(args.trusted_upstream)
            )
            for field in ("soh_input_scaling", "soh_label_scaling"):
                if not audit[field]["train_refit_allclose_1e_5"]:
                    manifest["diagnostics"].append(
                        field
                        + ": training-only refit differs at 1e-5. See source_scaling.json"
                    )
            manifest["completed"].append("matr_raw")
        if args.trusted_upstream:
            routes.run(args.trusted_upstream.resolve(), out, data[0])
            manifest["completed"].append("matched_execution")
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = type(exc).__name__
        raise
    finally:
        manifest["output_sha256"] = {
            k.name: matr.sha(k) for k in sorted(out.iterdir()) if k.is_file()
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
    print("Completed:", ", ".join(manifest["completed"]))
    for warning in manifest["diagnostics"]:
        print("REVIEW", warning)
    print("Review", out / "manifest.json")


if __name__ == "__main__":
    main()
