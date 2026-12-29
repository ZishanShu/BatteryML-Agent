"""NP-07. Freeze recommendations in a process with no benchmark data argument."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from batteryml_web.agent import config_advisor as advisor
from batteryml_web.core.config_task import TASK_RUL, TASK_SOH

ROOT = Path(__file__).resolve().parents[2]


def requests_for_trials():
    """Primary orders are fixed. Remaining orders are sensitivity checks only."""
    for order in ("standard", "reverse", "rotate"):
        for mode in ("xgb", "method"):
            yield (
                mode + "_" + order,
                advisor.build_request(
                    ROOT,
                    dataset="MATR",
                    task=TASK_RUL,
                    mode=mode,
                    ready=["MATR"],
                    goal="accuracy",
                    order=order,
                ),
            )
    for goal in ("replication", "transfer"):
        yield (
            "dataset_" + goal,
            advisor.build_request(
                ROOT, dataset="MATR", task=TASK_RUL, mode="dataset", ready=[], goal=goal
            ),
        )
    yield (
        "soh_method",
        advisor.build_request(
            ROOT,
            dataset="MATR",
            task=TASK_SOH,
            mode="method",
            ready=["MATR"],
            goal="accuracy",
        ),
    )


def fresh(path: Path):
    out = path.resolve()
    if ROOT in out.parents and ROOT / "runs" not in out.parents:
        raise ValueError("Choose an output outside Git or a new directory under runs/")
    out.mkdir(parents=True, exist_ok=False)
    return out


def dump(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(path, credentials):
    out = fresh(path)
    planned = dict(requests_for_trials())
    dump(
        out / "plan.json",
        {
            "baseline": "xgb_default",
            "primary_metric": "MAE cycles on MATR primary",
            "primary_trials": ["xgb_standard", "method_standard"],
            "controls": "Lowest five-fold training MAE in the same menu. Ties use first entry.",
            "other_orders": "Sensitivity only. No replacement of the primary selection.",
            "prompts": planned,
        },
    )
    paths = []
    for name, request in planned.items():
        try:
            result = advisor.recommend(ROOT, request, credentials=credentials)
            record = result["record"]
            (out / (name + ".yaml")).write_text(result["yaml"], encoding="utf-8")
        except advisor.InvalidAdvice as exc:
            record = exc.record
        except (OSError, RuntimeError, ValueError) as exc:
            record = {
                "accepted": False,
                "request": request,
                "error_type": type(exc).__name__,
            }
        path = out / (name + ".json")
        dump(path, record)
        paths.append(path)
        print(name, record.get("choice", "REJECTED"), flush=True)
    dump(
        out / "lock.json",
        {
            p.name: digest(p)
            for p in [out / "plan.json", *paths, *sorted(out.glob("*.yaml"))]
        },
    )


def read_frozen(path):
    """Resolve the exact recorded prompts, replies, choices and YAMLs again."""
    lock = json.loads((path / "lock.json").read_text())
    plan = json.loads((path / "plan.json").read_text())
    planned = dict(requests_for_trials())
    if plan["prompts"] != planned or lock["plan.json"] != digest(path / "plan.json"):
        raise ValueError("Experiment plan differs")
    choices = {}
    for name, request in planned.items():
        f = path / (name + ".json")
        r = json.loads(f.read_text())
        if digest(f) != lock.get(f.name) or r["request"] != request:
            raise ValueError("Changed trial record")
        choices[name] = None
        if not r["accepted"]:
            continue
        checked = advisor.resolve(ROOT, r["request"], r["reply"])
        y = path / (name + ".yaml")
        if (
            checked["choice"] != r["choice"]
            or checked["yaml"] != y.read_text()
            or digest(y) != lock.get(y.name)
            or digest(y) != r["yaml_sha256"]
            or r["finish_reason"] not in ("stop", "")
        ):
            raise ValueError("Invalid stored selection")
        choices[name] = checked["choice"]
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    creds = {
        k: os.environ.get("ADVISOR_" + k.upper(), "")
        for k in ("base_url", "api_key", "model")
    }
    if not all(creds.values()):
        parser.error("Set ADVISOR_BASE_URL, ADVISOR_API_KEY and ADVISOR_MODEL")
    collect(args.out, creds)


if __name__ == "__main__":
    main()
