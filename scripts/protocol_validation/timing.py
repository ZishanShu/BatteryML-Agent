"""NP-02. Summarize offline observer pairs without imputing missing effort."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

METRICS = ("steps", "config_s", "active_s")
DELTAS = [f"B_minus_A_{name}" for name in METRICS]
RAW = [f"{route}_{name}" for route in "AB" for name in METRICS]
OUTCOMES = ["outcome_A", "outcome_B"]
BASE = ["operator", "trial", "order", "run_A", "run_B", "status", *DELTAS]
STATUSES = {"eligible", "unpaired", "unfinished", "unchecked", "unverified_match"}


def _measure(row, name):
    n = float(row[name])
    if not math.isfinite(n) or (name.endswith("_steps") and not n.is_integer()):
        raise ValueError(f"Invalid measurement {name}")
    return n


def _validate(row, has_raw):
    op, trial, order = row["operator"], row["trial"], row["order"]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", op) or not re.fullmatch(
        r"[1-9][0-9]{0,2}", trial
    ):
        raise ValueError("Invalid operator code or trial number")
    if order not in ("AB", "BA") or row["status"] not in STATUSES:
        raise ValueError("Unknown route order or pair status")
    routes = order[:1] if row["status"] == "unpaired" else order
    for route in "AB":
        expected = f"{op}_{trial}_{route}" if route in routes else ""
        if row[f"run_{route}"] != expected:
            raise ValueError("Missing or inconsistent run identifier")
        if has_raw:
            outcome = row[f"outcome_{route}"]
            if route in routes:
                if outcome not in ("complete", "failed", "incomplete", "pending"):
                    raise ValueError("Unknown run outcome")
                if row["status"] == "eligible" and outcome != "complete":
                    raise ValueError("An unfinished run cannot be eligible")
            elif outcome:
                raise ValueError("Outcome without a run")
    if row["status"] != "eligible":
        if any(row[key] for key in DELTAS):
            raise ValueError("An excluded pair must have empty differences")
        return None
    values = {k: _measure(row, k) for k in DELTAS}
    if has_raw:
        values.update({k: _measure(row, k) for k in RAW})
        for route in "AB":
            if values[route + "_steps"] < 1 or not (
                0 < values[route + "_config_s"] < values[route + "_active_s"]
            ):
                raise ValueError("Check manual steps and active/configuration times")
        for key in METRICS:
            delta = values["B_" + key] - values["A_" + key]
            if abs(delta - values["B_minus_A_" + key]) > 1e-6:
                raise ValueError(f"Inconsistent difference for {key}")
    return values


def _distribution(values):
    q1, _, q3 = (
        quantiles(values, n=4, method="inclusive") if len(values) > 1 else [None] * 3
    )
    return {"median": median(values), "q1": q1, "q3": q3}


def run(pairs_file: Path, out: Path) -> dict:
    """Read pairs.csv. Give each operator equal weight across eligible trials."""
    seen = set()
    states, outcomes, orders = Counter(), Counter(), Counter()
    observations = defaultdict(list)
    with pairs_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or set(BASE) - set(headers):
            raise ValueError("Expected the observer pairs.csv header")
        # The original observer exported differences only. Keep these separate
        # from current exports, which can also be checked against the two runs.
        has_raw = bool(set(headers).intersection(RAW + OUTCOMES))
        if has_raw and set(RAW + OUTCOMES) - set(headers):
            raise ValueError("Incomplete per-route schema")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {reader.line_num}")
            key = row["operator"], row["trial"]
            if key in seen:
                raise ValueError(f"Duplicate operator/trial on line {reader.line_num}")
            seen.add(key)
            measurements = _validate(row, has_raw)
            states[row["status"]] += 1
            if has_raw:
                for route in "AB":
                    outcome = row["outcome_" + route]
                    if outcome:
                        outcomes[f"{route}_{outcome}"] += 1
            if measurements is not None:
                orders[row["order"]] += 1
                observations[row["operator"]].append(measurements)
    fields = DELTAS + RAW if has_raw else DELTAS
    operators = {
        op: {
            "eligible_trials": len(rows),
            **{k: median(r[k] for r in rows) for k in fields},
        }
        for op, rows in observations.items()
    }
    summary = {
        "routes": {"A": "Upstream BatteryML CLI", "B": "Quick experience"},
        "design": "LLM off. Differences B minus A. Negative values indicate less effort on B.",
        "method": "Within-operator median, then median and inclusive quartiles across operators.",
        "basis": "Observer-reported verification. No independent check of numerical equivalence.",
        "pairs": len(seen),
        "eligible_pairs": states["eligible"],
        "excluded_pairs": len(seen) - states["eligible"],
        "status_counts": dict(states),
        "eligible_orders": dict(orders),
        "route_outcomes": dict(outcomes) if has_raw else None,
        "observed_operators": len({op for op, _ in seen}),
        "eligible_operators": len(operators),
        "operator_medians": operators,
        "summary": {
            k: _distribution([v[k] for v in operators.values()]) for k in fields
        }
        if operators
        else None,
    }
    with (out / "timing.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs_file", type=Path)
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.pairs_file, args.out)
