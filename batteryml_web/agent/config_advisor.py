"""Let an optional LLM pick one vetted configuration or a fixed-size shortlist.

Only a catalog ID crosses from model output to configuration generation. No
paths, commands, Python, parameter values or YAML are accepted from a reply.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import yaml

from batteryml_web.core.config_task import TASK_RUL, TASK_SOH, resolve_config_task
from batteryml_web.core.config_validator import validate_config

from .failure_taxonomy import redact
from .llm_client import run_llm_prompt

DATASETS = {"MATR": "MATRPrimaryTestTrainTestSplitter", "HUST": "HUSTTrainTestSplitter"}
CLASSES = {
    "xgb": "XGBoostRULPredictor",
    "ridge": "RidgeRULPredictor",
    "plsr": "PLSRRULPredictor",
    "pcr": "PCRRULPredictor",
    "rf": "RandomForestRULPredictor",
}
GOALS = {
    "accuracy": "Prioritize low expected held-out MAE on new cells.",
    "simple": "Prefer low model complexity and interpretable fits.",
    "replication": "Prefer a standard, reproducible CPU example.",
    "transfer": "Explore a different public source from the selected dataset.",
}
# The order is fixed before scoring. Only the model section may change.
PROFILES = {
    "xgb_default": {},
    "xgb_shallow": {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.05,
        "reg_lambda": 5.0,
    },
    "xgb_medium": {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.08,
        "reg_lambda": 2.0,
    },
    "xgb_short": {
        "n_estimators": 50,
        "max_depth": 2,
        "learning_rate": 0.1,
        "reg_lambda": 1.0,
    },
    "ridge_default": {},
    "ridge_strong": {"alpha": 10.0},
    "plsr_default": {},
    "plsr_small": {"n_components": 3},
    "pcr_default": {},
}
SYSTEM = (
    "Select exactly one option from the supplied list. Return one JSON object with "
    'keys "choice" (exact ID as a string) and "reason" (one sentence, at most 30 words). '
    "No Markdown or additional keys. Do not invent results or claim guaranteed improvement."
)


def _source(root: Path, task: str, ds: str, key: str):
    if ds not in DATASETS or key not in CLASSES or task not in (TASK_RUL, TASK_SOH):
        raise ValueError("Unsupported public profile")
    if task == TASK_RUL:
        stem = "matr_1" if ds == "MATR" else "hust"
        rel = f"configs/baselines/sklearn/{key}/{stem}.yaml"
    else:
        rel = f"configs/soh/{key}/{ds.lower()}.yaml"
    path = root / rel
    if not path.is_file():
        return None
    if not path.resolve().is_relative_to((root / "configs").resolve()):
        raise ValueError("Source outside the configuration directory")
    blob = path.read_bytes()
    cfg = yaml.safe_load(blob)
    if (
        not isinstance(cfg, dict)
        or resolve_config_task(cfg).task != task
        or not isinstance(cfg.get("model"), dict)
        or cfg["model"].get("name") != CLASSES[key]
        or cfg.get("train_test_split")
        != {"name": DATASETS[ds], "cell_data_path": f"data/processed/{ds}"}
    ):
        raise ValueError(f"Wrong model, task or split in {rel}")
    # Do not copy free text, hooks, paths or user-supplied names into prompts.
    allowed = {
        "ridge": {"alpha"},
        "pcr": {"n_components"},
        "plsr": {"n_components", "scale"},
    }
    for field, value in cfg["model"].items():
        if field == "name":
            continue
        if (
            field not in allowed.get(key, set())
            or type(value) not in (int, float, bool)
            or not math.isfinite(value)
        ):
            raise ValueError("Unsupported model metadata")
    return rel, cfg, hashlib.sha256(blob).hexdigest()


def available_datasets(root: Path, task: str) -> list[str]:
    if task not in (TASK_RUL, TASK_SOH):
        return []
    return [
        ds
        for ds in DATASETS
        if _source(root, task, ds, "ridge" if task == TASK_SOH else "xgb")
    ]


def catalog(root: Path, dataset: str, task: str, mode: str) -> dict:
    if mode not in ("method", "xgb", "dataset") or dataset not in DATASETS:
        raise ValueError("Unsupported advisory mode or dataset")
    if mode == "xgb" and (task != TASK_RUL or dataset != "MATR"):
        raise ValueError("Parameter comparison requires MATR lifetime prediction")
    entries = {}
    for ds in DATASETS if mode == "dataset" else [dataset]:
        reference = "ridge" if task == TASK_SOH else "xgb"
        base = _source(root, task, ds, reference)
        if not base:
            continue
        profiles = PROFILES
        if task == TASK_SOH:
            profiles = {"ridge_default": {}, "xgb_default": {}, "rf_default": {}}
        elif ds == "HUST":
            # HUST PCR and PLSR use a different observation window.
            profiles = {"xgb_default": {}, "ridge_default": {}}
        if mode == "dataset":
            profiles = {reference + "_default": {}}
        for name, params in profiles.items():
            model = name.split("_")[0]
            if mode == "xgb" and model != "xgb":
                continue
            spec = _source(root, task, ds, model)
            if not spec:
                continue
            path, cfg, digest = spec
            if {k: v for k, v in cfg.items() if k != "model"} != {
                k: v for k, v in base[1].items() if k != "model"
            }:
                raise ValueError(
                    f"Candidate would change the feature or target definition: {path}"
                )
            entries[ds if mode == "dataset" else name] = {
                "dataset": ds,
                "model": model,
                "config": path,
                "source_sha256": digest,
                "params": dict(params),
                "model_spec": {**cfg["model"], **params},
            }
    if len(entries) < 2:
        raise ValueError("Fewer than two compatible configurations are available")
    return entries


def build_request(
    root: Path,
    *,
    dataset: str,
    task: str,
    mode: str,
    ready: list[str],
    goal: str = "accuracy",
    order: str = "standard",
) -> dict:
    """Build a metadata-only prompt. No arbitrary measurements, IDs or paths."""
    choices = catalog(root, dataset, task, mode)
    if goal not in GOALS or (goal == "transfer" and mode != "dataset"):
        raise ValueError("Unsupported objective")
    if order == "reverse":
        choices = dict(reversed(list(choices.items())))
    elif order == "rotate":
        pairs = list(choices.items())
        mid = len(pairs) // 2
        choices = dict(pairs[mid:] + pairs[:mid])
    elif order != "standard":
        raise ValueError("Unsupported ordering")
    ready = sorted(set(ready).intersection(DATASETS))
    lines = [f"Task: {task}. Current dataset: {dataset}. CPU only.", GOALS[goal]]
    if mode == "dataset":
        lines.append(
            "Choose a dataset for planning. MATR is the reference example. HUST is a separate cycling study. Check endpoint coverage before interpreting lifetime."
        )
    elif task == TASK_SOH:
        lines.append(
            "Choose an observed-cycle SOH estimator. The features are 32 voltage points and 5 summaries. Split by cell."
        )
    else:
        lines.extend(
            [
                f"Choose {'XGBoost settings' if mode == 'xgb' else 'one model and settings'} for total cycle life.",
                f"Training cells: {41 if dataset == 'MATR' else 55}. Features: 1000 correlated early-cycle discharge capacity differences. Fixed cell split. Log lifetime target.",
                "No training scores or test results available. Consider generalization with limited independent cells.",
            ]
        )
    for name, entry in choices.items():
        spec = entry["model_spec"]
        details = (
            ", ".join(f"{k}={v}" for k, v in spec.items() if k != "name")
            or "library defaults"
        )
        state = "ready" if entry["dataset"] in ready else "preparation required"
        context = f" ({state})" if mode == "dataset" else ""
        lines.append(f"{name}: {entry['model']} {details}{context}")
    return {
        "dataset": dataset,
        "task": task,
        "mode": mode,
        "ready": ready,
        "goal": goal,
        "order": order,
        "choices": choices,
        "system": SYSTEM,
        "prompt": "\n".join(lines),
    }


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def _json_reply(reply: str):
    # Accept a single fenced JSON object, never extract JSON from surrounding prose.
    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", reply.strip(), flags=re.IGNORECASE | re.DOTALL
    )
    return json.loads(match[1] if match else reply, object_pairs_hook=_unique)


def _choice(key, reason, choices: dict) -> tuple[str, str]:
    if (
        not isinstance(key, str)
        or key not in choices
        or not isinstance(reason, str)
        or not 1 <= len(reason.strip()) <= 500
    ):
        raise ValueError("Expected one catalog ID and a short reason")
    return key, reason.strip()


def _parse(reply: str, choices: dict) -> tuple[str, str]:
    obj = _json_reply(reply)
    if not isinstance(obj, dict) or set(obj) != {"choice", "reason"}:
        raise ValueError("Expected one catalog ID and a short reason")
    return _choice(obj["choice"], obj["reason"], choices)


class InvalidAdvice(ValueError):
    """The caller may retain the failed trial without applying a fallback."""

    def __init__(self, record):
        super().__init__(
            "The assistant gave an invalid or incomplete selection. No settings have changed."
        )
        self.record = record


def _checked(root, request):
    expected = build_request(
        root,
        **{
            k: request[k] for k in ("mode", "goal", "dataset", "task", "order", "ready")
        },
    )
    if request != expected or list(request["choices"]) != list(expected["choices"]):
        raise ValueError("Changed configuration or stale advisory request")
    return expected


def resolve(root: Path, request: dict, reply: str) -> dict:
    """Replay the choice against local YAML and check structure without execution."""
    expected = _checked(root, request)
    key, reason = _parse(reply, expected["choices"])
    return _resolve_entry(root, expected, key, reason)


def _resolve_entry(root, request, key, reason):
    item = request["choices"][key]
    source = _source(root, request["task"], item["dataset"], item["model"])
    if not source or source[2] != item["source_sha256"]:
        raise ValueError("Configuration changed during the request")
    cfg = source[1]
    cfg["model"].update(item["params"])
    if not validate_config(cfg, require_data=False)["valid"]:
        raise ValueError("Configuration failed the BatteryML structural checks")
    return {
        **item,
        "choice": key,
        "reason": reason,
        "ready": item["dataset"] in request["ready"],
        "yaml": yaml.safe_dump(cfg, sort_keys=False),
    }


def _request_record(request, credentials):
    exchange = {}
    raw = run_llm_prompt(
        request["prompt"],
        system_prompt=request["system"],
        exchange=exchange,
        **credentials,
    )

    def clean(value):
        text = str(value or "")
        if credentials.get("api_key"):
            text = text.replace(credentials["api_key"], "[redacted]")
        return redact(text)

    meta = exchange.get("response_meta", {})
    return {
        "request": request,
        "model": clean(credentials["model"]),
        "returned_model": clean(meta.get("model")),
        "temperature": exchange["request_body"]["temperature"],
        "reply": clean(raw),
        "finish_reason": clean(meta.get("finish_reason")),
        "sent_at": exchange["sent_at"],
        "received_at": exchange["received_at"],
        "accepted": False,
    }


def recommend(root: Path, request: dict, *, credentials: dict) -> dict:
    request = _checked(root, request)
    record = _request_record(request, credentials)
    try:
        if record["finish_reason"] not in {"stop", ""}:
            raise ValueError("Incomplete response")
        result = resolve(root, request, record["reply"])
    except (ValueError, TypeError, RecursionError) as exc:
        raise InvalidAdvice(record) from exc
    record.update(
        accepted=True,
        choice=result["choice"],
        yaml_sha256=hashlib.sha256(result["yaml"].encode()).hexdigest(),
    )
    return {**result, "record": record}


def _shortlist_request(request, budget):
    prompt = request["prompt"].replace(
        "Choose one model and settings", "Choose model configurations"
    )
    allowed = ", ".join(request["choices"])
    return {
        **request,
        "budget": budget,
        "system": (
            f"Select exactly {budget} different preset IDs from the user's list. "
            "Return only one JSON object mapping each selected ID to a short reason "
            "(up to 12 words per reason). No duplicate keys, nested objects or extra fields. "
            "Do not claim measured results or guaranteed improvement."
        ),
        "prompt": (
            f"{prompt}\nChoose exactly {budget} distinct IDs for five-fold validation "
            "on training cells. Each key must be one of the listed preset IDs. "
            f"Allowed keys: {allowed}. Use one reason string as the value for each key."
        ),
    }


def recommend_many(
    root: Path, request: dict, *, credentials: dict, budget: int
) -> dict:
    """One request, exactly K approved presets. Never fill gaps with other choices."""
    if type(budget) is not int or not 1 <= budget <= len(request["choices"]):
        raise ValueError("Invalid shortlist size")
    if budget == 1:
        result = recommend(root, request, credentials=credentials)
        record = result.pop("record")
        items = [result]
    else:
        request = _checked(root, request)
        if request["mode"] not in ("xgb", "method"):
            raise ValueError("The shortlist requires a fixed dataset")
        record = _request_record(_shortlist_request(request, budget), credentials)
        try:
            if record["finish_reason"] not in {"stop", ""}:
                raise ValueError("Incomplete response")
            reply = _json_reply(record["reply"])
            # A provider may wrap the mapping in a JSON array, or emit
            # separate mappings per choice. Preserve order and check for
            # duplicate keys across the entire response before counting.
            if isinstance(reply, list):
                if not all(isinstance(row, dict) and row for row in reply):
                    raise ValueError("Expected non-empty preset mappings")
                reply = _unique([pair for row in reply for pair in row.items()])
            if not isinstance(reply, dict) or len(reply) != budget:
                raise ValueError("Wrong number of recommendations")
            expected = _checked(root, request)
            items = [
                _resolve_entry(
                    root, expected, *_choice(key, reason, expected["choices"])
                )
                for key, reason in reply.items()
            ]
        except (ValueError, TypeError, RecursionError) as exc:
            raise InvalidAdvice(record) from exc
    record.update(
        accepted=True,
        budget=budget,
        choices=[item["choice"] for item in items],
        reasons={item["choice"]: item["reason"] for item in items},
        yaml_hashes={
            item["choice"]: hashlib.sha256(item["yaml"].encode()).hexdigest()
            for item in items
        },
    )
    return {"record": record, "items": items}
