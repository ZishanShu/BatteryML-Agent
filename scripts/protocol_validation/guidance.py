"""NP-01. Rehearse two guidance checks offline, without LLM inference."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from batteryml_web.agent.config_explanation import (
    CONFIG_EXPLANATION_SYSTEM_PROMPT,
    build_config_explanation_prompt,
    build_run_guidance_prompt,
)
from batteryml_web.agent.execution import build_run_command
from batteryml_web.core.config_registry import ConfigRegistry, select_config_for_hint
from batteryml_web.core.config_task import TASK_RUL

from .archive import digest, read_v3

ROOT = Path(__file__).resolve().parents[2]


def _check(condition, detail):
    if not condition:
        raise ValueError(f"NP-01: {detail}")


def split_ids(splitter):
    """Intercept the actual splitter's ID lists before it resolves files."""
    from batteryml.builders import TRAIN_TEST_SPLITTERS
    from batteryml.train_test_split.MATR_split import MATRTrainTestSplitter

    with patch.object(
        MATRTrainTestSplitter, "__init__", autospec=True, return_value=None
    ) as base:
        TRAIN_TEST_SPLITTERS.build(splitter)
    base.assert_called_once()
    _, _, train, test = base.call_args.args
    _check(
        len(set(train + test)) == len(train) + len(test),
        "duplicate or overlapping cells",
    )
    return {
        "train_ids": ["MATR_" + c for c in train],
        "test_ids": ["MATR_" + c for c in test],
        "n_train": len(train),
        "n_test": len(test),
    }


def configurations():
    entries = (
        ConfigRegistry(ROOT).build().get_configs_for_selection("MATR", TASK_RUL, "xgb")
    )
    ambiguous = select_config_for_hint(entries, "XGBoost on MATR")
    _check(
        ambiguous["status"] == "ambiguous",
        "a generic request must not decide the split",
    )
    comparison = {}
    configs = []
    for index, hint in enumerate(("primary", "secondary"), start=1):
        result = select_config_for_hint(entries, f"Use the {hint} test split")
        _check(result["status"] == "chosen", f"could not resolve {hint}")
        entry = result["entry"]
        path = entry.config_path.relative_to(ROOT).as_posix()
        _check(
            path == f"configs/baselines/sklearn/xgb/matr_{index}.yaml",
            "unexpected registry path",
        )
        raw = entry.config_path.read_bytes()
        config = deepcopy(entry.metadata["yaml"])
        split = config["train_test_split"]
        ids = split_ids(split)
        name = split.pop("name")
        configs.append(config)
        prompt = build_config_explanation_prompt(
            dataset=entry.dataset,
            task=entry.task,
            model_key=entry.model_key,
            model_display=entry.model_display,
            config_path=path,
            config_text=raw.decode("utf-8"),
        )
        comparison[hint] = {
            "path": path,
            "sha256": digest(raw),
            "splitter": name,
            **ids,
            "request": {"system": CONFIG_EXPLANATION_SYSTEM_PROMPT, "user": prompt},
        }
    first, second = comparison.values()
    _check(
        configs[0] == configs[1] and first["splitter"] != second["splitter"],
        "expected only train_test_split.name to differ",
    )
    _check(first["train_ids"] == second["train_ids"], "different training rows")
    _check(set(first["test_ids"]).isdisjoint(second["test_ids"]), "test overlap")
    return comparison


def compare_archive(archive_path, primary):
    """IDs from the first artifact only. The second has no row identifiers."""
    _, ids, _, _, manifests = read_v3(archive_path)
    _check(
        ids[0] == primary["train_ids"] and ids[2] == primary["test_ids"],
        "primary ID order mismatch",
    )
    runs = []
    with ZipFile(archive_path) as archive:
        for i, manifest in enumerate(manifests[:2]):
            (path,) = manifest["artifacts"]["config_files"]
            _check(
                digest(archive.read(path)) == primary["sha256"],
                "consumed YAML mismatch",
            )
            _check(
                manifest["command"][2:4] == ["run", primary["path"]], "command mismatch"
            )
            runs.append(
                {
                    "run_id": manifest["run_id"],
                    "commit": manifest["git_commit"],
                    "yaml_matches_primary": True,
                    "explicit_ids": i == 0,
                }
            )
    return {
        "runs": runs,
        "arrays_equal": True,
        "id_mapping": "First run matched by ordered IDs. Second inferred from identical distinct rows.",
    }


def _probe():
    """Execute in a child process. Stop the real wrapper before dispatch."""
    from batteryml_web.core import run_batteryml_cli

    parse_args = argparse.ArgumentParser.parse_args

    def intercept(parser):
        target = sys.argv[1:]
        _check(len(target) >= 2 and target[0] == "run", "expected run and a YAML path")
        invalid = [target[0], "--config", *target[1:]]
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                parse_args(parser, invalid)
        except SystemExit as exc:
            _check(
                exc.code == 2 and "--config" in err.getvalue(), "wrong parser failure"
            )
        else:
            raise ValueError("NP-01: the injected error was not rejected")
        args = parse_args(parser, target)
        _check(
            args.train
            and args.eval
            and args.device == "cpu"
            and args.seed == 0
            and args.config == target[1],
            "the correction changed the experiment",
        )
        print(
            json.dumps(
                {
                    "failed_args": invalid,
                    "exit_code": 2,
                    "stderr": err.getvalue(),
                    "corrected_args": target,
                    "parsed": {k: v for k, v in vars(args).items() if k != "func"},
                    "training_dispatched": False,
                }
            )
        )
        raise SystemExit(0)

    with patch.object(argparse.ArgumentParser, "parse_args", intercept):
        run_batteryml_cli.main()


def parser_check(config_path):
    command = build_run_command(
        config_path=config_path,
        workspace="runs/reference_matr_xgb",
        task=TASK_RUL,
        device="cpu",
        seed=0,
    )
    # The wrapper mutates sys.argv, sys.path and the download hook. Isolate all three.
    result = subprocess.run(
        [sys.executable, "-m", "scripts.protocol_validation.guidance", *command[2:]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    probe = json.loads(result.stdout.splitlines()[-1])
    probe["request"] = {
        "user": build_run_guidance_prompt("explain_error", probe["stderr"][-500:]),
    }
    return probe


def run(archive_path: Path, out: Path) -> dict:
    choices = configurations()
    primary = choices["primary"]
    report = {
        "mode": "offline",
        "llm_calls": 0,
        "configuration": choices,
        "deterministic_checks": {
            "explicit_primary_choice": primary["path"],
            "only_differing_field": "train_test_split.name",
            "test_overlap": 0,
            **compare_archive(archive_path, primary),
        },
        "troubleshooting": parser_check(primary["path"]),
        "limitations": (
            "Request previews use the Run Model builders with relative paths and a deliberately "
            "induced parser failure. The two YAMLs are offered as separate examples, not an "
            "observed UI selection. No assistant answered and no training ran in this check."
        ),
        "manual_follow_up": (
            "Record the selected YAML and actual Run Model advice. Compare the named splitter "
            "with the intended cohort and check the consumed YAML and ordered IDs after a fresh run. "
            "For Logs / Debug, retain a captured failure, review the suggested fix, and verify "
            "the rerun in a new workspace. Do not execute model-generated text automatically."
        ),
    }
    with (out / "guidance.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    if sys.argv[1:2] != ["run"]:
        raise SystemExit("Run this check through scripts.protocol_validation.")
    _probe()
