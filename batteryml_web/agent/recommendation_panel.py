"""NP-06. Optional, review-only catalog recommendations on Run Model."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import yaml

from batteryml_web.agent.execution import build_run_command
from batteryml_web.core.config_task import TASK_RUL
from batteryml_web.ui.llm_state import (
    is_llm_configured,
    llm_credentials,
    llm_settings_fingerprint,
    set_llm_connection_result,
)

_MODES = {
    "method": "Method and configuration for this dataset",
    "dataset": "Dataset and compatible configuration",
    "xgb": "XGBoost parameters for MATR",
}
_GOALS = {
    "accuracy": "Lower expected absolute error",
    "simple": "Favor simple, interpretable models",
    "replication": "Reproduce a standard example",
    "transfer": "Explore a different data source",
}
_RESULT = "run_advisor_result"


def _unchanged(path, digest):
    try:
        return (
            not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        )
    except OSError:
        return False


def _select(st, dataset, model, path, digest):
    """Only runs on explicit user confirmation, before widgets are recreated."""
    st.session_state.pop(_RESULT, None)
    if not _unchanged(path, digest):
        st.warning("The preset changed before approval. Request a new recommendation.")
        return
    st.session_state["selected_dataset"] = dataset
    st.session_state["run_dataset_select"] = dataset
    st.session_state["run_model_select"] = model
    st.session_state["run_config_select"] = path


def _propose(st, root, dataset, task, mode, goal, ready, describe_error):
    # Only a user request triggers inspecting the supported catalog or contacting a provider.
    from batteryml_web.agent import config_advisor

    try:
        supported = config_advisor.available_datasets(root, task)
        if dataset not in supported:
            st.info("Choose MATR or HUST with a compatible preset to use this advisor.")
            return None
        request = config_advisor.build_request(
            root,
            dataset=dataset,
            task=task,
            mode=mode,
            goal=goal,
            ready=[ds for ds in ready if ds in supported],
        )
    except (OSError, ValueError, yaml.YAMLError):
        st.info(
            "No compatible presets are available for this selection. Check the registered configurations."
        )
        return None
    try:
        with st.spinner("Requesting a recommendation…"):
            result = config_advisor.recommend(
                root, request, credentials=llm_credentials()
            )
    except (ValueError, yaml.YAMLError):
        st.warning(
            "The reply did not match the permitted choices. No configuration was selected."
        )
        return None
    except (RuntimeError, OSError) as exc:
        message = describe_error(exc)
        set_llm_connection_result(False, message)
        st.warning(message)
        return None
    set_llm_connection_result(True, "LLM request completed.")
    return result


def render_advisor(
    st,
    *,
    root: Path,
    configs,
    readiness,
    dataset,
    task,
    config_path,
    describe_error,
    stage_for_review,
):
    """Offer reviewed selection or an exact YAML download. Never dispatch a run."""
    with st.expander("Ask the LLM to choose a configuration", expanded=False):
        st.caption(
            "The assistant chooses from catalog options for MATR and HUST. It receives the task, "
            "goal and catalog metadata. Dataset planning also includes readiness. "
            "No measurements or held-out scores are sent. "
            "The proposed settings require your review. Training starts only on request."
        )
        modes = ["method", "dataset"]
        if dataset == "MATR" and task == TASK_RUL:
            modes.append("xgb")
        if st.session_state.get("advisor_mode") not in modes:
            st.session_state.pop("advisor_mode", None)
        mode = st.selectbox(
            "Recommendation scope", modes, format_func=_MODES.get, key="advisor_mode"
        )
        goals = (
            ["replication", "transfer"]
            if mode == "dataset"
            else ["accuracy", "simple", "replication"]
        )
        if st.session_state.get("advisor_goal") not in goals:
            st.session_state.pop("advisor_goal", None)
        goal = st.selectbox(
            "Recommendation goal", goals, format_func=_GOALS.get, key="advisor_goal"
        )
        ready = sorted(ds for ds, info in readiness.items() if info["ready"])
        fingerprint = hashlib.sha256(llm_settings_fingerprint().encode()).hexdigest()
        context = (
            dataset,
            task,
            config_path,
            mode,
            goal,
            ready,
            fingerprint,
            st.session_state.get("project_root"),
        )
        if st.session_state.get(_RESULT, {}).get("context") != context:
            st.session_state.pop(_RESULT, None)
        configured = is_llm_configured()
        if not configured:
            st.caption("Connect an LLM in Settings to request a recommendation.")
        if (
            st.button(
                "Get recommendation", key="advisor_request", disabled=not configured
            )
            and configured
        ):
            st.session_state.pop(_RESULT, None)
            result = _propose(
                st, root, dataset, task, mode, goal, ready, describe_error
            )
            if result:
                st.session_state[_RESULT] = {"context": context, "proposal": result}

        if _RESULT not in st.session_state:
            return
        result = st.session_state[_RESULT]["proposal"]
        target, model = result["dataset"], result["model"]
        path = root / result["config"]
        if not _unchanged(path, result["source_sha256"]):
            st.session_state.pop(_RESULT, None)
            st.warning("The source preset changed. Request a new recommendation.")
            return
        st.markdown(f"**{target} · {model}**  ·  `{result['choice']}`")
        st.caption(f"Source preset · {result['config']}")
        st.caption("Model rationale · unverified")
        st.text(result["reason"])
        if target == "MATR" and task == TASK_RUL:
            st.info(
                "All MATR lifetime options here use the primary split and the same 1,000 features. Check that this matches your intended test cohort."
            )
            if config_path and Path(config_path).name != "matr_1.yaml":
                st.warning(
                    "This recommendation uses matr_1.yaml. Switching from another split also changes the experiment."
                )
        if target == "HUST" and task == TASK_RUL:
            st.warning(
                "Check for observed 80% capacity crossings before interpreting HUST scores. A padded label records a fallback endpoint."
            )
        st.caption(
            "A rationale does not establish accuracy. Compare presets using training-only validation before testing."
        )
        if result["params"]:
            st.caption("Proposed changes to model parameters")
            st.json(result["params"])
        st.code(result["yaml"], language="yaml")
        st.caption(
            "Check the split and model settings. Review the request and answer for private information before sharing."
        )
        left, right = st.columns(2)
        left.download_button(
            "Download exact YAML",
            result["yaml"],
            file_name="recommendation.yaml",
            mime="application/yaml",
            key="advisor_yaml",
        )
        right.download_button(
            "Download recommendation record",
            json.dumps(result["record"], ensure_ascii=False, indent=2),
            file_name="recommendation.json",
            mime="application/json",
            key="advisor_record",
        )
        if not result["ready"] or target not in ready:
            st.info(f"Prepare {target} in Prepare Data before using these settings.")
            return

        if not result["params"] and path in configs.get((target, task, model), []):
            if path == config_path:
                st.success(
                    "The recommended settings already match the current selection."
                )
                return
            st.button(
                "Select this registered configuration",
                key="advisor_apply",
                on_click=_select,
                args=(st, target, model, path, result["source_sha256"]),
            )
            st.caption(
                "This updates the selectors only. Open Command & Run to review and start the run."
            )
        else:
            st.info(
                "Run Model still uses the current selection. To use the proposal, save a validated copy in "
                "your project and open Quick experience for review."
            )
            if st.button(
                "Save proposed YAML and open Quick experience", key="advisor_stage"
            ):
                stage_for_review(result["yaml"].encode("utf-8"), target, task)
            st.caption(
                "For a manual CPU run, save the downloaded YAML as recommendation.yaml "
                "in the repository root and use the command below with a fresh workspace."
            )
            command = build_run_command(
                config_path="recommendation.yaml",
                workspace="runs/recommended_trial",
                task=task,
                device="cpu",
                seed=0,
            )
            st.code(shlex.join(["python", *command[1:]]), language="bash")
