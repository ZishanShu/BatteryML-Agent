"""NP-08. Approve one constrained comparison from Run Model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from batteryml_web.agent.config_advisor import catalog
from batteryml_web.core.comparison_data import REFERENCE
from batteryml_web.core.config_task import TASK_RUL
from batteryml_web.ui.llm_state import (
    llm_credentials,
    llm_settings_fingerprint,
    llm_settings_summary,
    set_llm_connection_result,
)
from batteryml_web.ui.surfaces import PRIMARY_ROLE

_MODES = {"xgb": "XGBoost parameters", "method": "Method and configuration"}
_ARMS = {"default": "BatteryML default", "llm": "LLM", "random_search": "Random Search"}
_RESULT = "run_comparison_result"
_PREVIEW = "comparison_preview"


def _show_results(st: Any, result: dict) -> None:
    report = result["report"]
    rows = []
    for arm, label in _ARMS.items():
        item = report["arms"][arm]
        rows.append(
            {
                "Selection": label,
                "Preset": item["choice"],
                "MAE": round(item["mae_cycles"], 2),
                "Δ MAE": round(item["delta_mae_cycles"], 2),
                "RMSE": round(item["rmse_cycles"], 2),
                "MAPE (%)": round(item["mape_pct"], 2),
                "R²": round(item["r2"], 3) if item["r2"] is not None else None,
                "Acc@15 (%)": round(item["acc15_pct"], 2),
            }
        )
    st.markdown("**MATR primary test results**")
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        "MAE and RMSE are in cycles. Negative Δ MAE means lower error than the "
        "default. Acc@15 is the fraction within 15% of the reference lifetime."
    )
    st.caption(
        f"{report['padded_test_labels']} of 42 test cells use a fallback lifetime "
        "because the experiment ended before a measured capacity crossing. "
        "See comparison.json for the scores on observed crossings alone."
    )
    st.text("Random draws · " + ", ".join(report["draws"]))
    st.text(f"Requested model · {report['model']}")
    if report.get("returned_model"):
        st.text(f"Reported model · {report['returned_model']}")
    st.caption("LLM rationale · unverified")
    st.text(report["reason"])
    st.caption("Saved comparison · review the record before sharing")
    st.text(result["directory"])
    st.download_button(
        "Download comparison ZIP",
        data=result["archive"],
        file_name=Path(result["directory"]).name + ".zip",
        mime="application/zip",
        key="comparison_download",
    )


def render_comparison(
    st: Any,
    *,
    root: Path,
    project: Path | None,
    dataset: str,
    task: str,
    config_path: str | Path | None,
    device: str,
    seed: int,
    ready: bool,
) -> None:
    """A fresh selection and training run require an explicit, current approval."""
    previous = st.session_state.pop(_PREVIEW, None)
    with st.expander("Compare default, LLM and Random Search", expanded=False):
        if (
            dataset != "MATR"
            or task != TASK_RUL
            or not config_path
            or root / config_path != root / REFERENCE
            or device != "cpu"
        ):
            st.session_state.pop(_RESULT, None)
            st.caption(
                "Choose MATR → RUL prediction → xgb → matr_1.yaml and CPU "
                "to compare on the same primary test cells."
            )
            return

        st.caption(
            f"MATR total cycle life · 41 training cells · 42 test cells · CPU · seed {seed}. "
            "The baseline uses BatteryML's default XGBoost configuration."
        )
        left, right = st.columns(2)
        mode = left.selectbox(
            "Comparison scope",
            list(_MODES),
            format_func=_MODES.get,
            key="comparison_mode",
        )
        try:
            choices = catalog(root, dataset, task, mode)
        except (OSError, ValueError, yaml.YAMLError):
            st.session_state.pop(_RESULT, None)
            st.warning(
                "Check the registered MATR presets. The comparison menu is unavailable."
            )
            return
        if st.session_state.get("comparison_budget", 1) > len(choices):
            st.session_state.pop("comparison_budget", None)
        budget = right.number_input(
            "Random Search draws",
            min_value=1,
            max_value=len(choices),
            value=min(3, len(choices)),
            step=1,
            key="comparison_budget",
        )
        settings = llm_settings_summary()
        if settings["configured"]:
            st.text(f"LLM Assistant · {settings['model']}")
        st.caption(
            "One fresh request asks the assistant to choose a preset for low expected MAE. "
            "It receives only task and preset metadata. Training stays local."
        )
        if budget == 1:
            st.caption("One uniform random draw matches the LLM's single choice.")
        else:
            st.caption(
                f"Random Search draws {budget} distinct presets, then chooses the lowest "
                "five-fold MAE on training cells only. This gives it a larger search budget."
            )
        st.dataframe(
            [
                {
                    "Preset": name,
                    "Parameters": ", ".join(
                        f"{k}={v}" for k, v in item["model_spec"].items() if k != "name"
                    )
                    or "Library defaults",
                }
                for name, item in choices.items()
            ],
            hide_index=True,
            use_container_width=True,
        )
        issues = []
        if not project or not project.is_dir():
            issues.append("Create or load a project on Home.")
        if not ready:
            issues.append("Prepare MATR in Prepare Data.")
        if not settings["configured"]:
            issues.append("Connect an LLM in Settings.")
        if not 0 <= seed <= 2**31 - 1:
            issues.append("Choose a seed between 0 and 2147483647.")
        if issues:
            st.info(" ".join(issues))
        else:
            st.caption(
                "By clicking Run you authorize training from the displayed presets only "
                "and saving a new comparison in this project."
            )
        # Check the previous preview before accepting a click. In particular, a
        # YAML change between renders must not authorize a different menu.
        context = hashlib.sha256(
            json.dumps(
                [str(project), seed, mode, budget, llm_settings_fingerprint(), choices]
            ).encode()
        ).hexdigest()
        if previous != context or issues:
            st.session_state.pop(_RESULT, None)
        if not issues:
            st.session_state[_PREVIEW] = context
        if (
            st.button(
                "Run three-way comparison",
                type=PRIMARY_ROLE,
                key="comparison_run",
                disabled=bool(issues),
            )
            and not issues
        ):
            st.session_state.pop(_RESULT, None)
            if previous != context:
                st.warning(
                    "The settings changed. Check the updated choices and click Run again."
                )
                return
            from batteryml_web.agent.config_comparison import (
                ComparisonError,
                run_comparison,
            )

            progress = st.empty()
            try:
                with st.spinner("Running comparison…"):
                    result = run_comparison(
                        root=root,
                        project=project,
                        credentials=llm_credentials(),
                        seed=seed,
                        mode=mode,
                        budget=int(budget),
                        preview=choices,
                        progress=progress.text,
                    )
            except ComparisonError as exc:
                st.error(str(exc))
                return
            finally:
                progress.empty()
            set_llm_connection_result(True, "LLM request completed.")
            st.session_state[_RESULT] = result

        if _RESULT in st.session_state:
            _show_results(st, st.session_state[_RESULT])
