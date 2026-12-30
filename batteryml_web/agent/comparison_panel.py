"""Approve a matched-budget comparison across consecutive seeds from Run Model."""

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
_PAPER_RESULT = "paper_suite_result"
_PAPER_PREVIEW = "paper_suite_preview"


_METRICS = {
    "MAE": "mae_cycles",
    "Δ MAE": "delta_mae_cycles",
    "RMSE": "rmse_cycles",
    "MAPE (%)": "mape_pct",
    "R²": "r2",
    "Acc@15 (%)": "acc15_pct",
    "CV MAE": "cv_mae_cycles",
}


def _estimate(stats: dict, digits: int = 2) -> str:
    """Do not imply zero variability for one observation or undefined R²."""
    if stats["mean"] is None:
        return "—"

    def number(value):
        # Preserve small paired differences and distinguish tiny SDs from zero.
        fmt = ".2g" if value and round(value, digits) == 0 else f".{digits}f"
        return format(value, fmt)

    text = number(stats["mean"])
    if stats["std"] is not None:
        text += f" ± {number(stats['std'])}"
    return text


def _show_results(st: Any, result: dict) -> None:
    report = result["report"]
    seeds = report["seeds"]
    st.markdown("**MATR primary results**")
    if len(seeds) > 1:
        st.caption(
            f"Mean ± sample SD across {len(seeds)} seeds (denominator n − 1). "
            "Each run uses the same test cells. The spread describes variation "
            "across runs and does not measure uncertainty on new cells."
        )
    else:
        st.caption("One seed. Sample SD requires at least two seeds.")
    rows = [
        {
            "Selection": label,
            **{
                name: _estimate(report["summary"][arm][key], 3 if key == "r2" else 2)
                for name, key in _METRICS.items()
            },
        }
        for arm, label in _ARMS.items()
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        "CV MAE uses training cells only. All other scores use the fixed test cells. "
        "MAE and RMSE are in cycles. Negative Δ MAE means lower error than the "
        "default. Acc@15 is the percentage within 15% of the reference lifetime."
    )
    st.caption(
        f"{report['padded_test_labels']} of 42 test cells use a fallback lifetime "
        "because the experiment ended before a measured capacity crossing. "
        "The archive also reports scores on observed crossings alone."
    )
    paired = []
    for arm in ("default", "random_search"):
        stats = report["paired"]["llm_minus_" + arm]
        paired.append(
            {
                "Reference": _ARMS[arm],
                "LLM − reference MAE (cycles)": _estimate(stats),
                "LLM wins": stats["wins"],
                "Ties": stats["ties"],
                "LLM losses": stats["losses"],
            }
        )
    st.markdown("**Paired differences by seed**")
    st.dataframe(paired, hide_index=True, use_container_width=True)
    st.caption("An LLM win means lower test MAE than the reference for that seed.")
    st.markdown("**Selected presets and errors by seed**")
    details = []
    for run in report["runs"]:
        for arm, label in _ARMS.items():
            values = run["arms"][arm]
            details.append(
                {
                    "Seed": run["seed"],
                    "Selection": label,
                    "Preset": values["choice"],
                    **{
                        name: round(values[key], 3 if key == "r2" else 2)
                        if values[key] is not None
                        else None
                        for name, key in _METRICS.items()
                    },
                }
            )
    st.dataframe(details, hide_index=True, use_container_width=True)
    if st.session_state.get("comparison_inspect") not in seeds:
        st.session_state.pop("comparison_inspect", None)
    selected_seed = st.selectbox(
        "Inspect shortlist for seed", seeds, key="comparison_inspect"
    )
    run = next(item for item in report["runs"] if item["seed"] == selected_seed)
    st.text(f"Requested model · {report['model']}")
    if report.get("returned_model"):
        st.text(f"Reported model · {report['returned_model']}")
    candidates = []
    for name, mae in run["cv_mae_cycles"].items():
        row = {"Candidate": name, "Training CV MAE": round(mae, 4)}
        for arm, pool in (
            ("llm", run["recommendations"]),
            ("random_search", run["draws"]),
        ):
            selected = name == run["arms"][arm]["choice"]
            row[_ARMS[arm]] = (
                "Selected" if selected else "Eligible" if name in pool else "—"
            )
        candidates.append(row)
    st.dataframe(candidates, hide_index=True, use_container_width=True)
    st.caption(
        "Each strategy can only select from its own shortlist. A dash means the preset was outside that list."
    )
    st.caption("LLM rationales · unverified")
    for name, reason in run["recommendations"].items():
        st.text(name + (" · selected" if name == run["arms"]["llm"]["choice"] else ""))
        st.text(reason)
    st.caption("Saved comparison · review the record before sharing")
    st.text(result["directory"])
    st.download_button(
        "Download comparison ZIP",
        data=result["archive"],
        file_name=Path(result["directory"]).name + ".zip",
        mime="application/zip",
        key="comparison_download",
    )


def _preset_table(st: Any, choices: dict) -> None:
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


def _context(project: Path | None, *settings: Any) -> str:
    snapshot = [str(project), llm_settings_fingerprint(), *settings]
    return hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()


def _paper_results(st: Any, result: dict) -> None:
    report = result["report"]
    st.markdown("**Test MAE by search space and shortlist policy**")
    rows = []
    for mode, scope in (("xgb", "XGBoost"), ("method", "Cross-model")):
        for policy in ("fixed", "refresh"):
            case = report["cases"][f"{mode}_{policy}"]
            paired = case["paired"]["llm_minus_random_search"]
            rows.append(
                {
                    "Search space": scope,
                    "Shortlists": "Fixed" if policy == "fixed" else "Per seed",
                    **{
                        label: _estimate(case["summary"][arm]["mae_cycles"])
                        for arm, label in _ARMS.items()
                    },
                    "LLM − random": _estimate(paired),
                    "W / T / L": " / ".join(
                        str(paired[key]) for key in ("wins", "ties", "losses")
                    ),
                }
            )
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        "Cycles, mean ± sample SD over ten seeds. Negative differences favor the LLM. "
        "W / T / L counts LLM wins, ties and losses against Random Search by seed."
    )
    st.caption(
        "All four comparisons reuse the same 42 test cells. "
        f"{report['cases']['xgb_fixed']['padded_test_labels']} use a fallback lifetime. "
        "The SD measures variation across runs on this split."
    )
    st.image(result["figure_png"], use_container_width=True)
    st.caption(
        "Each dot represents a seed, in order from 0 to 9. Diamonds and error bars show "
        "the mean and one sample SD. Matching winners share predictions."
    )
    st.image(result["selection_png"], use_container_width=True)
    st.caption(
        "Each column counts uses across ten seeds. Reusing a fixed shortlist "
        "counts once per seed, even though the LLM was queried only once."
    )
    st.text(f"Requested model · {report['model']}")
    if report.get("returned_model"):
        st.text(f"Reported model · {report['returned_model']}")
    workbook, archive = st.columns(2)
    workbook.download_button(
        "Download tables (Excel)",
        data=result["workbook"],
        file_name="paper_tables.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="paper_suite_workbook",
    )
    archive.download_button(
        "Download paper suite ZIP",
        data=result["archive"],
        file_name=Path(result["directory"]).name + ".zip",
        mime="application/zip",
        key="paper_suite_download",
    )
    st.caption(
        "Tables, figures and run records · review model responses before sharing"
    )
    st.text(result["directory"])


def _paper_suite(
    st: Any,
    root: Path,
    project: Path | None,
    menus: dict,
    blocked: bool,
) -> None:
    """Keep the paper design independent of the configurable comparison below."""
    previous = st.session_state.pop(_PAPER_PREVIEW, None)
    st.markdown(
        "**Full paper suite · 10 seeds × 2 shortlist policies × 2 search spaces**"
    )
    if {k: len(v) for k, v in menus.items()} != {"xgb": 4, "method": 9}:
        st.session_state.pop(_PAPER_RESULT, None)
        st.warning(
            "Restore the MATR presets for the full suite. It requires four XGBoost "
            "choices and nine cross-model choices."
        )
        return
    st.caption(
        "Seeds 0–9 · 120 results · 22 LLM requests. The suite runs XGBoost and "
        "cross-model searches with fixed shortlists and with both shortlists refreshed "
        "per seed. Single comparison controls do not affect the suite."
    )
    st.caption(
        "The LLM and Random Search each propose three distinct presets. "
        "Both minimize MAE across the same five training folds. Only task and preset "
        "metadata go to the LLM. The ZIP includes tables, figures and run records."
    )
    with st.popover("Inspect both search spaces"):
        for mode, choices in menus.items():
            st.markdown(f"**{_MODES[mode]} · {len(choices)} presets**")
            _preset_table(st, choices)
    context = _context(project, menus)
    if blocked or previous != context:
        st.session_state.pop(_PAPER_RESULT, None)
    if not blocked:
        st.session_state[_PAPER_PREVIEW] = context
    if (
        st.button(
            "Run full paper suite",
            type=PRIMARY_ROLE,
            key="paper_suite_run",
            disabled=blocked,
        )
        and not blocked
    ):
        st.session_state.pop(_PAPER_RESULT, None)
        if previous != context:
            st.warning(
                "The settings changed. Check both search spaces and the LLM, then run again."
            )
            return
        from batteryml_web.agent.config_comparison import ComparisonError
        from batteryml_web.agent.paper_suite import run_paper_suite

        progress = st.empty()
        try:
            with st.spinner(
                "Running all four comparisons and preparing tables and figures…"
            ):
                result = run_paper_suite(
                    root=root,
                    project=project,
                    credentials=llm_credentials(),
                    preview=menus,
                    progress=progress.text,
                )
        except ComparisonError as exc:
            st.error(str(exc))
            return
        finally:
            progress.empty()
        set_llm_connection_result(True, "LLM requests completed.")
        st.session_state[_PAPER_RESULT] = result
    if _PAPER_RESULT in st.session_state:
        _paper_results(st, st.session_state[_PAPER_RESULT])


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
            st.session_state.pop(_PAPER_RESULT, None)
            st.session_state.pop(_PAPER_PREVIEW, None)
            st.caption(
                "Choose MATR → RUL prediction → xgb → matr_1.yaml and CPU "
                "to compare on the same primary test cells."
            )
            return

        st.caption(
            "MATR total cycle life · 41 training cells · 42 fixed test cells · CPU. "
            "The baseline uses BatteryML's default XGBoost configuration."
        )
        settings = llm_settings_summary()
        issues = []
        if not project or not project.is_dir():
            issues.append("Create or load a project on Home.")
        if not ready:
            issues.append("Prepare MATR in Prepare Data.")
        if not settings["configured"]:
            issues.append("Connect an LLM in Settings.")
        else:
            st.text(f"LLM Assistant · {settings['model']}")
        if issues:
            st.info(" ".join(issues))
        else:
            st.caption(
                "Each Run button authorizes training from its listed presets "
                "and saving a new comparison in this project."
            )
        menus = {}
        for scope in _MODES:
            try:
                menus[scope] = catalog(root, dataset, task, scope)
            except (OSError, ValueError, yaml.YAMLError):
                # A missing method preset need not block an XGBoost-only comparison.
                continue
        _paper_suite(st, root, project, menus, bool(issues))
        st.divider()
        st.markdown("**Single comparison · custom settings**")
        left, middle, right = st.columns([1.5, 1, 1])
        mode = left.selectbox(
            "Comparison scope",
            list(_MODES),
            format_func=_MODES.get,
            key="comparison_mode",
        )
        choices = menus.get(mode)
        if not choices:
            st.session_state.pop(_RESULT, None)
            st.warning(
                "Check the registered MATR presets. The comparison menu is unavailable."
            )
            return
        if st.session_state.get("comparison_budget", 1) > len(choices):
            st.session_state.pop("comparison_budget", None)
        budget = middle.number_input(
            "Candidates per strategy",
            min_value=1,
            max_value=len(choices),
            value=min(3, len(choices)),
            step=1,
            key="comparison_budget",
        )
        count = right.number_input(
            "Number of seeds",
            min_value=1,
            max_value=30,
            value=5,
            step=1,
            key="comparison_count",
            help="Consecutive seeds, starting at the Seed field above.",
        )
        seeds = list(range(seed, seed + int(count)))
        refresh = st.checkbox(
            "Refresh both shortlists per seed",
            value=False,
            key="comparison_refresh",
        )
        start = f"Seeds {seed}–{seeds[-1]}" if count > 1 else f"Seed {seed}"
        if count == 1:
            st.caption(
                f"{start} · 1 LLM request. Choose more seeds to measure variability."
            )
        elif refresh:
            st.caption(
                f"{start} · {count} LLM requests. Both strategies choose new lists for each seed. "
                "Variation includes changes in candidate selection, folds and model fitting."
            )
        else:
            st.caption(
                f"{start} · 1 LLM request. Keep both shortlists fixed. "
                "Only training folds and randomized model fitting vary across seeds."
            )
        st.caption(
            f"Each strategy selects {budget} of {len(choices)} presets without replacement. "
            "For each seed, both use the same five training folds and choose the lowest "
            "pooled out-of-fold MAE. The LLM receives only task and preset metadata."
        )
        if budget == len(choices):
            st.info(
                "Both shortlists cover the entire menu. They will select the same winner."
            )
        elif 2 * budget > len(choices):
            overlap = 2 * budget - len(choices)
            st.caption(
                f"The two lists must share at least {overlap} of {budget} candidates. "
                "The same winning preset gives identical predictions."
            )
        _preset_table(st, choices)
        if not 0 <= seed <= seeds[-1] <= 2**31 - 1:
            issues.append(
                "Choose a starting seed and count that keep every seed between 0 and 2147483647."
            )
            st.info(issues[-1])
        # A YAML change between renders must not authorize a different menu.
        context = _context(project, seeds, mode, budget, refresh, choices)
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
                        seeds=seeds,
                        refresh=refresh,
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
