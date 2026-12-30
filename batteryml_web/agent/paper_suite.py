"""Fixed, matched-budget MATR study with one paper export per click."""

from __future__ import annotations

from pathlib import Path

from .config_comparison import ComparisonError, _execute

_SETTINGS = {
    "xgb_fixed": ("xgb", False),
    "xgb_refresh": ("xgb", True),
    "method_fixed": ("method", False),
    "method_refresh": ("method", True),
}


def _notes(info):
    padded = info["primary"]["padded"]
    return f"""# MATR cycle life prediction

## Methods

BatteryML used early discharge capacity features through source cycle 100 to predict
total cycle life. The primary cell split comprised 41 training and 42 test cells.
The reference retained the BatteryML default XGBoost configuration. The LLM and
uniform random search each proposed three distinct configurations from the same
menu of four XGBoost presets or nine cross-model presets. The LLM received task
and configuration metadata without cell records, labels or evaluation scores.
The requested and reported model IDs are recorded in `suite.json`. The temperature
was 0.2. The LLM and random search had equal candidate counts. Their computational
costs can differ.

For each menu, one experiment reused both shortlists across ten seeds. A second
experiment refreshed both shortlists for each seed. The 22 requests preceded all
training. Seeds 0–9 controlled fold assignments, estimators with a random state
and random search. The first seed generated each fixed random shortlist. The
provider controlled text sampling, so fresh requests could return identical lists.

All strategies used the same five shuffled training folds for each seed. We fitted
feature and log-lifetime transformations on the training portion of each fold.
Each strategy minimized mean absolute error (MAE) across 41 out-of-fold predictions
in cycles, breaking ties in preset catalog order. We locked all selections before
refitting on the full training set and evaluating the same 42 test cells. Shared
presets reused the same predictions within a seed. Reported means and sample
standard deviations (SDs, denominator 9) summarize variation across ten runs on
this split. The 120 strategy results share test cells and fits.

## Figure legends

**Figure 1 | Test error and paired differences in MATR cycle life prediction.**
**a**, Test MAE for the fixed default, LLM-guided search and random search.
**b**, Within-seed difference between LLM and random search MAE. Negative values
favor LLM selection. Dots represent seeds 0–9 from left to right within each
series. Diamonds and error bars show the mean and one sample SD across seeds.
Both panels use the same 42 test cells for each seed.

**Figure 2 | Preset inclusion and selection by search strategy.**
**a**, Number of seeds for which each preset appeared in a three-candidate shortlist.
**b**, Number for which it won training-only five-fold cross-validation.
L and R denote LLM and random search. A dash indicates a preset outside the
search space. A fixed shortlist contributes once per seed, so ten inclusions
can reflect a single request.

## Tables and interpretation

Table 1 compares MAE in cycles and paired differences. Table 2 reports additional
test metrics. Negative paired differences indicate lower LLM error. A tie counts
when the two errors are identical before rounding. The error bars quantify
run-to-run variation on this split. They do not establish uncertainty for new
test populations or a significant difference between strategies. The XGBoost
lists must share at least two presets. Cross-model improvements over the default
can also reflect a change in model family.

BatteryML assigned the cycle after the final recorded cycle to {info["train"]["padded"]}
training cells and {padded} test cells without an observed threshold crossing.
The observed-only sensitivity analysis scores the same fits on the remaining
{42 - padded} test cells and retains all training labels. Conditioning on a measured
crossing can favor short-lived cells.

## Files

- `tables/` contains the two tables as CSV and LaTeX plus an editable Excel workbook.
- `figures/` contains SVG, PDF and 600 dpi PNG versions of both figures.
- `source_data/` contains the numerical data, paired contrasts and candidate records.
- Each case folder contains the plan, split, summary and seed-level evidence.
  Fixed shortlists repeat one recommendation record in each seed folder.
- `suite.json` records the design, model identity and results. `sha256.json`
  lists checksums of all other ZIP members.

Inspect the assistant replies and cell-level files before sharing this archive.
Use the manuscript tables and figures for publication after checking the model,
study design, data provenance and endpoint definitions.
"""


def _publish(out, cases, info, progress):
    from .paper_figures import render_figures
    from .paper_tables import render_tables

    first = cases["xgb_fixed"]
    report = {
        "run_id": out.path.name,
        "model": first["model"],
        "returned_model": first["returned_model"],
        "seeds": first["seeds"],
        "budget": first["budget"],
        "llm_requests": sum(c["llm_requests"] for c in cases.values()),
        "split": info,
        "cases": cases,
    }
    progress("Writing manuscript tables and source data")
    tables = render_tables(cases)
    progress("Rendering error and configuration selection figures")
    figures = render_figures(cases)
    folders = {k: out.subdir(k) for k in ("tables", "figures", "source_data")}
    for group in (tables, figures):
        for path, blob in group.items():
            folder, name = path.split("/")
            folders[folder].save(name, blob)
    out.save("methods_and_captions.md", _notes(info))
    out.save("suite.json", report)
    return {
        "report": report,
        "figure_png": figures["figures/figure_1.png"],
        "selection_png": figures["figures/figure_2.png"],
        "workbook": tables["tables/paper_tables.xlsx"],
    }


def run_paper_suite(
    *,
    root: Path,
    project: Path,
    credentials: dict,
    preview=None,
    progress=lambda _: None,
):
    """Run the entire design using only the caller's current LLM connection."""
    # Detect missing requirements before asking the provider for 22 shortlists.
    try:
        from . import paper_figures, paper_tables  # noqa: F401
    except ImportError:
        raise ComparisonError(
            "Install the project's matplotlib and openpyxl requirements before running the paper suite."
        ) from None
    return _execute(
        root=root,
        project=project,
        credentials=credentials,
        settings=_SETTINGS,
        previews=preview,
        seeds=range(10),
        seed=None,
        budget=3,
        progress=progress,
        publish=_publish,
    )
