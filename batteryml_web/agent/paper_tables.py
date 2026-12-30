"""Manuscript tables and unrounded source data from completed MATR comparisons."""

from __future__ import annotations

import csv
import io
import re
import textwrap

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .config_comparison import _stats

_ARMS = {"default": "Default", "llm": "LLM", "random_search": "Random search"}
_METRICS = {
    "MAE": "mae_cycles",
    "RMSE": "rmse_cycles",
    "MAPE (%)": "mape_pct",
    "R²": "r2",
    "Acc@15 (%)": "acc15_pct",
}


def _estimate(stats, digits=2):
    if stats["mean"] is None:
        return "—"

    def number(x):
        if x and not round(x, digits):
            return f"{x:.2g}"
        return f"{x:.{digits}f}"

    result = number(stats["mean"])
    if stats["std"] is not None:
        result += " ± " + number(stats["std"])
    return result.replace("-", "−")


def _manuscript(cases):
    first = next(iter(cases.values()))
    n = first["runs"][0]["arms"]["default"]["n"]
    padded = first["padded_test_labels"]
    common = (
        f"Values are means ± sample SD across {len(first['seeds'])} seeds on the same "
        f"{n} test cells. For {padded} cells with no observed threshold crossing, "
        "the lifetime label is the last recorded cycle plus one. "
        "The SD describes variation across runs on this split."
    )
    main, detail = [], []
    for report in cases.values():
        label = {
            "Search": "XGBoost" if report["scope"] == "xgb" else "Cross-model",
            "Lists": "Refreshed" if report["refresh"] else "Fixed",
        }
        summary = report["summary"]
        paired = report["paired"]["llm_minus_random_search"]
        main.append(
            {
                **label,
                **{
                    name: _estimate(summary[k]["mae_cycles"])
                    for k, name in _ARMS.items()
                },
                "Δ MAE": _estimate(paired),
                "W/T/L": f"{paired['wins']}W {paired['ties']}T {paired['losses']}L",
            }
        )
        for arm, name in _ARMS.items():
            detail.append(
                {
                    **label,
                    "Strategy": name,
                    **{
                        title: _estimate(
                            summary[arm][metric], 3 if metric == "r2" else 2
                        )
                        for title, metric in _METRICS.items()
                    },
                }
            )
    return {
        "table_1": (
            "Mean absolute error in MATR cycle life prediction (cycles)",
            main,
            [
                common,
                (
                    "Default uses the BatteryML XGBoost preset. LLM and random search each select one of "
                    f"{first['budget']} candidates using five-fold cross-validation on training cells. "
                    "Both lists are fixed across seeds or refreshed for each seed."
                ),
                (
                    "Δ MAE is the paired LLM error minus the random search error. "
                    "W/T/L counts seeds with lower, equal or higher LLM error, respectively."
                ),
            ],
        ),
        "table_2": (
            "MATR test performance by search space and shortlist policy",
            detail,
            [
                common,
                (
                    "MAE and RMSE are mean absolute and root mean squared errors in cycles. "
                    "MAPE is mean absolute percentage error. R² is the coefficient of determination. "
                    "Acc@15 is the percentage of predictions within 15% of the lifetime label."
                ),
            ],
        ),
    }


def _flatten(summary):
    return {
        f"{metric}_{stat}": value
        for metric, values in summary.items()
        for stat, value in values.items()
    }


def _reason(text):
    # Keep the original response in the JSON record. Spreadsheet copies must
    # remain plain text even for formula-like strings and invalid XML controls.
    text = re.sub(r"[\x00-\x1f\ufeff\ufffe\uffff]", " ", text).strip()
    return (
        "'" + text
        if text.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
        else text
    )


def _sources(cases):
    data = {
        key: []
        for key in (
            "metrics",
            "summary",
            "paired_by_seed",
            "paired_summary",
            "preset_counts",
            "shortlists",
            "observed_only_metrics",
            "observed_only_summary",
        )
    }
    for case, report in cases.items():
        meta = {"case": case, "n_seeds": len(report["seeds"])}
        for contrast, result in report["paired"].items():
            data["paired_summary"].append({**meta, "contrast": contrast, **result})
        for arm, summary in report["summary"].items():
            group = {**meta, "arm": arm}
            data["summary"].append({**group, **_flatten(summary)})
            pool = {"llm": "recommendations", "random_search": "draws"}.get(arm)
            for preset in report["catalog"]:
                count = report["choice_counts"][arm].get(preset, 0)
                data["preset_counts"].append(
                    {
                        **group,
                        "preset": preset,
                        "shortlisted_count": sum(
                            preset in r[pool] for r in report["runs"]
                        )
                        if pool
                        else None,
                        "selected_count": count,
                        "selected_pct": 100 * count / meta["n_seeds"],
                    }
                )
            scores = [run["arms"][arm]["observed_only"] for run in report["runs"]]
            # No observed crossing means that the sensitivity scores are undefined.
            observed = {
                k: _stats([row[k] for row in scores])
                for k in (scores[0] or {})
                if k != "n"
            }
            data["observed_only_summary"].append(
                {**group, "n": scores[0]["n"] if scores[0] else 0, **_flatten(observed)}
            )

        for run in report["runs"]:
            key = {"case": case, "seed": run["seed"]}
            arms = run["arms"]
            paired = {
                f"{arm}_mae_cycles": row["mae_cycles"] for arm, row in arms.items()
            }
            data["paired_by_seed"].append(
                {
                    **key,
                    **paired,
                    "llm_minus_default": paired["llm_mae_cycles"]
                    - paired["default_mae_cycles"],
                    "llm_minus_random_search": paired["llm_mae_cycles"]
                    - paired["random_search_mae_cycles"],
                    "shared_candidates": len(
                        set(run["draws"]).intersection(run["recommendations"])
                    ),
                }
            )
            for arm, row in arms.items():
                info = {**key, "arm": arm, "choice": row["choice"]}
                data["metrics"].append(
                    {
                        **info,
                        **{
                            k: v
                            for k, v in row.items()
                            if k not in {"choice", "parameters", "observed_only"}
                        },
                    }
                )
                data["observed_only_metrics"].append(
                    {**info, **(row["observed_only"] or {"n": 0})}
                )
            for arm, candidates in [
                ("llm", run["recommendations"]),
                ("random_search", run["draws"]),
            ]:
                for name in candidates:
                    data["shortlists"].append(
                        {
                            **key,
                            "shortlist_source_seed": run["shortlist_source_seed"],
                            "arm": arm,
                            "preset": name,
                            "cv_mae_cycles": run["cv_mae_cycles"][name],
                            "selected": name == arms[arm]["choice"],
                            "reason": _reason(candidates[name]) if arm == "llm" else "",
                        }
                    )
    return data


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _latex(title, rows, notes):
    # The table contains only fixed labels and formatted estimates. Free text
    # from the LLM never enters the LaTeX fragment.
    columns = list(rows[0])
    alignment = "".join(
        "l" if c in {"Search", "Lists", "Strategy"} else "c" for c in columns
    )
    symbols = str.maketrans(
        {
            "±": r"$\pm$",
            "Δ": r"$\Delta$",
            "−": r"$-$",
            "²": r"$^2$",
            "—": "---",
            "%": r"\%",
        }
    )
    lines = [
        r"% Include \usepackage{graphicx} in the preamble.",
        r"\begin{table*}[htbp]",
        r"\centering\small",
        r"\caption{" + title.translate(symbols) + "}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.2}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}" + alignment + r"@{}}\hline",
        " & ".join(columns).translate(symbols) + r" \\ \hline",
    ]
    for i, row in enumerate(rows):
        if "Strategy" in row and i:
            if row["Strategy"] == _ARMS["default"]:
                lines.append(r"\noalign{\smallskip}")
            else:
                row = {**row, "Search": "", "Lists": ""}
        lines.append(" & ".join(row.values()).translate(symbols) + r" \\")
    lines.extend(
        [
            r"\hline\end{tabular}}\par\smallskip",
            r"\begin{minipage}{\linewidth}\footnotesize",
            " ".join(notes).translate(symbols),
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    return ("\n".join(lines) + "\n").encode()


def _workbook(tables, sources):
    book = Workbook()
    book.remove(book.active)
    for name, (title, rows, notes) in {
        **tables,
        **{k: (None, v, []) for k, v in sources.items()},
    }.items():
        ws = book.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 1 if title else 0
        ws.sheet_properties.tabColor = "09786F" if title else "4B6885"
        columns = list(rows[0])
        if title:
            ws.append([title])
            ws.merge_cells(
                start_row=1, start_column=1, end_row=1, end_column=len(columns)
            )
            ws["A1"].font = Font(name="Calibri", size=15, bold=True, color="15364C")
            ws.row_dimensions[1].height = 32
        ws.append(columns)
        header = ws.max_row
        ws.freeze_panes = f"B{header + 1}"
        for cell in ws[header]:
            cell.fill = PatternFill("solid", fgColor="15364C")
            cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
            cell.alignment = Alignment(vertical="center")
        ws.row_dimensions[header].height = 24
        for index, col in enumerate(columns, 1):
            width = (
                64
                if col == "reason"
                else max(len(col), *(len(str(row[col])) for row in rows))
            )
            ws.column_dimensions[get_column_letter(index)].width = min(
                max(width + 4, 15), 68
            )
        for i, row in enumerate(rows):
            ws.append([row[col] for col in columns])
            height = 22 if title else 18
            if row.get("reason"):
                # Allow room for both narrow English and wider CJK glyphs.
                height = max(height, 16 * len(textwrap.wrap(row["reason"], 32)))
            ws.row_dimensions[ws.max_row].height = height
            for cell in ws[ws.max_row]:
                if i % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EFF6F7")
                if isinstance(cell.value, float):
                    cell.number_format = (
                        "0.0000"
                        if not cell.value or abs(cell.value) >= 1e-4
                        else "0.00E+00"
                    )
                if title or columns[cell.column - 1] == "reason":
                    cell.alignment = Alignment(
                        vertical="center",
                        wrap_text=True,
                        horizontal="left"
                        if columns[cell.column - 1]
                        in ("Search", "Lists", "Strategy", "reason")
                        else "right",
                    )
        if not title:
            ws.auto_filter.ref = ws.dimensions
        for note in notes:
            ws.append([note])
            end = ws.max_row
            ws.merge_cells(
                start_row=end, start_column=1, end_row=end, end_column=len(columns)
            )
            ws.cell(end, 1).alignment = Alignment(wrap_text=True, vertical="center")
            ws.cell(end, 1).font = Font(name="Calibri", size=10, color="39556A")
            ws.row_dimensions[end].height = 42
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def render_tables(cases: dict) -> dict[str, bytes]:
    """Return manuscript tables, their editable workbook and per-seed data."""
    tables = _manuscript(cases)
    sources = _sources(cases)
    files = {f"source_data/{name}.csv": _csv(rows) for name, rows in sources.items()}
    for name, (title, rows, notes) in tables.items():
        files[f"tables/{name}.csv"] = _csv(rows)
        files[f"tables/{name}.tex"] = _latex(title, rows, notes)
    files["tables/paper_tables.xlsx"] = _workbook(tables, sources)
    return files
