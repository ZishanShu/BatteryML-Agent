"""Editable manuscript figures for the four MATR selection experiments."""

from __future__ import annotations

import threading

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from batteryml_web.viz.render import render_to_bytes

# Keep style overrides local, including when multiple sessions request exports.
_RENDER_LOCK = threading.Lock()
_CASES = ("xgb_fixed", "xgb_refresh", "method_fixed", "method_refresh")
_ARMS = ("default", "llm", "random_search")
_LABELS = ("Default", "LLM", "Random search")
_COLORS = ("#566572", "#006FA6", "#BF5000")
_INK, _GRID = "#172A36", "#D9E0E5"
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "text.color": _INK,
    "axes.labelcolor": _INK,
    "axes.edgecolor": _INK,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": False,
    "axes.linewidth": 0.6,
    "xtick.color": _INK,
    "ytick.color": _INK,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "text.usetex": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.bbox": None,
}


def _panel(fig, x, y, letter, title):
    fig.text(x, y, letter, weight="bold", fontsize=10, va="center")
    fig.text(x + 0.032, y, title, weight="bold", fontsize=8, va="center")


def _points(ax, at, values, summary, color, width):
    """Seeds run left to right. Reserve a separate position for mean ± SD."""
    pos = at + np.linspace(-0.45, 0.15, len(values)) * width
    ax.plot(
        pos,
        values,
        "o",
        ms=1.95 if width < 0.5 else 3,
        color=color,
        alpha=0.68,
        markeredgewidth=0,
    )
    ax.errorbar(
        at + 0.38 * width,
        summary["mean"],
        yerr=summary["std"],
        fmt="D",
        color=color,
        markersize=3.4,
        markeredgewidth=0.7,
        elinewidth=0.9,
        capsize=2,
        zorder=3,
    )


def _performance(reports):
    fig = Figure(figsize=(180 / 25.4, 120 / 25.4))
    top = fig.add_axes([0.105, 0.56, 0.875, 0.335])
    bottom = fig.add_axes([0.105, 0.12, 0.875, 0.285])
    _panel(fig, 0.025, 0.952, "a", "Test error by strategy")
    handles = [
        Line2D([], [], marker="o", color=_INK, ms=2, ls="none", label="Seed"),
        Line2D([], [], marker="D", color=_INK, ms=3.5, ls="none", label="Mean ± SD"),
    ] + [
        Line2D([], [], color=color, lw=2.5, label=label)
        for color, label in zip(_COLORS, _LABELS, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.985, 0.952),
        ncol=5,
        frameon=False,
        handlelength=0.8,
        handletextpad=0.5,
        columnspacing=1.9,
    )
    _panel(fig, 0.025, 0.478, "b", "Paired error difference")
    fig.text(
        0.98,
        0.478,
        "LLM − random search    ·    Negative values favor the LLM",
        ha="right",
        va="center",
        fontsize=7,
    )
    for i, case in enumerate(reports):
        errors = np.array(
            [[r["arms"][a]["mae_cycles"] for r in case["runs"]] for a in _ARMS]
        )
        for j, (scores, color) in enumerate(zip(errors, _COLORS, strict=True)):
            summary = case["summary"][_ARMS[j]]["mae_cycles"]
            _points(top, i + (j - 1) * 0.306, scores, summary, color, 0.285)
        paired = case["paired"]["llm_minus_random_search"]
        _points(bottom, i, errors[1] - errors[2], paired, _INK, 0.76)

    top.set_ylabel("MAE (cycles)")
    bottom.set_ylabel("Δ MAE (cycles)")
    bottom.axhline(0, ls=(0, (4, 3)), lw=0.8, color=_INK, zorder=1.6)
    for ax in (top, bottom):
        ax.set_xlim(-0.5, 3.5)
        ax.margins(y=0.085)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, linewidth=0.45)
        ax.axvline(1.5, color="#ADBBC4", linewidth=0.7, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(4), ("Fixed", "Refreshed") * 2)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", width=0.6, length=2.5)
    for i, label in enumerate(("XGBoost", "Cross-model")):
        bottom.text(
            2 * i + 0.5,
            -0.29,
            label,
            transform=bottom.get_xaxis_transform(),
            weight="bold",
            ha="center",
            va="center",
        )
    return fig


def _selection(reports):
    """Each column counts seeds, including reuse of a fixed shortlist."""
    keys = list(dict.fromkeys(key for case in reports for key in case["catalog"]))
    n = len(reports[0]["runs"])
    fig = Figure(figsize=(180 / 25.4, 96 / 25.4))
    panels = (("a", "Included in shortlist"), ("b", "Selected by five-fold CV"))
    for j, (letter, title) in enumerate(panels):
        left = 0.185 + j * 0.415
        _panel(fig, left, 0.935, letter, title)
        ax = fig.add_axes([left, 0.125, 0.385, 0.622])
        values = np.full((len(keys), 8), np.nan)
        for i, case in enumerate(reports):
            for t, arm in enumerate(("llm", "random_search")):
                for row, key in enumerate(keys):
                    if key not in case["catalog"]:
                        continue
                    if j:
                        count = case["choice_counts"][arm].get(key, 0)
                    else:
                        field = "recommendations" if arm == "llm" else "draws"
                        count = sum(key in r[field] for r in case["runs"])
                    values[row, 2 * i + t] = count
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "counts", ["#EFF4F6", "#85BCD0", "#00547A"]
        )
        ax.pcolormesh(
            np.arange(9) - 0.5,
            np.arange(len(keys) + 1) - 0.5,
            values,
            vmin=0,
            vmax=n,
            cmap=cmap,
        )
        ax.invert_yaxis()
        for (row, col), value in np.ndenumerate(values):
            ax.text(
                col,
                row,
                "–" if np.isnan(value) else str(int(value)),
                color="#899AA5"
                if np.isnan(value)
                else ("white" if value >= 0.75 * n else _INK),
                ha="center",
                va="center",
                fontsize=7.5,
            )
        ax.set_xticks(range(8), ("L", "R") * 4)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(keys)), keys if not j else [""] * len(keys))
        ax.tick_params(length=0, pad=3)
        ax.spines[:].set_visible(False)
        for x in range(1, 8):
            ax.axvline(x - 0.5, color="white", lw=2 if x % 2 == 0 else 0.6)
        for y in range(1, len(keys)):
            ax.axhline(y - 0.5, color="white", lw=0.6)
        for i, scope in enumerate(("XGBoost", "Cross-model")):
            ax.text(
                0.25 + 0.5 * i,
                1.20,
                scope,
                transform=ax.transAxes,
                ha="center",
                va="center",
                weight="bold",
                fontsize=7,
            )
        for i, label in enumerate(("Fixed", "Refreshed") * 2):
            ax.text(
                0.125 + 0.25 * i,
                1.113,
                label,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=6.5,
            )
    fig.text(
        0.5,
        0.05,
        f"Counts across {n} seeds      L = LLM      R = Random search      – = Outside search space",
        va="center",
        ha="center",
        fontsize=7,
    )
    return fig


def render_figures(cases: dict) -> dict[str, bytes]:
    """Render from exact per-seed results without opening a GUI or using pyplot."""
    reports = [cases[key] for key in _CASES]
    files = {}
    with _RENDER_LOCK, mpl.rc_context(_STYLE):
        for index, plot in enumerate((_performance, _selection), 1):
            figure = plot(reports)
            try:
                for ext in ("png", "svg", "pdf"):
                    files[f"figures/figure_{index}.{ext}"] = render_to_bytes(
                        figure, fmt=ext, dpi=600
                    )
            finally:
                figure.clear()
    return files
