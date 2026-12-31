"""
Charts for the session report.

The generated .qmd file calls draw() with a chart ID. The language model can only
choose among the IDs returned by chart_ids(); it never writes plotting code.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from report_facts import LABELS

# The session is the accent colour; the baseline is deliberately a quiet gray
BASE_COLOR = "#8a8984"
SESSION_COLOR = "#2a78d6"
IDEAL_COLOR = "#1baf7a"
PERIODS = ["Previous 30 days", "This session"]

# Charts are shrunk to fit a slide, so draw their text large
plt.rcParams.update({"font.size": 13})


# What the model is told about the charts
CHART_HELP = (
    "distribution:<metric> (box plot), in_range, path_vs_face (direction), "
    "dispersion (carry vs side)"
)


def chart_ids(metrics: list[str]) -> list[str]:
    """Every valid chart ID."""
    return [f"distribution:{m}" for m in metrics] + ["in_range", "path_vs_face", "dispersion"]


def _axis_label(metric: str) -> str:
    name, unit, words = LABELS[metric]
    label = name[0].upper() + name[1:]
    if unit:
        label += f" ({unit.strip()})"
    if words:
        label += f"\n+ {words[0]} / − {words[1]}"
    return label


def _tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e6e5e0", linewidth=0.8)


def _boxes(ax, session: pd.DataFrame, baseline: pd.DataFrame, metric: str, ideal: dict) -> None:
    if metric in ideal:
        ax.axhspan(*ideal[metric], color=IDEAL_COLOR, alpha=0.14, linewidth=0, label="Ideal range")
    boxes = ax.boxplot(
        [baseline[metric].dropna(), session[metric].dropna()],
        tick_labels=PERIODS, widths=0.5, patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3},
    )
    for patch, color in zip(boxes["boxes"], [BASE_COLOR, SESSION_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    _tidy(ax)
    ax.grid(axis="x", visible=False)


def distribution(session, baseline, metric: str, ideal: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    _boxes(ax, session, baseline, metric, ideal)
    ax.set_ylabel(_axis_label(metric))
    if metric in ideal:
        ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


def distribution_grid(session, baseline, metrics: list[str], ideal: dict) -> None:
    """Box plots for every metric on one wide slide (used in the appendix)."""
    rows = -(-len(metrics) // 4)
    fig, axes = plt.subplots(rows, 4, figsize=(14, 2.3 * rows), squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        _boxes(ax, session, baseline, metric, ideal)
        ax.set_title(LABELS[metric][0].capitalize(), fontsize=13)
        ax.set_xticks([1, 2], ["Previous", "Session"], fontsize=11)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    fig.legend(
        handles=[Patch(color=IDEAL_COLOR, alpha=0.14, label="Ideal range")],
        loc="lower right", frameon=False,
    )
    fig.tight_layout()
    plt.show()


def in_range(session, baseline, ideal: dict) -> None:
    metrics = list(ideal)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(metrics) + 1.2))
    for offset, frame, color, label in (
        (-0.2, baseline, BASE_COLOR, PERIODS[0]),
        (0.2, session, SESSION_COLOR, PERIODS[1]),
    ):
        shares = [frame[m].dropna().between(*ideal[m]).mean() * 100 for m in metrics]
        bars = ax.barh([i + offset for i in range(len(metrics))], shares, height=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=11)
    ax.set_yticks(range(len(metrics)), [LABELS[m][0] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Shots in ideal range (%)")
    _tidy(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    fig.tight_layout()
    plt.show()


def _scatter(session, baseline, x: str, y: str):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(baseline[x], baseline[y], s=14, color=BASE_COLOR, alpha=0.35, linewidth=0, label=PERIODS[0])
    ax.scatter(session[x], session[y], s=34, color=SESSION_COLOR, marker="D",
               edgecolor="white", linewidth=0.6, label=PERIODS[1])
    ax.set_xlabel(_axis_label(x))
    ax.set_ylabel(_axis_label(y))
    _tidy(ax)
    return fig, ax


def _finish(fig, ax) -> None:
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    fig.tight_layout()
    plt.show()


def path_vs_face(session, baseline, ideal: dict) -> None:
    fig, ax = _scatter(session, baseline, "club_path", "ftp")
    (x0, x1), (y0, y1) = ideal["club_path"], ideal["ftp"]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=IDEAL_COLOR, alpha=0.18,
                           linewidth=0, label="Both ideal"))
    _finish(fig, ax)


def dispersion(session, baseline, ideal: dict) -> None:
    fig, ax = _scatter(session, baseline, "side_distance", "carry_distance")
    ax.axvspan(*ideal["side_distance"], color=IDEAL_COLOR, alpha=0.14, linewidth=0, label="Ideal side distance")
    _finish(fig, ax)


def draw(chart_id: str, session, baseline, ideal: dict) -> None:
    """Draw the chart named by an ID from chart_ids()."""
    if chart_id.startswith("distribution:"):
        distribution(session, baseline, chart_id.split(":", 1)[1], ideal)
        return
    charts = {"in_range": in_range, "path_vs_face": path_vs_face, "dispersion": dispersion}
    charts[chart_id](session, baseline, ideal)
