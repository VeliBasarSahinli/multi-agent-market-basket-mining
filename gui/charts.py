"""Charts used by the GUI (Altair, interactive) and by the PNG exports (matplotlib).

One fixed colour per algorithm everywhere (colour follows the entity, never its rank):
validated colour-blind safe palette (first three slots of the reference palette).
Bars are thin with rounded data ends, lines 2 px, markers >= 8 px; values are also shown
in tables next to the charts (some colours are below 3:1 contrast on white).
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

ALGO_ORDER = ["apriori", "eclat", "fpgrowth"]
ALGO_LABEL = {"apriori": "Apriori", "eclat": "Eclat", "fpgrowth": "FP-Growth"}
COLORS_LIGHT = {"apriori": "#257de0", "eclat": "#f47230", "fpgrowth": "#00b894"}
COLORS_DARK = {"apriori": "#338ced", "eclat": "#e76624", "fpgrowth": "#00a888"}
NEUTRAL = "#8a8a8a"


def _colors(dark: bool):
    c = COLORS_DARK if dark else COLORS_LIGHT
    return alt.Scale(domain=[ALGO_LABEL[a] for a in ALGO_ORDER], range=[c[a] for a in ALGO_ORDER])


def algo_bar(df: pd.DataFrame, value: str, title: str, fmt: str = ".3f", dark: bool = False) -> alt.Chart:
    """df: columns algorithm (key), <value>."""
    d = df.assign(Algorithm=df["algorithm"].map(ALGO_LABEL))
    base = alt.Chart(d, title=title)
    bars = base.mark_bar(size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Algorithm:N", sort=[ALGO_LABEL[a] for a in ALGO_ORDER], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{value}:Q", title=title),
        color=alt.Color("Algorithm:N", scale=_colors(dark), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Algorithm", alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    labels = base.mark_text(dy=-8).encode(
        x=alt.X("Algorithm:N", sort=[ALGO_LABEL[a] for a in ALGO_ORDER]), y=f"{value}:Q",
        text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=260)


def algo_lines(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, log_y: bool = False,
               dark: bool = False) -> alt.Chart:
    """df: columns algorithm, <x>, <y> (one row per point)."""
    d = df.assign(Algorithm=df["algorithm"].map(ALGO_LABEL))
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(d).encode(
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(format=".2~%")),      # x is always a fraction
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(tickCount=5), scale=alt.Scale(type="log") if log_y else alt.Scale()),
        color=alt.Color("Algorithm:N", scale=_colors(dark), legend=alt.Legend(orient="bottom", title=None)),
    )
    lines = base.mark_line(strokeWidth=2, strokeCap="round")
    points = base.mark_point(filled=True, size=70).encode(
        tooltip=["Algorithm", alt.Tooltip(f"{x}:Q"), alt.Tooltip(f"{y}:Q", format=".4f")]).add_params(hover)
    rule = alt.Chart(d).mark_rule(color=NEUTRAL, strokeWidth=1).encode(x=f"{x}:Q").transform_filter(hover)
    return (lines + points + rule).properties(height=300)


def single_bar(df: pd.DataFrame, cat: str, value: str, title: str, horizontal: bool = True,
               color: str = "#257de0", fmt: str = ",.0f", order: list[str] | None = None) -> alt.Chart:
    """One series (no legend): e.g. top countries, top products."""
    if horizontal:
        # one fixed 24 px band per bar (bars never overlap, every label is shown, long names not cut early)
        enc = dict(y=alt.Y(f"{cat}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
                   x=alt.X(f"{value}:Q", title=value))
        mark = dict(size=14, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color)
        height = alt.Step(24)
    else:
        enc = dict(x=alt.X(f"{cat}:O", title=None, sort=order, axis=alt.Axis(labelAngle=-30)), y=alt.Y(f"{value}:Q", title=value))
        mark = dict(size=14, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=color)
        height = 260
    return alt.Chart(df, title=title).mark_bar(**mark).encode(
        **enc, tooltip=[cat, alt.Tooltip(f"{value}:Q", format=fmt)]).properties(height=height)


def rule_scatter(rules: pd.DataFrame, dark: bool = False) -> alt.Chart:
    """Every rule as a dot: support x confidence, one hue from weak to strong for the lift."""
    ramp = ["#184f95", "#b7d3f6"] if dark else ["#b7d3f6", "#0d366b"]
    return alt.Chart(rules, title="Rules: support, confidence and lift").mark_circle(size=70, opacity=0.75).encode(
        x=alt.X("support:Q", axis=alt.Axis(format=".1%"), scale=alt.Scale(zero=False)),
        y=alt.Y("confidence:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
        color=alt.Color("lift:Q", scale=alt.Scale(range=ramp, type="log"), legend=alt.Legend(title="lift")),
        tooltip=[alt.Tooltip("antecedent_text:N", title="if a customer buys"),
                 alt.Tooltip("consequent_text:N", title="they also buy"),
                 alt.Tooltip("support:Q", format=".2%"), alt.Tooltip("confidence:Q", format=".1%"),
                 alt.Tooltip("lift:Q", format=".1f")]).properties(height=300)


def grouped_bars(df: pd.DataFrame, group: str, value: str, x_title: str, y_title: str, title: str,
                 dark: bool = False, fmt: str = ",.0f") -> alt.Chart:
    """The three algorithms side by side in every group (itemset length, with / without outliers, ...)."""
    d = df.assign(Algorithm=df["algorithm"].map(ALGO_LABEL))
    return alt.Chart(d, title=title).mark_bar(size=14, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f"{group}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Algorithm:N", sort=[ALGO_LABEL[a] for a in ALGO_ORDER]),
        y=alt.Y(f"{value}:Q", title=y_title),
        color=alt.Color("Algorithm:N", scale=_colors(dark), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Algorithm", group, alt.Tooltip(f"{value}:Q", format=fmt)]).properties(height=260)


# ------------------------------------------------------------------ matplotlib (PNG exports)
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    })
    return plt


def png_algo_bar(values: dict[str, float], ylabel: str, title: str, path: Path, fmt: str = "{:.3f}") -> Path:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    algos = [a for a in ALGO_ORDER if a in values]
    xs = range(len(algos))
    ax.bar(xs, [values[a] for a in algos], width=0.45, color=[COLORS_LIGHT[a] for a in algos])
    for x, a in zip(xs, algos):
        ax.annotate(fmt.format(values[a]), (x, values[a]), ha="center", va="bottom", xytext=(0, 3),
                    textcoords="offset points", fontsize=9, color="#333333")
    ax.set_xticks(list(xs), [ALGO_LABEL[a] for a in algos])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def png_algo_lines(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str, path: Path,
                   log_y: bool = False, err: str | None = None) -> Path:
    """df: columns algorithm, x, y (+ optional err for error bars)."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ends = {}
    for a in ALGO_ORDER:
        d = df[df["algorithm"] == a].sort_values(x)
        if d.empty:
            continue
        ax.plot(d[x], d[y], color=COLORS_LIGHT[a], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=ALGO_LABEL[a], solid_capstyle="round")
        if err and err in d:
            ax.fill_between(d[x], d[y] - d[err], d[y] + d[err], color=COLORS_LIGHT[a], alpha=0.1, linewidth=0)
        ends[a] = (d.iloc[-1][x], d.iloc[-1][y])
    if log_y:
        ax.set_yscale("log")
    # direct end labels only where they cannot collide (the legend always carries identity)
    lo, hi = ax.get_ylim()
    to_axes = (lambda v: (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))) if log_y else \
              (lambda v: (v - lo) / (hi - lo))
    pos = sorted((to_axes(v[1]), a) for a, v in ends.items())
    for i, (yy, a) in enumerate(pos):
        near = [abs(yy - other) < 0.07 for j, (other, _) in enumerate(pos) if j != i]
        if not any(near):
            ax.annotate(ALGO_LABEL[a], ends[a], xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#333333")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def png_grouped_bars(df: pd.DataFrame, group: str, value: str, xlabel: str, ylabel: str, title: str,
                     path: Path, log_y: bool = False) -> Path:
    """df: columns algorithm, <group> (categories on x), <value>."""
    plt = _mpl()
    groups = list(dict.fromkeys(df[group]))
    algos = [a for a in ALGO_ORDER if a in set(df["algorithm"])]
    width = 0.8 / max(1, len(algos))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for j, a in enumerate(algos):
        d = df[df["algorithm"] == a].set_index(group)
        xs = [i + (j - (len(algos) - 1) / 2) * width for i in range(len(groups))]
        ax.bar(xs, [d.loc[g, value] if g in d.index else 0 for g in groups], width=width * 0.9,
               color=COLORS_LIGHT[a], label=ALGO_LABEL[a])
    ax.set_xticks(range(len(groups)), [str(g) for g in groups])
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
