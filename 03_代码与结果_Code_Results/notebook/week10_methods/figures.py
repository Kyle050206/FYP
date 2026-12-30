"""Produce the figures directly from aggregate CSVs. No person-level plotting."""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from .data import OUT
from .linear import DIRECT, DUAN, LAD, LADLOG, RAW

BLUE, TEAL, INK, GRID = "#587AA3", "#126D69", "#1C3446", "#DCE6EC"


def axes(width, height):
    fig = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.set_axisbelow(True)
    return fig, ax


def linear_figures(folder=OUT):
    linear = (
        pd.read_csv(folder / "linear_scores.csv").query("scheme=='original'").set_index("model")
    )
    contrast = pd.read_csv(folder / "matched_log_absolute.csv")
    ref = contrast.query("model=='CatBoost' and inputs=='F1-add' and fold==0").iloc[0]
    vals = [linear.loc[n, "mae_rm"] for n in [RAW, LAD, DUAN, DIRECT, LADLOG]] + [ref.mae_rm]
    labs = [
        "OLS · raw",
        "Median regression · raw",
        "OLS · log + Duan",
        "OLS · log",
        "Median regression · log",
        "CatBoost · log absolute",
    ]
    fig, ax = axes(8.9, 3.8)
    bars = ax.barh(np.arange(len(labs)), vals, height=0.62, color=[BLUE] * 5 + [TEAL])
    ax.set_yticks(np.arange(len(labs)), labs)
    ax.invert_yaxis()
    ax.xaxis.grid(color=GRID)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("Out-of-fold MAE (RM)  ·  lower is better", color=INK, labelpad=8)
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=10, color=INK)
    fig.savefig(folder / "linear_benchmarks.png", dpi=185)
    df = pd.read_csv(folder / "matched_by_decile.csv")
    fig, ax = axes(8.9, 4.0)
    x = df.actual_wage_decile.values
    for k, title, col, marker in [
        ("linear_mae_rm", "Linear median regression", BLUE, "o"),
        ("tree_mae_rm", "CatBoost", TEAL, "s"),
    ]:
        ax.plot(x, df[k], marker=marker, color=col, label=title, lw=2, ms=5)
        ax.annotate(
            f"{df[k].iloc[-1]:,.0f}",
            (10, df[k].iloc[-1]),
            xytext=(8, 1),
            textcoords="offset points",
            va="center",
            color=col,
            fontweight="bold",
        )
    ax.yaxis.grid(color=GRID)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xticks(x, [f"D{i}" for i in x])
    ax.set_xlim(0.8, 11.1)
    ax.set_ylim(0, 2900)
    ax.set_xlabel("Actual wage decile  ·  low to high", labelpad=8, color=INK)
    ax.set_ylabel("MAE (RM)", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(folder / "log_absolute_by_decile.png", dpi=185)


def ranking_figure(folder=OUT):
    df = pd.read_csv(folder / "certificate_effect.csv").sort_values("F1-add")
    fig, ax = axes(9.5, 5.3)
    y = np.arange(len(df))
    labels = [f"{r.model} · {'log' if r.scale == 'ln(G8)' else 'raw'}" for r in df.itertuples()]
    x = df["F0"].values
    z = df["F1-add"].values
    ax.hlines(y, np.minimum(x, z), np.maximum(x, z), color="#ABC0CC", lw=2.0)
    for values, color, lab, marker in [
        (x, BLUE, "F0 · nine inputs", "o"),
        (z, TEAL, "F1 · with certificate", "s"),
    ]:
        ax.scatter(values, y, label=lab, color=color, marker=marker, s=42, zorder=2)
    for pos, left, right in zip(y, z, x):
        for value, color, sign in [
            (left, TEAL, 1 if left > right else -1),
            (right, BLUE, -1 if left > right else 1),
        ]:
            ax.annotate(
                f"{value:.2f}",
                (value, pos),
                xytext=(sign * 8, 0),
                textcoords="offset points",
                ha="left" if sign == 1 else "right",
                va="center",
                color=color,
                fontsize=9,
            )
    ax.set_xlim(min(x.min(), z.min()) - 26, max(x.max(), z.max()) + 26)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.grid(color=GRID)
    ax.set_xlabel(
        "Out-of-fold MAE (RM) at Week 6 settings  ·  lower is better", color=INK, labelpad=8
    )
    ax.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.savefig(folder / "certificate_ranking.png", dpi=185)


if __name__ == "__main__":
    linear_figures()
    ranking_figure()
