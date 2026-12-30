"""Render study figures from aggregate CSVs only, using the chosen arm for diagnostic panels."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from .controls import read
from .protocol import BOOST, OUT

INK = "#193349"
TEAL = "#076E69"
ORANGE = "#AD4E24"
GRAY = "#526A79"
BLUE = "#3C69A0"
GRID = "#DDE6EB"
LIGHT = "#97ACBB"


def pretty(arm):
    if arm not in BOOST:
        return arm
    f, s, l = arm.split("_")
    return (
        f
        + "   /   "
        + ("log" if s == "log" else "raw")
        + "  "
        + ("absolute" if l == "L1" else "squared")
    )


def label(block):
    return {
        "Occupation_Group": "Occupation",
        "Industry_Section": "Industry",
        "Ethnic_Group": "Ethnic group",
        "Marital_Status": "Marital status",
        "Education + certificate": "Education together",
        "Strata": "Residence",
    }.get(block, block)


def init():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
        }
    )


def finish(fig, stem, foot):
    fig.text(0.02, 0.025, foot, color=GRAY, fontsize=9.5)
    fig.savefig(OUT / (stem + ".png"), bbox_inches="tight", dpi=210, pad_inches=0.13)
    plt.close(fig)


def overview(arm):
    t = read("outer_scores")
    table = t[t.arm.isin(BOOST)].sort_values("mae_rm")
    a = read("paired_by_fold").query("arm in @BOOST")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.4, 6.0), gridspec_kw={"width_ratios": [1, 1.2]}
    )
    fig.subplots_adjust(left=0.265, right=0.97, wspace=0.19, bottom=0.18, top=0.86)
    y = np.arange(len(table))
    for ax in (left, right):
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", color=GRID, alpha=0.6)
        ax.set_yticks(y)
    left.set_yticklabels([pretty(x) for x in table.arm])
    right.set_yticklabels([])
    left.set_title("Pooled outer MAE", loc="left", pad=14)
    right.set_title("Difference in each of the five folds", loc="left", pad=14)
    left.set_xlabel("RM", labelpad=5)
    right.set_xlabel("Alternative minus chosen method (RM)", labelpad=5)
    left.set_xlim(
        table.mae_rm.min() - 6,
        table.mae_rm.max() + 0.31 * table.mae_rm.max() - 0.31 * table.mae_rm.min() + 7,
    )
    right.axvline(0, color=GRAY, ls="--", lw=1)
    for i, r in enumerate(table.itertuples()):
        co = TEAL if r.arm == arm else BLUE
        left.scatter(r.mae_rm, i, s=61 if r.arm == arm else 39, color=co, zorder=3)
        left.annotate(
            f"{r.mae_rm:.2f}",
            (r.mae_rm, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=co,
            fontweight="bold" if r.arm == arm else "normal",
            fontsize=10,
        )
        vals = a.loc[a.arm.eq(r.arm), "mae_rm"].to_numpy()
        right.hlines(i, vals.min(), vals.max(), color=LIGHT, lw=1.5)
        right.scatter(
            vals,
            i + np.linspace(-0.115, 0.115, len(vals)),
            c=[ORANGE if v < 0 else co for v in vals],
            s=23,
            alpha=0.87,
        )
        if r.arm == arm:
            lab = left.get_yticklabels()[i]
            lab.set_fontweight("bold")
            lab.set_color(TEAL)
    finish(
        fig,
        "outer_comparison",
        "Teal marks the full-development choice. A negative fold difference favours the alternative. Each method uses its own inner search.",
    )


def tuning(arm, opt):
    data = read("inner_curves")
    a = data[(data.scope == 0) & (data.arm == arm)]
    sel = a.loc[a.candidate.eq(opt["candidate"])].sort_values("rounds")
    b = read("budget_path")
    b = b.loc[(b.arm == arm) & (b.scope != 0)]
    fig, (l, r) = plt.subplots(1, 2, figsize=(11.1, 4.45))
    fig.subplots_adjust(left=0.08, right=0.968, wspace=0.26, bottom=0.24, top=0.8)
    for ax in [l, r]:
        ax.grid(axis="y", color=GRID)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
    l.set_title("Chosen settings on the full development set", loc="left", pad=14, fontsize=11.5)
    r.set_title("Best inner MAE by search budget", loc="left", pad=14, fontsize=11.5)
    l.plot(sel.rounds, sel.mean_mae_rm, color=TEAL, lw=2)
    l.axvline(1200, color=GRAY, ls="--")
    l.scatter(opt["rounds"], opt["full_inner_mae_rm"], s=50, color=ORANGE, zorder=5)
    l.set_xticks([100, 600, 1200, 1800, 2400])
    l.set_xlabel("Trees", labelpad=5)
    l.set_ylabel("Three-fold mean MAE (RM)", labelpad=9)
    for k, t in b.groupby("scope"):
        r.plot(t.draws, t.mean_mae_rm, "o-", color=BLUE, ms=4, alpha=0.52)
    r.set_xticks([6, 12, 18, 24])
    r.set_xlabel("Settings tried per method", labelpad=5)
    finish(
        fig,
        "selection_curve",
        pretty(arm)
        + "   ·   Orange marks the selected round. Each blue line follows an outer training set. These are tuning scores.",
    )


def wages(arm):
    fig, axs = plt.subplots(1, 2, figsize=(11.1, 4.6), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.97, wspace=0.14, bottom=0.22, top=0.82)
    for ax, key, title in zip(
        axs,
        ["decile", "predicted_decile"],
        ["Groups formed by observed pay", "Groups formed by predicted pay"],
    ):
        t = read(key + "_errors")
        ax.set_title(title, loc="left", pad=12)
        ax.axhline(0, color=GRAY, lw=1)
        ax.grid(axis="y", color=GRID)
        ax.bar(
            t.group, t.bias_rm, width=0.69, color=[TEAL if v >= 0 else ORANGE for v in t.bias_rm]
        )
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Pay decile", labelpad=5)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axs[0].set_ylabel("Mean prediction minus observed pay (RM)", labelpad=8)
    finish(
        fig,
        "wage_errors",
        pretty(arm)
        + "   ·   Green bars indicate overestimation. Mean error within a predicted group need not be zero for a median predictor.",
    )


def contributions(arm):
    a = read("shap_blocks").query("cohort=='All' and unit=='RM'").sort_values("mean_absolute")
    b = read("shap_pairs").query("unit=='RM'").set_index("block").loc[a.block]
    fig, (l, r) = plt.subplots(1, 2, figsize=(11.2, 5.12), sharey=True)
    fig.subplots_adjust(left=0.216, right=0.963, wspace=0.18, bottom=0.205, top=0.84)
    y = np.arange(len(a))
    for ax in [l, r]:
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel("RM", labelpad=5)
        ax.axvline(0, color=GRAY, lw=0.8)
    l.set_yticks(y, [label(s) for s in a.block])
    l.set_title("Mean absolute contribution", loc="left", pad=11)
    r.set_title("Severely underestimated minus close", loc="left", pad=11, fontsize=11.5)
    l.barh(y, a.mean_absolute, height=0.58, color=TEAL)
    r.barh(y, b.mean_gap, height=0.58, color=[ORANGE if z < 0 else BLUE for z in b.mean_gap])
    l.set_xlim(0, a.mean_absolute.max() * 1.25)
    span = max(b.mean_gap.max(), 0) - min(b.mean_gap.min(), 0)
    r.set_xlim(min(b.mean_gap.min(), 0) - 0.23 * span, max(b.mean_gap.max(), 0) + 0.23 * span)
    for i, (u, v) in enumerate(zip(a.mean_absolute, b.mean_gap)):
        l.annotate(
            f"{u:,.0f}",
            (u, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.7,
        )
        r.annotate(
            f"{v:+,.0f}",
            (v, i),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9.7,
        )
    finish(
        fig,
        "group_shap",
        f"Left, 600 sampled predictions. Right, {int(b.pairs.iloc[0])} matched D10 pairs. Education and certificate enter together. Effects describe the fitted model.",
    )


def run():
    init()
    opt = json.loads((OUT / "development_model.json").read_text())
    arm = opt["arm"]
    overview(arm)
    tuning(arm, opt)
    wages(arm)
    contributions(arm)


if __name__ == "__main__":
    run()
