"""PyCharm：右键 → Run。重画论文第 10 版的 11 张数据图（约 20 秒）。
只读已保存的结果，不训练模型，不碰 5,485 条测试集。旧的程序和旧图都不改。
图和两张对照表存到 results/week11_checks/v1/public/thesis_figures/。

One style for every figure: Times New Roman, axis names with units, ticks, a legend where it is
needed and (a), (b) for the panels. Titles and explanations belong in the caption and its note.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
WEEK10 = ROOT / "results/week10_f0/v1"
WEEK11 = ROOT / "results/week11_checks/v1/public"
FINAL = WEEK11 / "final"
OUT = WEEK11 / "thesis_figures"
MAIN, ADDITIVE = "XGBoost_log_L1", "Linear_log_L1"
WIDTH = 6.08                                   # inches, the width of the figure in Word
BLUE, ORANGE, GRAY = "#2A5FA5", "#C4621B", "#707070"
FAMILIES = {"Linear": "Additive", "CatBoost": "CatBoost", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
FIELDS = {"Industry_Section": "Industry", "Occupation_Group": "Occupation", "Educational_Attainment": "Educational attainment",
          "Age": "Age", "Sex": "Sex", "State": "State", "Ethnic_Group": "Ethnic group",
          "Strata": "Urban or rural residence", "Marital_Status": "Marital status"}
SHORT = {**FIELDS, "Educational_Attainment": "Education", "Strata": "Residence"}
sources, values = [], []


def setup(font):
    global np, pd, plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, numpy as np, pandas as pd
    from matplotlib import font_manager
    print("Font file:", font_manager.findfont(font, fallback_to_default=False))   # stops if the font is missing
    plt.rcParams.update({
        "font.family": font, "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "legend.frameon": False,
        "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titlepad": 6, "savefig.dpi": 400, "savefig.facecolor": "white"})


def table(path):
    return pd.read_csv(path, float_precision="round_trip")

def panels(height, n=2, **kw):
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, height), layout="constrained", **kw)
    return fig, axes

def note(number, panel, series, x, y):
    """Keep every plotted number, so that the figure can be compared with the tables of the thesis."""
    values.extend(dict(figure=number, panel=panel, series=series, x=a, y=float(b)) for a, b in zip(x, y))

def save(fig, number, name, files, before):
    fig.savefig(OUT / f"{name}.png"); plt.close(fig)
    sources.append(dict(figure=number, file=f"{name}.png", data="; ".join(str(f.relative_to(ROOT)) for f in files), earlier_program=before))
    print(f"Figure {number}: {name}.png")

def comma(axis):
    from matplotlib.ticker import FuncFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "\u2212")))


def distribution():
    target = "G8_Total_salaries_and_wages"
    f = WEEK10 / "private/development_only.csv"
    y = pd.read_csv(f, usecols=[target])[target].to_numpy(float)
    assert len(y) == 21940 and round(y.mean(), 4) == 3018.8894 and np.median(y) == 2097
    fig, (a, b) = panels(2.5)
    for ax, v, p in ((a, y, "a"), (b, np.log(y), "b")):
        n, edges, _ = ax.hist(v, bins=60, color=BLUE, edgecolor="white", linewidth=.3)
        assert n.sum() == 21940
        note("4.1", p, "employees", np.round(edges[:-1], 6), n)
        ax.set_ylabel("Number of employees"); comma(ax.yaxis)
    comma(a.xaxis); a.set_xlabel("Monthly pay, G8 (RM)"); b.set_xlabel("ln(G8)")
    a.set_title("(a)"); b.set_title("(b)")
    save(fig, "4.1", "figure_4_1_pay_distribution", [f], "notebook/week5_analysis.ipynb, cell 17")

def residuals():
    f, g = WEEK11 / "linear_residual_bands.csv", WEEK11 / "linear_balance.csv"
    t = table(f).query("model == @ADDITIVE")
    q = table(g).query("model == @ADDITIVE and kind == 'industry_occupation'").sort_values("employees")
    assert len(t) == 10 and len(q) == 92 and q.outside.sum() == 41
    fig, (a, b) = panels(3.1)
    a.fill_between(t.decile, t.p10, t.p90, color=BLUE, alpha=.18, lw=0, label="Middle 80%")
    a.fill_between(t.decile, t.p25, t.p75, color=BLUE, alpha=.38, lw=0, label="Middle 50%")
    a.plot(t.decile, t.p50, color="black", marker="o", ms=3.5, label="Median")
    a.axhline(100, color=GRAY, ls="--", lw=.9)
    a.set(xticks=range(1, 11), ylim=(40, 200), xlabel="Decile of fitted wage", ylabel="Actual pay (% of fitted wage)")
    a.legend(loc="upper left", ncol=2, handlelength=1.3, columnspacing=1, borderaxespad=0)
    for c in ("p10", "p25", "p50", "p75", "p90"): note("4.2", "a", c, t.decile, t[c])
    b.fill_between(q.employees, q.low, q.high, color=GRAY, alpha=.22, lw=0, label="95% range")
    for flag, color, mark, label in ((False, BLUE, "o", "Inside"), (True, ORANGE, "^", "Outside")):
        s = q[q.outside == flag]
        b.scatter(s.employees, s.below_pct, s=15, color=color, marker=mark, lw=0, label=label, zorder=3)
        note("4.2", "b", label, s.employees, s.below_pct)
    b.axhline(50, color=GRAY, ls="--", lw=.9)
    b.set_xscale("log"); b.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1,000"]); b.minorticks_off()
    b.set(ylim=(0, 118), yticks=range(0, 101, 25), xlabel="Employees in the group (log scale)", ylabel="Paid less than fitted (%)")
    b.legend(loc="upper left", ncol=3, handlelength=1.1, handletextpad=.4, columnspacing=.9, borderaxespad=0)
    a.set_title("(a)"); b.set_title("(b)")
    save(fig, "4.2", "figure_4_2_residual_checks", [f, g], "notebook/week11_checks/linear_report.py")

def log_gain():
    f = FINAL / "task7/scale_loss_contrasts.csv"; t = table(f)
    fig, axes = panels(2.4, sharey=True, sharex=True)
    names = list(FAMILIES)
    for ax, loss, p in zip(axes, ("L2", "L1"), "ab"):
        c = f"gain_{loss}_rm"
        for i, m in enumerate(names):
            q = t[t.family == m].set_index("fold")[c]; folds = q.loc[1:5]
            assert len(folds) == 5
            ax.errorbar(q.loc[0], i, xerr=[[q.loc[0]-folds.min()], [folds.max()-q.loc[0]]], fmt="o", color=BLUE, ms=4, elinewidth=1.2, capsize=4)
            note("4.3", p, FAMILIES[m], ["pooled", "min", "max"], [q.loc[0], folds.min(), folds.max()])
        ax.axvline(0, color="black", ls="--", lw=.8)
        ax.set(xlabel="Reduction in MAE (RM)", yticks=range(4), yticklabels=FAMILIES.values(), xlim=(-10, 100))
        ax.set_title(f"({p}) ${loss[0]}_{loss[1]}$ loss")
    axes[0].set_ylim(3.5, -.5)
    save(fig, "4.3", "figure_4_3_log_gain", [f], "notebook/week10_f0_study/figures.py")

def predicted_actual():
    f = WEEK11 / "predicted_by_actual.csv"; t = table(f)
    q, z = t[t.model == MAIN], t[t.model == ADDITIVE]
    assert len(q) == len(z) == 51
    fig, a = panels(3.6, 1)
    a.fill_between(q.actual, q.p10, q.p90, color=BLUE, alpha=.2, lw=0, label="XGBoost, middle 80%")
    a.plot(q.actual, q.p50, color=BLUE, marker="o", ms=3.2, label="XGBoost, median")
    a.plot(z.actual, z.p50, color=ORANGE, marker="s", ms=2.8, lw=1.2, label="Additive equation, median")
    a.plot([600, 16000], [600, 16000], color="black", ls="--", lw=.9, label="Prediction equal to pay")
    a.set_xscale("log"); a.set_yscale("log")
    ticks = [1000, 2000, 4000, 8000, 16000]
    for s in "xy": getattr(a, f"set_{s}ticks")(ticks, [f"{v:,}" for v in ticks])
    a.minorticks_off(); a.set_xlim(q.actual.min()*.95, 17500); a.set_ylim(q.p10.min()*.93, 17500)
    a.set_xlabel("Actual monthly pay (RM, log scale)"); a.set_ylabel("Predicted monthly pay (RM, log scale)")
    a.legend(loc="upper left")
    for c in ("p10", "p50", "p90"): note("4.4", "", f"XGBoost {c}", q.actual, q[c])
    note("4.4", "", "Additive p50", z.actual, z.p50)
    save(fig, "4.4", "figure_4_4_predicted_actual", [f], "notebook/week11_checks/linear_report.py")

def deciles(view, number, name):
    f = FINAL / "task9/deciles.csv"; t = table(f).query("view == @view")
    fig, axes = panels(2.9, sharey=True)
    for ax, basis, p in zip(axes, ("actual", "predicted"), "ab"):
        q = t[t.basis == basis].sort_values("decile"); assert len(q) == 10
        ax.plot(q.decile, q.mae_rm, color=BLUE, marker="o", ms=4, label="MAE")
        ax.plot(q.decile, q.bias_rm, color=ORANGE, marker="s", ms=3.6, ls="-.", label="Bias")
        ax.axhline(0, color="black", lw=.8)
        ax.set(xticks=range(1, 11), xlabel=f"Decile of {basis} pay"); comma(ax.yaxis)
        ax.set_title(f"({p})")
        note(number, p, "MAE", q.decile, q.mae_rm); note(number, p, "Bias", q.decile, q.bias_rm)
    axes[0].set_ylabel("Error (RM)"); axes[0].legend(loc="upper left")
    save(fig, number, name, [f], "notebook/week10_f0_study/figures.py")

def contributions():
    f, g = FINAL / "task9/feature_contributions.csv", FINAL / "task9/pair_interactions.csv"
    t = table(f).query("view == 'selected' and arm == @MAIN").sort_values("mean_abs_rm")
    s = table(g).query("view == 'selected' and arm == @MAIN").nlargest(6, "mean_abs_rm").iloc[::-1]
    assert len(t) == 9 and len(s) == 6
    fig, (a, b) = panels(2.9)
    pair = [f"{SHORT[i]} ×\n{SHORT[j].lower()}" for i, j in zip(s["first"], s["second"])]
    for ax, names, v, p in ((a, [FIELDS[c].replace(" or rural", " or rural\n") .replace("\n ", "\n") for c in t.feature], t.mean_abs_rm, "a"), (b, pair, s.mean_abs_rm, "b")):
        ax.barh(range(len(v)), v, height=.62, color=BLUE)
        ax.set_yticks(range(len(v)), names); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Mean absolute value (RM)"); ax.set_title(f"({p})")
        note("4.6", p, "mean_abs_rm", [n.replace("\n", " ") for n in names], v)
    a.set_xlim(0, 650); b.set_xlim(0, 450)
    save(fig, "4.6", "figure_4_6_contributions", [f, g], "notebook/week10_f0_study/figures.py")

def direction():
    f = FINAL / "task9/feature_levels.csv"; t = table(f).query("view == 'selected' and arm == @MAIN")
    ages = ["≤24", "25–34", "35–44", "45–54", "55+"]
    q = t[t.feature == "Age"].set_index("level").loc[ages]
    e = t[t.feature == "Educational_Attainment"].copy(); e["level"] = e.level.astype(float).astype(int)
    e = e[e.n >= 20].set_index("level").loc[[2, 3, 4]]
    assert q.n.sum() == 600 and (q.n >= 20).all()
    fig, axes = panels(2.6, sharey=True, gridspec_kw=dict(width_ratios=[5, 3.4]))
    for ax, names, r, x, p in ((axes[0], ["15–24", "25–34", "35–44", "45–54", "55–64"], q, "Age (years)", "a"),
                               (axes[1], ["Primary", "Secondary", "Tertiary"], e, "Educational attainment", "b")):
        ax.bar(range(len(r)), r.mean_rm, width=.6, color=[BLUE if v > 0 else ORANGE for v in r.mean_rm])
        ax.axhline(0, color="black", lw=.8); ax.set_xticks(range(len(r)), names); ax.tick_params(axis="x", length=0)
        ax.set_xlabel(x); ax.set_title(f"({p})"); comma(ax.yaxis)
        note("4.7", p, "mean_rm", names, r.mean_rm); note("4.7", p, "n", names, r.n)
    axes[0].set_ylabel("Mean contribution (RM)")
    save(fig, "4.7", "figure_4_7_direction", [f], "notebook/week10_f0_study/figures.py")

def matched():
    f = FINAL / "task9/matched_contributions.csv"
    t = table(f).query("view == 'selected' and arm == @MAIN").sort_values("case_minus_control_rm", ascending=False)
    assert len(t) == 9 and (t.n_pairs == 419).all()
    v = t.case_minus_control_rm; names = [FIELDS[c] for c in t.feature]
    fig, a = panels(2.9, 1)
    a.barh(range(9), v, height=.62, color=[BLUE if x > 0 else ORANGE for x in v])
    a.axvline(0, color="black", lw=.8); a.set_yticks(range(9), names); a.tick_params(axis="y", length=0)
    a.set_xlabel("Mean difference in contribution (RM)"); comma(a.xaxis)
    note("4.8", "", "case_minus_control_rm", names, v)
    save(fig, "4.8", "figure_4_8_matched_pairs", [f], "notebook/week10_f0_study/figures.py")

def additive():
    f, g = WEEK10 / "public/linear_scores.csv", WEEK10 / "public/linear_contrasts.csv"
    s = table(f).set_index("model").mae_rm; t = table(g).set_index("fold").loc[1:5]
    fig, (a, b) = panels(2.7)
    for loss, color, mark, ls, col in (("L2", BLUE, "o", "-", "squared_saving_rm"), ("L1", ORANGE, "s", "-.", "absolute_saving_rm")):
        v = [s[f"Linear_raw_{loss}"], s[f"Linear_log_{loss}"]]; label = f"${loss[0]}_{loss[1]}$ loss"
        a.plot([0, 1], v, color=color, marker=mark, ms=5, ls=ls, label=label)
        b.plot(t.index, t[col], color=color, marker=mark, ms=5, ls=ls, label=label)
        note("A.2", "a", loss, ["raw", "log"], v); note("A.2", "b", loss, t.index, t[col])
    a.set(xticks=[0, 1], xticklabels=["Raw wage", "Log wage"], xlim=(-.3, 1.3), ylim=(860, 980), ylabel="MAE (RM)")
    b.set(xlabel="Outer fold", xticks=range(1, 6), ylim=(0, 105), ylabel="Reduction in MAE (RM)")
    a.legend(loc="upper right"); a.set_title("(a)"); b.set_title("(b)")
    save(fig, "A.2", "figure_A_2_additive_models", [f, g], "notebook/week10_f0_baselines.ipynb, cell 10")

def corrections():
    f = FINAL / "task8/pooled_sensitivity.csv"; t = table(f).query("analysis == 'cross_fit_log_L2' and partition == 'original'")
    kinds = (("direct", "Direct exponentiation", "o", BLUE, True), ("global", "Global Duan smearing", "s", BLUE, False),
             ("conditional", "Conditional Duan smearing", "^", BLUE, False), ("log_L1_direct", "Log wage, $L_1$ loss", "D", ORANGE, True))
    fig, axes = panels(3.0, sharey=True)
    for ax, c, x, p in zip(axes, ("mae_rm", "bias_rm"), ("MAE (RM)", "Bias (RM)"), "ab"):
        for k, label, mark, color, full in kinds:
            v = [t[(t.variant == k) & (t.reference == f"{m}_log_L2")][c].item() for m in FAMILIES]
            ax.plot(v, range(4), ls="", marker=mark, ms=6, color=color, mfc=color if full else "white", mew=1.2, label=label if p == "a" else None)
            note("C.1", p, k, FAMILIES.values(), v)
        ax.grid(axis="y", color="#DDDDDD", lw=.6); ax.set_axisbelow(True)
        ax.set(xlabel=x, yticks=range(4), yticklabels=FAMILIES.values()); ax.set_title(f"({p})"); comma(ax.xaxis)
    axes[1].axvline(0, color="black", ls="--", lw=.8); axes[0].set_ylim(3.5, -.5); axes[0].set_xlim(722, 908); axes[1].set_xlim(-258, 22)
    fig.legend(loc="outside lower center", ncol=2, columnspacing=2, handletextpad=.3)
    save(fig, "C.1", "figure_C_1_conversion", [f], "notebook/week10_f0_study/figures.py")


def main(font="Times New Roman", out=None):
    global OUT
    if out: OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True); setup(font)
    distribution(); residuals(); log_gain(); predicted_actual()
    deciles("selected", "4.5", "figure_4_5_deciles"); contributions(); direction(); matched()
    deciles("joint", "A.1", "figure_A_1_deciles_selected_model"); additive(); corrections()
    pd.DataFrame(sources).to_csv(OUT / "figure_sources.csv", index=False)
    pd.DataFrame(values).to_csv(OUT / "figure_values.csv", index=False)
    print("Saved in", OUT)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        from week11_checks.launch import start
        start(__file__)
    main(*sys.argv[1:])
