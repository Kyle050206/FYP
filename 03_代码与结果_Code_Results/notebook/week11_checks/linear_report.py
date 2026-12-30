"""What the additive wage equation says, and whether it is read correctly.

The equation is the Week 10 median regression on log wages (Linear_log_L1, outer MAE RM 875.34).
It is fitted once more on all 21,940 development records, with the same code, so that one set of
coefficients can be reported. Nothing is tuned and the reported errors do not change.

1. The saved Week 10 fold coefficients must reproduce the saved out-of-fold predictions.
2. Coefficients, with 95% intervals from resampling employees, and the same terms in the five folds.
3. Collinearity: generalised variance inflation factors (Fox and Monette, 1992).
4. Residual checks that suit a median regression. Normal errors and equal spread are not assumed.
   About half of the employees should earn less than their fitted wage, in every kind of group.
5. Two figures. They show groups of employees only.
"""
import io, sys, time
import numpy as np
import pandas as pd
from scipy.stats import binom
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from week10_f0.data import NOM, EDU, PR, scores
from week10_f0.linear import Design, solve_lad
from week10_f0_study import figures as F
from .base import *

ARM, MAIN = "Linear_log_L1", "XGBoost_log_L1"
OCC, IND = "Occupation_Group", "Industry_Section"
TECH = "Technicians and Associate Professionals"
DRAWS, SEED = 1000, 1

def contrasts(terms, x):
    """Rows that turn the fitted coefficients into the reported ones.
    Every category is compared with the most common category of its field."""
    at = {t: i for i, t in enumerate(terms)}
    rows, info = [], []
    def add(name, field, level, plus, minus=None, n=None, reference=""):
        r = np.zeros(len(terms))
        if plus in at: r[at[plus]] += 1
        if minus in at: r[at[minus]] -= 1
        rows.append(r); info.append(dict(term=name, field=field, level=level, reference=reference, employees=n))
    for t in ("intercept", "age_decades", "age_squared"): add(t, "Age" if "age" in t else "", "", t)
    for k in (2, 3, 4): add(f"education_ge_{k}", EDU, k, f"education_ge_{k}", n=int((x[EDU] == k).sum()), reference=str(k-1))
    for c in NOM:
        size = x[c].value_counts(); base = size.index[0]
        for level in sorted(size.index):
            if level != base: add(f"{c}={level}", c, level, f"{c}={level}", f"{c}={base}", int(size[level]), str(base))
    return np.array(rows), pd.DataFrame(info)

def gvif(a, terms):
    """Generalised VIF for each field, from the correlations between the columns of the design."""
    names = np.array(terms[1:]); r = np.corrcoef(a[:, 1:], rowvar=False)
    ld = lambda m: np.linalg.slogdet(m)[1]
    blocks = {"Age": [n.startswith("age_") for n in names], EDU: [n.startswith("education_") for n in names],
              **{c: [n.startswith(c+"=") for n in names] for c in NOM}}
    out = []
    for field, m in blocks.items():
        m = np.array(m); df = int(m.sum())
        g = float(np.exp(ld(r[np.ix_(m, m)])+ld(r[np.ix_(~m, ~m)])-ld(r)))
        out.append(dict(field=field, df=df, gvif=g, adjusted=g**(1/(2*df))))
    check(sum(o["df"] for o in out) == len(names), "Terms missing from the GVIF table")
    return out

def below(y, p, groups, least=30):
    """Share of employees who earn less than predicted, by group, with the 95% binomial band around one half."""
    f = pd.DataFrame(dict(g=groups, b=(y < p).astype(float)+.5*(y == p), r=np.log(y/p)))
    t = f.groupby("g").agg(employees=("b", "size"), below=("b", "sum"), median_log=("r", "median")).reset_index()
    t = t[t.employees >= least].copy()
    t["below_pct"] = t.below/t.employees*100
    t["low"] = binom.ppf(.025, t.employees, .5)/t.employees*100
    t["high"] = binom.ppf(.975, t.employees, .5)/t.employees*100
    t["outside"] = (t.below_pct < t.low) | (t.below_pct > t.high)
    t["median_gap_pct"] = (np.exp(t.median_log)-1)*100
    return t

def save_figure(fig, name):
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.10)
    with Image.open(io.BytesIO(buf.getvalue())) as im: im.verify()
    write(PUBLIC/"linear"/f"{name}.png", buf.getvalue()); fig.clear()

def figure_checks(band, jobs):
    fig = F.create(9.4, 4.5, "Residual checks for the additive wage equation",
                   "Log wage   ·   absolute loss   ·   outer-fold predictions   ·   groups of at least 30 employees")
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.975, top=.77, bottom=.2, wspace=.2)
    F.style(a, "y"); F.style(b, "y")
    a.fill_between(band.decile, band.p10, band.p90, color=F.BLUE, alpha=.15, lw=0, label="Middle 80%")
    a.fill_between(band.decile, band.p25, band.p75, color=F.BLUE, alpha=.32, lw=0, label="Middle 50%")
    a.plot(band.decile, band.p50, color=F.NAVY, marker="o", ms=4.5, lw=2, label="Median")
    a.axhline(100, color=F.GRAY, ls="--", lw=1)
    a.set_xticks(range(1, 11)); a.set_xlabel("Decile of fitted wage"); a.set_ylabel("Actual pay as % of fitted wage")
    a.set_title("Spread around the fitted wage", loc="left", fontsize=11, weight="bold", color=F.NAVY, pad=8)
    a.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.8, columnspacing=1, handlelength=1.4)
    a.set_ylim(band.p10.min()-10, band.p90.max()+28)
    n = np.unique(np.geomspace(30, jobs.employees.max(), 200).astype(int))
    b.fill_between(n, binom.ppf(.025, n, .5)/n*100, binom.ppf(.975, n, .5)/n*100, color=F.GRAY, alpha=.16, lw=0, label="95% range if one half")
    for flag, color, label in ((False, F.JADE, "Inside"), (True, F.GOLD, "Outside")):
        q = jobs[jobs.outside == flag]
        b.scatter(q.employees, q.below_pct, s=24, color=color, alpha=.85, label=f"{label} ({len(q)})", zorder=4)
    b.axhline(50, color=F.GRAY, ls="--", lw=1)
    b.set_xscale("log"); b.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1,000"]); b.minorticks_off()
    b.set_ylim(0, 112); b.set_yticks(range(0, 101, 25))
    b.set_xlabel("Employees in the industry and occupation group (log axis)"); b.set_ylabel("Paid less than fitted (%)")
    b.set_title("Balance within job groups", loc="left", fontsize=11, weight="bold", color=F.NAVY, pad=8)
    b.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.8, columnspacing=1, handletextpad=.3)
    save_figure(fig, "linear_checks")

def figure_actual(t):
    fig = F.create(9.4, 5.0, "Predicted against actual monthly pay",
                   "Log wage   ·   absolute loss   ·   outer-fold predictions   ·   each point is the median of a group ranked by actual pay")
    a = fig.subplots(); fig.subplots_adjust(left=.09, right=.97, top=.83, bottom=.13)
    F.style(a, "both")
    q = t[t.model == MAIN]; z = t[t.model == ARM]
    a.fill_between(q.actual, q.p10, q.p90, color=F.BLUE, alpha=.16, lw=0, label="XGBoost, middle 80% of predictions")
    a.plot(q.actual, q.p50, color=F.BLUE, marker="o", ms=4, lw=1.8, label="XGBoost, median prediction")
    a.plot(z.actual, z.p50, color=F.GOLD, marker="s", ms=3.4, lw=1.4, label="Additive equation, median prediction")
    top = 16000
    a.plot([700, top], [700, top], color=F.GRAY, ls="--", lw=1.1, label="Prediction equals pay")
    a.set_xscale("log"); a.set_yscale("log")
    ticks = [1000, 2000, 4000, 8000, 16000]
    for s in ("x", "y"): getattr(a, f"set_{s}ticks")(ticks, [f"{v:,}" for v in ticks])
    a.minorticks_off(); a.set_xlim(q.actual.min()*.95, 17500); a.set_ylim(min(q.p10.min(), 900)*.95, 17500)
    a.set_xlabel("Median actual pay in the group (RM, log axis)"); a.set_ylabel("Predicted pay (RM, log axis)")
    a.legend(loc="upper left", frameon=False, fontsize=9.3)
    save_figure(fig, "predicted_actual")

def main(draws=DRAWS):
    import matplotlib as mpl
    start = time.time(); d = sample(); x, y = d.x, d.y; n = len(y)
    done = lambda *s: print(*s, f"({time.time()-start:.0f} s)", flush=True)
    old = pd.read_csv(PR/"linear_oof.csv", float_precision="round_trip").set_index("source_row_id").loc[x.index]
    saved = pd.read_csv(PR/"linear_terms.csv", float_precision="round_trip").query("model == @ARM")
    lin = old[ARM].to_numpy()
    # 1. The saved coefficients belong to the reported predictions.
    fold_beta = {}
    for k in OUTER:
        t, v = parts(d, k); g = Design.fit(x.iloc[t]); a, names, _ = g.apply(x.iloc[v])
        q = saved[saved.fold == k]; check(q.term.tolist() == names, "Terms changed")
        np.testing.assert_allclose(np.exp(a @ q.beta.to_numpy()), lin[v], rtol=1e-9)
        fold_beta[k] = (g.mean, q.beta.to_numpy())
    check(round(float(abs(lin-y).mean()), 2) == 875.34, "Different equation")
    done("Saved fold coefficients reproduce the reported MAE", f"{abs(lin-y).mean():.4f}")
    # 2. One fit on all development records.
    full = Design.fit(x); a, terms, _ = full.apply(x); z = np.log(y)
    beta, gap, _ = solve_lad(a, z, np.ones(n)); fit = np.exp(a @ beta)
    done("Full fit, optimality gap", gap)
    C, info = contrasts(terms, x)
    def draw(s):
        rng = np.random.default_rng([SEED, s]); w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); u = w > 0
        with threadpool_limits(limits=1): b, _, _ = solve_lad(a[u], z[u], w[u])
        seen = a[u].any(axis=0)
        r = C @ b; r[(C[:, ~seen] != 0).any(axis=1)] = np.nan
        return np.r_[r, full.mean-10*b[1]/(2*b[2])]
    boot = np.array(Parallel(n_jobs=-2)(delayed(draw)(s) for s in range(draws)))
    done(draws, "resamples")
    low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    # Fold terms with the same age centre and reference categories.
    folds = []
    for k, (m, b) in fold_beta.items():
        s = (full.mean-m)/10; b = b.copy(); b[0] += b[1]*s+b[2]*s*s; b[1] += 2*b[2]*s; folds.append(C @ b)
    folds = np.array(folds); est = C @ beta
    table = info.assign(beta=est, low95=low[:-1], high95=high[:-1], effect_pct=(np.exp(est)-1)*100,
                        effect_low=(np.exp(low[:-1])-1)*100, effect_high=(np.exp(high[:-1])-1)*100,
                        fold_min_pct=(np.exp(folds.min(0))-1)*100, fold_max_pct=(np.exp(folds.max(0))-1)*100,
                        same_sign_in_folds=(np.sign(folds) == np.sign(est)).all(0), missing_draws=np.isnan(boot[:, :-1]).sum(0))
    save(table, "linear_coefficients")
    peak = full.mean-10*beta[1]/(2*beta[2])
    ages = pd.DataFrame(dict(age=np.arange(20, 65, 5)))
    s = (ages.age-full.mean)/10; e = np.exp(beta[1]*s+beta[2]*s*s); ages["relative_to_40_pct"] = (e/e[ages.age == 40].iloc[0]-1)*100
    save(ages, "linear_age_profile"); save(gvif(a, terms), "linear_gvif")
    summary = dict(rows=n, columns=a.shape[1], draws=draws, mean_age=full.mean, peak_age=peak, peak_low=low[-1], peak_high=high[-1],
                   objective=abs(z-a@beta).mean(), objective_constant=abs(z-np.median(z)).mean(),
                   in_sample_mae=abs(fit-y).mean(), outer_mae=abs(lin-y).mean(),
                   condition_number=np.linalg.cond(a), full_below_pct=((y < fit).mean()+.5*(y == fit).mean())*100)
    summary["r1"] = 1-summary["objective"]/summary["objective_constant"]
    # 3. Residual checks on the outer-fold predictions, for the equation and for the main model.
    main_ = pd.read_csv(PRIVATE/"final/task7/oof.csv", float_precision="round_trip").set_index("source_row_id").loc[x.index][MAIN].to_numpy()
    check(round(float(abs(main_-y).mean()), 2) == 732.00, "Main model changed")
    job = (x[IND].astype(str)+" | "+x[OCC].astype(str)).to_numpy()
    kinds = {"industry_occupation": job, "occupation_education": (x[OCC]+" | "+x[EDU].astype(str)).to_numpy(),
             "state_industry": (x.State.astype(str)+" | "+x[IND].astype(str)).to_numpy(),
             "age_five_years": (x.Age//5*5).to_numpy(), **{c: x[c].to_numpy() for c in (*NOM, EDU)}}
    detail, short, bands, keep = [], [], [], None
    for name, p in {ARM: lin, MAIN: main_, "full_fit": fit}.items():
        for kind, g in kinds.items():
            t = below(y, p, g).assign(model=name, kind=kind); detail.append(t.astype({"g": str}))
            if name == ARM and kind == "industry_occupation": keep = t
            short.append(dict(model=name, kind=kind, groups=len(t), employees=int(t.employees.sum()), outside=int(t.outside.sum()),
                              lowest_pct=t.below_pct.min(), highest_pct=t.below_pct.max(),
                              mean_distance=float(np.average(abs(t.below_pct-50), weights=t.employees))))
        dec = pd.qcut(p, 10, labels=False)+1; r = y/p*100
        for k in range(1, 11):
            m = dec == k; q = np.percentile(r[m], [10, 25, 50, 75, 90])
            bands.append(dict(model=name, decile=k, employees=int(m.sum()), median_fit=float(np.median(p[m])), below_pct=float(((y < p)+.5*(y == p))[m].mean()*100),
                              p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4], iqr_log=float(np.subtract(*np.percentile(np.log(y/p)[m], [75, 25]))),
                              iqr_rm=float(np.subtract(*np.percentile((y-p)[m], [75, 25]))), mae_rm=float(abs(y-p)[m].mean())))
    save(pd.concat(detail).drop(columns="below"), "linear_balance"); save(short, "linear_balance_summary")
    bands = save(bands, "linear_residual_bands")
    res = np.log(y/lin); zz = (res-res.mean())/res.std()
    summary.update(residual_skew=float((zz**3).mean()), residual_kurtosis=float((zz**4).mean()),
                   outer_below_pct=float(((y < lin)+.5*(y == lin)).mean()*100), main_below_pct=float(((y < main_)+.5*(y == main_)).mean()*100))
    save([summary], "linear_summary")
    # 4. Predicted against actual pay, by 2% groups of actual pay with the highest 1% apart.
    order = np.argsort(np.lexsort((x.index.to_numpy(), y))); cut = np.minimum(order*50//n, 49); cut[order >= n-220] = 50
    rows = []
    for name, p in {ARM: lin, MAIN: main_}.items():
        for g in range(51):
            m = cut == g; q = np.percentile(p[m], [10, 50, 90])
            rows.append(dict(model=name, group=g+1, employees=int(m.sum()), actual=float(np.median(y[m])), p10=q[0], p50=q[1], p90=q[2]))
    actual = save(rows, "predicted_by_actual")
    with mpl.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True, "font.size": 10}):
        figure_checks(bands[bands.model == ARM], keep); figure_actual(actual)
    print(pd.Series(summary).to_string()); done("Finished")
