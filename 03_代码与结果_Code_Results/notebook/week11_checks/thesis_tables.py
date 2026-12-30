"""Every results table and quoted number of the thesis, computed from saved predictions and saved tables.

--mode week10 reads the published Week 10 results. Its output must equal the tables already in the
thesis, which tests this file. --mode final reads the results of run_final_analysis.py.
Nothing is trained. Only totals, averages and counts are written.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from week10_f0.data import P, PR, PUB, scores, write, BOOST
from week10_f0_study.common import sample
from . import base as B
from .base import check, compare, OUTER
from .profile_limit import limits

LIN1, RULE = "Linear_log_L1", "joint_primary"
FAMILY = dict(Linear="Additive", CatBoost="CatBoost", XGBoost="XGBoost", LightGBM="LightGBM")
FOUR = ("raw_L2", "log_L2", "raw_L1", "log_L1")

def rm(v, digits=2):
    text = f"{abs(v):,.{digits}f}"
    return ("−" if v < 0 and float(text.replace(",", "")) != 0 else "")+text
def pc(v):
    return rm(v)+"%"
def n0(v):
    return f"{int(v):,}"

class Source:
    def __init__(self, mode):
        self.public = (PUB if mode == "week10" else B.PUBLIC/"final")
        self.private = (PR if mode == "week10" else B.PRIVATE/"final")
        if mode == "week10":
            self.public, self.private = self.public/"study_v1", self.private/"study_v1"
    def get(self, n, name, private=False):
        return pd.read_csv((self.private if private else self.public)/f"task{n}"/f"{name}.csv", float_precision="round_trip")

def paired(d, a, b, mask=None):
    m = np.ones(len(d.y), bool) if mask is None else mask
    return float(abs(a-d.y)[m].mean()-abs(b-d.y)[m].mean())

def build(mode):
    d, src = sample(), Source(mode)
    y, w, dec = d.y, d.w, d.dec
    oof = src.get(7, "oof", True).set_index("source_row_id").loc[d.x.index]
    p = {c: oof[c].to_numpy() for c in oof if c != "fold"}
    choice = src.get(7, "inner_choices")
    first = choice[choice.plan == "primary"].set_index(["scope", "arm"])
    main = choice[(choice.plan == "primary") & (choice.scope == 0) & choice.joint].arm.iloc[0]
    fam = main.split("_")[0]
    raw2 = fam+"_raw_L2"
    s = {a: scores(d, q) for a, q in p.items()}
    err = {a: abs(q-y) for a, q in p.items()}
    severe = {a: q <= .7*y for a, q in p.items()}
    order = np.lexsort((d.x.index.to_numpy(), -y))
    top = np.zeros(len(y), bool); top[order[:220]] = True
    high = dec == 10
    x = d.x.reset_index(drop=True)
    tech = "Technicians and Associate Professionals"
    ind, occ = x.Industry_Section.to_numpy(), x.Occupation_Group.to_numpy()
    group = (ind == "C") & (occ == tech)
    check(group.sum() == 805 and (group & high).sum() == 54, "Manufacturing technicians")
    T, N = {}, dict(mode=mode, main=main)

    # 4.9, 4.10, A.1, C.11
    order4 = [f+"_log_L1" for f in ("CatBoost", "LightGBM", "XGBoost")]
    T["4.9"] = [[label, rm(s[a]["mae_rm"]), rm(s[a]["rmse_rm"]), rm(s[a]["r2"], 3), rm(s[a]["bias_rm"])]
                for label, a in [("Training median", "Training_median"), ("Additive regression", LIN1)]+[(a.split("_")[0], a) for a in order4]]
    T["4.10"] = [[rm(s[fam+"_"+k][c]) for c in ("mae_rm", "rmse_rm", "bias_rm", "d10_mae_rm")] for k in FOUR]
    T["A.1"] = [[rm(s[f+"_"+k]["mae_rm"]), rm(s[f+"_"+k]["rmse_rm"]), rm(s[f+"_"+k]["r2"], 3), rm(s[f+"_"+k]["bias_rm"]), rm(s[f+"_"+k]["d10_mae_rm"])]
                for f in FAMILY for k in FOUR]
    ybar = np.average(y, weights=w)
    def weighted(a):
        e = p[a]-y
        return [np.average(abs(e), weights=w), np.sqrt(np.average(e**2, weights=w)),
                1-np.sum(w*e**2)/np.sum(w*(y-ybar)**2), np.average(e, weights=w)]
    W = {a: weighted(a) for a in p}
    line = lambda a: [rm(W[a][0]), rm(W[a][1]), rm(W[a][2], 3), rm(W[a][3])]
    T["C.11"] = [line("Training_median")]+[line(f+"_"+k) for f in FAMILY for k in FOUR]+[line(RULE)]
    N["all_scores"] = {a: {k: float(v) for k, v in q.items()} for a, q in s.items()}
    N["weighted_scores"] = {a: [float(v) for v in q] for a, q in W.items()}

    # Differences with intervals, and who is closer
    N["pairs"] = {}
    for a in [LIN1, *[q for q in order4 if q != main], RULE, raw2, "Training_median"]:
        c = compare(d, p[a], p[main]); c["main_closer"] = int((err[main] < err[a]).sum()); c["other_closer"] = int((err[main] > err[a]).sum())
        N["pairs"][a] = c
    N["log_gain"] = {f: dict(L2=s[f+"_raw_L2"]["mae_rm"]-s[f+"_log_L2"]["mae_rm"], L1=s[f+"_raw_L1"]["mae_rm"]-s[f+"_log_L1"]["mae_rm"]) for f in FAMILY}
    N["loss_gain"] = {f: dict(raw=s[f+"_raw_L2"]["mae_rm"]-s[f+"_raw_L1"]["mae_rm"], log=s[f+"_log_L2"]["mae_rm"]-s[f+"_log_L1"]["mae_rm"]) for f in FAMILY}
    N["median_ape_pct"] = {a: float(100*np.median(err[a]/y)) for a in (LIN1, main)}

    # 4.12, 4.13, D.2
    win = choice[(choice.plan == "primary") & choice.joint].set_index("scope")
    fold = lambda a, k: float(err[a][d.fold == k].mean())
    T["4.12"] = [[str(k), win.arm[k].split("_")[0], n0(win["rounds"][k]), rm(win.inner_mae_rm[k]), rm(fold(RULE, k)), rm(fold(main, k))] for k in OUTER]
    N["inner_winners"] = {int(k): dict(arm=win.arm[k], draw=int(win.draw[k]), rounds=int(win["rounds"][k]), inner=float(win.inner_mae_rm[k]),
                          params=json.loads(win.params[k])) for k in (*OUTER, 0)}
    N["inner_log_L1"] = {int(k): {a: float(first.loc[(k, a), "inner_mae_rm"]) for a in order4} for k in (0, *OUTER)}
    N["main_settings"] = {int(k): dict(draw=int(first.loc[(k, main), "draw"]), rounds=int(first.loc[(k, main), "rounds"]),
                          params=json.loads(first.loc[(k, main), "params"])) for k in (0, *OUTER)}
    N["at_round_limit"] = first[(first.at_upper) & (first.index.get_level_values("scope") > 0)].index.get_level_values("arm").value_counts().to_dict()
    N["plans"] = {c[6:]: dict(mae=s[c]["mae_rm"], rmse=s[c]["rmse_rm"], r2=s[c]["r2"],
                  winners={int(q.scope): [q.arm, int(q.draw), int(q.rounds)] for q in choice[(choice.plan == c[6:]) & choice.joint].itertuples()})
                  for c in p if c.startswith("joint_")}
    T["D.2"] = [[str(k) if k else "All", win.arm[k].split("_")[0], str(int(win.draw[k])), n0(win["rounds"][k]),
                 rm(json.loads(win.params[k]).get("learning_rate", np.nan), 5), rm(win.inner_mae_rm[k])] for k in (*OUTER, 0)]

    # 4.14 and Section 4.7.1
    sq = err[main]**2
    low = ~high
    def tail(m):
        e = err[main][m]
        return [n0(m.sum()), rm(e.mean()), rm(np.sqrt((e**2).mean())), pc(100*e.sum()/err[main].sum()), pc(100*(e**2).sum()/sq.sum())]
    T["4.14"] = [tail(m) for m in (low, high & ~top, top, np.ones(len(y), bool))]
    N["tail"] = dict(error_quantiles={q: float(np.quantile(err[main], q/100)) for q in (50, 90, 99)}, top_mean_pay=float(y[top].mean()),
        top_mean_forecast=float(p[main][top].mean()), top_severe=int(severe[main][top].sum()), severe_all=int(severe[main].sum()),
        severe_high=int(severe[main][high].sum()), severe_6_to_9=int(severe[main][(dec >= 6) & (dec <= 9)].sum()),
        rmse_without_top=float(np.sqrt(sq[~top].mean())), top_share_by_fold=[float(100*sq[top & (d.fold == k)].sum()/sq[d.fold == k].sum()) for k in OUTER],
        top_n_by_fold=[int((top & (d.fold == k)).sum()) for k in OUTER],
        rule_top_share=float(100*(err[RULE]**2)[top].sum()/(err[RULE]**2).sum()))

    # 4.7.2, C.6, A.2: raw L2 to the main objective
    N["raw2_to_main"] = dict(low90=paired(d, p[main], p[raw2], low), high10=paired(d, p[main], p[raw2], high),
        mse_low=float((sq-err[raw2]**2)[low].sum()/len(y)), mse_high=float((sq-err[raw2]**2)[high].sum()/len(y)),
        severe_high={k: int(severe[fam+"_"+k][high].sum()) for k in FOUR})
    def cross(m):
        a, b = severe[raw2][m], severe[main][m]
        return [n0(m.sum()), n0((a & b).sum()), n0((a & ~b).sum()), n0((~a & b).sum()), n0((~a & ~b).sum())]
    T["C.6"] = [cross(high), cross(high & group), cross(top)]
    T["A.2"] = []
    for k in OUTER:
        m = d.fold == k
        r = lambda a: float(np.sqrt((err[a][m]**2).mean()))
        T["A.2"].append([str(k), n0((top & m).sum()), rm(err[main][m].mean()), rm(r(main)), pc(100*sq[top & m].sum()/sq[m].sum()),
                         rm(err[main][m].mean()-err[raw2][m].mean()), rm(r(main)-r(raw2))])

    # 4.15, C.7, C.8
    rank = src.get(9, "deciles"); rank = rank[rank["view"] == "selected"]
    cuts = np.quantile(p[main], np.linspace(0, 1, 11)[1:-1])
    fdec = 1+np.searchsorted(cuts, p[main], side="left")
    found = fdec == 10
    bias = p[main]-y
    T["4.15"] = [[n0(m.sum()), n0(severe[main][m].sum()), rm(err[main][m].mean()), rm(bias[m].mean())] for m in (high & found, high & ~found, ~high & found)]
    def dectable(g):
        return [[f"{i} ({n0((g == i).sum())})", rm(y[g == i].mean()), rm(p[main][g == i].mean()), rm(err[main][g == i].mean()),
                 rm(np.sqrt(sq[g == i].mean())), rm(bias[g == i].mean()), n0(severe[main][g == i].sum())] for i in range(1, 11)]
    T["C.7"], T["C.8"] = dectable(dec), dectable(fdec)
    N["ranking"] = dict(lowest_high_pay=float(y[high].min()), lowest_high_forecast=float(p[main][found].min()),
        at_or_below_pct=[float(100*(bias[fdec == i] >= 0).mean()) for i in range(1, 11)], mean_forecast=float(p[main].mean()), mean_pay=float(y.mean()))
    rcuts = np.quantile(p[RULE], np.linspace(0, 1, 11)[1:-1]); rfound = 1+np.searchsorted(rcuts, p[RULE], side="left") == 10
    N["rule_tail"] = dict(severe_high=int(severe[RULE][high].sum()), severe_high_not_found=int((severe[RULE] & high & ~rfound).sum()))

    # 4.16, C.1 to C.5, C.9
    age = pd.cut(x.Age, [14, 24, 34, 44, 54, 64], labels=False).to_numpy()
    def pair_rows(masks):
        return [[n0(m.sum()), rm(np.median(y[m])), rm(err[LIN1][m].mean()), rm(err[main][m].mean()), rm(err[LIN1][m].mean()-err[main][m].mean())] for m in masks]
    eq = lambda c, values: [(x[c] == v).to_numpy() for v in values]
    occs = list(dict.fromkeys(P_labels("occupation"))); inds = sorted(set(ind))
    occs = [o for o in occs if (occ == o).any()]
    T["C.1"] = pair_rows([age == i for i in range(5)]+eq("Sex", (1, 2))+eq("Marital_Status", (1, 2, 3, 4))+eq("Educational_Attainment", (1, 2, 3, 4)))
    T["C.2"] = pair_rows(eq("Strata", (1, 2))+eq("Ethnic_Group", (1, 2, 3, 4)))
    T["C.3"] = pair_rows(eq("State", range(1, 17)))
    T["C.4"] = pair_rows(eq("Occupation_Group", occs))
    T["C.5"] = pair_rows(eq("Industry_Section", inds))
    N["group_order"] = dict(occupation=occs, industry=inds)
    def saving(m):
        a, b = err[LIN1][m].mean(), err[main][m].mean()
        return [n0(m.sum()), rm(a), rm(b), rm(a-b), pc(100*(a-b)/a)]
    T["4.16"] = [saving(m) for m in eq("Strata", (2, 1))+eq("Sex", (2, 1))+[ind == "C"]+[occ == o for o in ("Managers", "Professionals", "Elementary Occupations")]]
    sub = src.get(9, "subgroups"); sub = sub[sub["view"] == "selected"]
    T["C.9"] = [[q.group, n0(q.rows), rm(q.mae_rm), rm(q.rmse_rm), rm(q.bias_rm)] for dim in ("Sex", "Residence", "Ethnic group", "State", "Occupation", "Industry")
                for q in sub[sub.dimension == dim].itertuples()]
    every = eq("Sex", (1, 2))+eq("Strata", (1, 2))+eq("Ethnic_Group", (1, 2, 3, 4))+eq("State", range(1, 17))+[occ == o for o in occs]+[ind == i for i in inds]
    N["groups"] = dict(number=len(every), improved=int(sum(paired(d, p[LIN1], p[main], m) > 0 for m in every)), negative_bias=int((sub.bias_rm < 0).sum()))

    # 4.17, D.3
    pairs = src.get(9, "pairs_selected", True)
    matched = np.zeros(len(y), bool); matched[pairs.case_pos.to_numpy(int)] = True
    bad = high & severe[main]
    T["4.17"] = [[n0(m.sum()), rm(np.median(y[m])), n0((m & top).sum()), pc(100*sq[m].sum()/sq.sum())] for m in (matched, bad & ~matched)]
    count = src.get(9, "pair_counts"); count = count[count["view"] == "selected"]
    T["D.3"] = [[str(q.fold), n0(q.high_n), n0(q.severe_n), n0(q.close_n), n0(q.pairs), n0(q.unmatched_severe), n0(q.unmatched_close), f"{q.max_gap_pct:.3f}%"] for q in count.itertuples()]
    other = src.get(9, "pairs_joint", True)
    N["matching"] = dict(pairs=len(pairs), pay_gap=float((pairs.case_actual-pairs.control_actual).mean()), forecast_gap=float((pairs.case_forecast-pairs.control_forecast).mean()),
        rule_pairs=len(other), rule_pairs_shared=len(set(zip(pairs.case_pos, pairs.control_pos)) & set(zip(other.case_pos, other.control_pos))),
        contributions={q.feature: float(q.case_minus_control_rm) for q in src.get(9, "matched_contributions").query("view == 'selected'").itertuples()})

    # Shapley values: D.4 and Section 4.9
    f = src.get(9, "feature_contributions"); f = f[f["view"] == "selected"].sort_values("mean_abs_rm", ascending=False)
    T["D.4"] = [[q.feature.replace("_", " "), rm(q.mean_abs_rm), rm(q.mean_rm), rm(q.median_rm), pc(q.positive_pct)] for q in f.itertuples()]
    q = src.get(9, "pair_interactions"); q = q[q["view"] == "selected"].sort_values("mean_abs_rm", ascending=False)
    N["interactions"] = [[a, b, float(v)] for a, b, v in zip(q["first"], q["second"], q.mean_abs_rm)][:8]
    N["interaction_rank_industry_occupation"] = 1+[{a, b} == {"Occupation_Group", "Industry_Section"} for a, b in zip(q["first"], q["second"])].index(True)
    lev = src.get(9, "feature_levels"); lev = lev[(lev["view"] == "selected") & lev.feature.isin(["Age", "Educational_Attainment"])]
    N["levels"] = [[a, str(b), int(n), float(v)] for a, b, n, v in zip(lev.feature, lev.level, lev.n, lev.mean_rm)]

    # Task 8: 4.18, C.10, 4.19, 4.20, duplicates
    alt = src.get(8, "oof", True).set_index("source_row_id").loc[d.x.index]
    smear = [p[fam+"_log_L2"], alt[fam+"_log_L2_global"].to_numpy(), alt[fam+"_log_L2_conditional"].to_numpy()]
    T["4.18"] = [[rm(q[c]) for c in ("mae_rm", "rmse_rm", "bias_rm", "d10_mae_rm")] for q in (scores(d, z) for z in smear)]
    T["C.10"] = [[f"{i} ({n0((dec == i).sum())})"]+[rm(abs(z-y)[dec == i].mean()) for z in smear]+[rm((z-y)[dec == i].mean()) for z in smear] for i in range(1, 11)]
    N["smearing"] = dict(mae_change_by_decile=[float((abs(smear[2]-y)-abs(smear[0]-y))[dec == i].mean()) for i in range(1, 11)],
                         rmse_change=scores(d, smear[2])["rmse_rm"]-scores(d, smear[0])["rmse_rm"], mae_change=scores(d, smear[2])["mae_rm"]-scores(d, smear[0])["mae_rm"])
    T["4.19"] = [[rm(s[a]["mae_rm"]), rm(W[a][0]), rm(W[a][0]-s[a]["mae_rm"])] for a in (LIN1, "XGBoost_log_L1", "CatBoost_log_L1", "LightGBM_log_L1", RULE)]
    st = src.get(8, "state_weight_detail"); st = st[st.training == "equal"].set_index("state_code")
    T["4.20"] = [[pc(100*st.sample_share[k]), pc(100*st.survey_share[k]), rm(st.equal_mae_rm[k]), rm(st.state_mix_rm[k]), rm(st.within_state_rm[k])] for k in (1, 5, 10, 13, 14)]
    whole = s[RULE]["mae_rm"]
    N["weights"] = dict(decomposition=src.get(8, "weight_decomposition").to_dict("records"),
        centred_mix={k: float((st.survey_share[k]-st.sample_share[k])*(st.equal_mae_rm[k]-whole)) for k in (10, 13)})
    g = src.get(8, "pooled_sensitivity")
    N["sensitivity"] = g[g.analysis != "cross_fit_log_L2"][["analysis", "reference", "variant", "mae_rm", "rmse_rm", "weighted_mae_rm", "delta_mae_rm"]].to_dict("records")

    # 4.21, C.12, 4.22
    cell = pd.DataFrame(dict(i=ind, o=occ, high=high, bad=bad)).groupby(["i", "o"], observed=True).agg(n=("high", "size"), high=("high", "sum"), bad=("bad", "sum")).reset_index()
    some = cell[cell.high > 0].copy(); some["share"] = some.high/some.n; some["rate"] = some.bad/some.high
    T["4.21"] = []
    for a, b in ((0, .1), (.1, .2), (.2, .4), (.4, 1.01), (0, 1.01)):
        z = some[(some.share >= a) & (some.share < b)]
        T["4.21"].append([n0(len(z)), n0(z.n.sum()), n0(z.high.sum()), n0(z.bad.sum()), pc(100*z.bad.sum()/z.high.sum())])
    five = some[some.high >= 5]
    rho = lambda a, b: float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    N["bands"] = dict(cells=len(five), rate_and_share=rho(five.rate, five.share), rate_and_size=rho(five.rate, five.n))
    big = some[some.high >= 20].sort_values(["high", "n"], ascending=[False, True], kind="stable")
    T["C.12"] = [[q.i, q.o, n0(q.n), n0(q.high), pc(100*q.share), n0(q.bad), pc(100*q.rate)] for q in big.itertuples()]
    N["C.12"] = dict(groups=len(big), high=int(big.high.sum()), bad=int(big.bad.sum()))
    m54, m751 = group & high, group & ~high
    T["4.22"] = [[rm(err[a][group].mean()), rm(err[a][m751].mean()), rm(err[a][m54].mean()), rm(np.median(p[a][m54]))] for a in (LIN1, main, raw2, RULE)]
    N["technicians"] = dict(median_forecast=float(np.median(p[main][group])), in_highest_forecast_decile=int((found & m54).sum()),
                            severe_linear=int(severe[LIN1][m54].sum()))

    # Supplementary experiments against this main model
    N["profiles"] = limits(d, pd.DataFrame({k: p[a] for k, a in (("Training_median", "Training_median"), (LIN1, LIN1), ("XGBoost_log_L1", main))}), np.arange(len(y)), "all") + \
        limits(d, pd.DataFrame({k: p[a] for k, a in (("Training_median", "Training_median"), (LIN1, LIN1), ("XGBoost_log_L1", main))}), np.sort(np.unique(d.exact, return_index=True)[1]), "one copy")
    N["interaction_equations"] = {}
    for name in ("exp2", "exp2b"):
        file = B.PRIVATE/f"{name}_predictions.csv"
        if file.exists():
            t = pd.read_csv(file, float_precision="round_trip").set_index("source_row_id").loc[d.x.index]
            for c in t.columns.drop("fold"):
                if c in ("Linear_log_L1",) or c in BOOST:
                    continue
                q = t[c].to_numpy()
                gap = s[LIN1]["mae_rm"]-s[main]["mae_rm"]
                N["interaction_equations"][c] = dict(mae=float(abs(q-y).mean()), share_pct=float(100*(s[LIN1]["mae_rm"]-abs(q-y).mean())/gap),
                                                     to_main=compare(d, q, p[main]), from_additive=compare(d, p[LIN1], q))
    return T, N

def P_labels(name):
    return [label for _, _, label in P["crosswalk"][name]]

def clean(v):
    if isinstance(v, dict): return {str(a): clean(b) for a, b in v.items()}
    if isinstance(v, (list, tuple)): return [clean(b) for b in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (float, np.floating)): return round(float(v), 6)
    return v

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("week10", "final"), default="final")
    mode = parser.parse_args().mode
    T, N = build(mode)
    for name, value in (("tables", T), ("numbers", N)):
        write(B.PUBLIC/f"thesis_{name}_{mode}.json", json.dumps(clean(value), ensure_ascii=False, indent=1))
    print(f"主模型 {N['main']}，{len(T)} 张表。结果在 {B.PUBLIC}/thesis_tables_{mode}.json 和 thesis_numbers_{mode}.json")

if __name__ == "__main__":
    main()
