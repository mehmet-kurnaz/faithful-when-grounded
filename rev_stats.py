"""
rev_stats.py  --  tables for the revised manuscript
===================================================
Reads whatever revision outputs exist and writes CSV tables to
results/xai_rev/tables/. Sections that have no input yet are skipped.

Statistics. The dataset is the unit of analysis: metrics are first averaged
within (dataset, classifier) and then over the two classifiers, giving one
value per dataset, so the two classifiers of a dataset are never counted as
independent observations. Paired condition contrasts use the Wilcoxon
signed-rank test over datasets, Holm correction within each table, the
rank-biserial correlation as effect size, and a percentile bootstrap over
datasets (10,000 resamples) for the 95 % CI of the mean difference.
"""

import os
import glob
import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, t as t_dist

import xai_config as C
import ucr_semantics as U
from rev_common import REV

T = REV["tables"]
METRICS = ["faith_gain", "faith_percentile", "flip", "iou_attr", "claim_accuracy"]
# sim_gain of stage 6 is superseded by rev_simulatability.py (corrected label mask)
EXT = set(U.dataset_names("ext"))
COND = ["raw", "attr", "evidence", "evidence_random"]
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------
def dataset_level(df, metric, by):
    """mean over instances -> (dataset, model) -> mean over models -> dataset."""
    g = df.groupby(["dataset", "model"] + by)[metric].mean().reset_index()
    return g.groupby(["dataset"] + by)[metric].mean().reset_index()


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci(d, n=10_000):
    if len(d) < 2:
        return (np.nan, np.nan)
    m = RNG.choice(d, (n, len(d)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx] * (ok.sum() - np.arange(ok.sum()))
    q = np.minimum(1, np.maximum.accumulate(q))
    tmp = np.empty_like(q); tmp[idx] = q
    out[ok] = tmp
    return out


def paired(df, metric, by, a, b, extra=None):
    """Contrast level a vs b of column `by` at the dataset level."""
    w = dataset_level(df, metric, [by]).pivot(index="dataset", columns=by, values=metric)
    if a not in w or b not in w:
        return None
    d = (w[a] - w[b]).dropna().values
    if len(d) < 3:
        return None
    try:
        p = wilcoxon(d).pvalue
    except ValueError:
        p = np.nan
    lo, hi = boot_ci(d)
    return {**(extra or {}), "metric": metric, "contrast": f"{a} - {b}", "n_datasets": len(d),
            "mean_a": float(w[a].mean()), "mean_b": float(w[b].mean()),
            "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
            "rank_biserial": rank_biserial(d), "p": p}


def finish(rows, name):
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].values)
    df.round(4).to_csv(os.path.join(T, name), index=False)
    print(f"  wrote {name} ({len(df)} rows)")
    return df


def load_main():
    p = os.path.join(C.DIRS["stage6"], "ALL_EXPLANATION_EVAL.csv")
    if not os.path.exists(p):
        p = os.path.join(C.RESULTS_ROOT, "ALL_EXPLANATION_EVAL.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


# ---------------------------------------------------------------------
def scopes(df, folds=True):
    """Dataset groups: original 22 (core), 23 added (ext), all 45, all at resample 0;
    plus core over every explain resample (core_folds), the main result of the paper."""
    f0 = df[df.fold == 0]
    out = [("core", f0[~f0.dataset.isin(EXT)], 1), ("ext", f0[f0.dataset.isin(EXT)], 1), ("all", f0, 1)]
    if folds:
        core = df[~df.dataset.isin(EXT)]
        out.append(("core_folds", core, core.fold.nunique()))
    return [(n, g, k) for n, g, k in out if len(g)]


def condition_contrasts(ev):
    """Table: condition effects per explainer and scope, dataset as unit. With several
    resamples a dataset's value is its mean over resamples (and classifiers)."""
    rows = []
    pairs = [("evidence", "raw"), ("evidence", "evidence_random"), ("evidence", "attr"),
             ("attr", "raw"), ("evidence_random", "raw")]
    for scope, sev, k in scopes(ev):
        for llm, g in sev[sev.condition.isin(COND)].groupby("llm"):
            nf = g.fold.nunique()
            for m in METRICS:
                if m not in g or g[m].notna().sum() == 0:
                    continue
                for a, b in pairs:
                    r = paired(g, m, "condition", a, b, {"scope": scope, "n_folds": nf, "llm": llm})
                    if r:
                        rows.append(r)
    return finish(rows, "T_condition_contrasts_dataset_level.csv")


def relay_ratio(ev):
    """Explainer faithfulness relative to the evidence-region reference, per dataset and scope."""
    rows = []
    for scope, sev, _ in scopes(ev):
        ref = dataset_level(sev[sev.condition == "attribution_regions"], "faith_gain", [])
        ref = ref.set_index("dataset")["faith_gain"]
        for llm, g in sev[sev.condition == "evidence"].groupby("llm"):
            v = dataset_level(g, "faith_gain", []).set_index("dataset")["faith_gain"]
            r_ = ref.reindex(v.index)
            lo, hi = boot_ci((v / r_).dropna().values)
            rows.append({"scope": scope, "n_folds": g.fold.nunique(), "llm": llm,
                         "explainer_gain": v.mean(), "reference_gain": r_.mean(),
                         "ratio_of_means": v.mean() / r_.mean(), "ratio_ci_low": lo,
                         "ratio_ci_high": hi, "n_datasets": len(v)})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(T, "T_relay_ratio.csv"), index=False)
    print("  wrote T_relay_ratio.csv")


def explainer_contrasts(ev):
    """Pairs of explainers within each condition (incl. template and the size pair);
    original datasets, resample 0, where all five explainers were run."""
    ev = ev[(ev.fold == 0) & ev.condition.isin(COND) & ~ev.dataset.isin(EXT)]
    llms = sorted(ev.llm.unique())
    rows = []
    for cond, g in ev.groupby("condition"):
        for a, b in itertools.combinations(llms, 2):
            for m in METRICS:
                if m in g and g[m].notna().any():
                    r = paired(g, m, "llm", a, b, {"condition": cond})
                    if r:
                        rows.append(r)
    return finish(rows, "T_explainer_contrasts.csv")


def multi_fold(ev):
    """Means over explain folds with a t-interval across folds (roadmap #1)."""
    ev = ev[~ev.dataset.isin(EXT)]          # only the original datasets have several resamples
    if ev.fold.nunique() < 2:
        return
    rows = []
    for (llm, cond), g in ev[ev.condition.isin(COND + ["attribution_regions"])].groupby(["llm", "condition"]):
        for m in METRICS:
            if m not in g or g[m].notna().sum() == 0:
                continue
            per_fold = g.groupby(["fold", "dataset", "model"])[m].mean().groupby("fold").mean()
            k = len(per_fold)
            se = per_fold.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
            h = t_dist.ppf(0.975, k - 1) * se if k > 1 else np.nan
            rows.append({"llm": llm, "condition": cond, "metric": m, "n_folds": k,
                         "mean": per_fold.mean(), "ci_low": per_fold.mean() - h,
                         "ci_high": per_fold.mean() + h,
                         "fold_values": " ".join(f"{v:.3f}" for v in per_fold.values)})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(T, "T_multifold.csv"), index=False)
    print("  wrote T_multifold.csv")


def fills():
    p = os.path.join(REV["fills"], "ALL.csv")
    if not os.path.exists(p):
        return
    f = pd.read_csv(p)
    rows = []
    for (fill, llm, cond), g in f.groupby(["fill", "llm", "condition"]):
        v = dataset_level(g, "faith_gain", []).faith_gain.values
        lo, hi = boot_ci(v)
        top20 = (g.faith_percentile_20 >= 0.95)
        top = (g.faith_percentile >= 0.95)
        rows.append({"fill": fill, "llm": llm, "condition": cond, "faith_gain": v.mean(),
                     "ci_low": lo, "ci_high": hi,
                     "percentile": g.faith_percentile.mean(),
                     "percentile_20draws": g.faith_percentile_20.mean(),
                     "share_ge95_20draws": top20.mean(), "share_ge95": top.mean(),
                     "status_changed": (top20 != top)[g.faith_percentile.notna()].mean(),
                     "flip": g.flip.mean()})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(T, "T_fills.csv"), index=False)
    print("  wrote T_fills.csv")
    rows = []
    for (fill, llm), g in f[f.condition.isin(COND)].groupby(["fill", "llm"]):
        for a, b in [("evidence", "raw"), ("evidence", "evidence_random")]:
            r = paired(g, "faith_gain", "condition", a, b, {"fill": fill, "llm": llm})
            if r:
                rows.append(r)
    finish(rows, "T_fills_contrasts.csv")


def ablation():
    p = os.path.join(REV["eval_ablation"], "ALL.csv")
    if not os.path.exists(p):
        return
    a = pd.read_csv(p)
    ev = load_main()
    if ev is not None:
        a = pd.concat([a, ev[(ev.fold == 0) & ev.condition.isin(["evidence", "attribution_regions"])
                             & ev.llm.isin(a.llm.unique())]], ignore_index=True)
    cols = ["faith_gain", "faith_percentile", "iou_attr", "claim_accuracy"]
    tab = a.groupby(["llm", "model", "condition"])[cols].mean().round(4)
    tab.to_csv(os.path.join(T, "T_ablation.csv"))
    rows = []
    for llm, g in a.groupby("llm"):
        for c in ["ev_regions_only", "ev_no_nun", "ev_no_proto", "ev_no_shapelets"]:
            for m in cols:
                r = paired(g, m, "condition", "evidence", c, {"llm": llm})
                if r:
                    rows.append(r)
    finish(rows, "T_ablation_contrasts.csv")


def simulatability():
    """Simulatability with the corrected label mask (rev_simulatability.py).
    j1 = GPT-4o-mini for every explainer; j2 = Mistral Medium, run for GPT-OSS-120B only,
    so j2 columns of other explainers are ignored. Gain = judge accuracy with minus
    without the explanation. LAS = mean of the gain over leaking and non-leaking
    explanations (text-only judge right / wrong)."""
    p = os.path.join(REV["sim"], "ALL.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    if "j2_expl" in s:
        s.loc[s.llm != "gpt-oss-120b", ["j2_noexpl", "j2_expl"]] = np.nan
    s["gain_j1"] = s.j1_expl - s.j1_noexpl
    s["gain_j2"] = s.j2_expl - s.j2_noexpl if "j2_expl" in s else np.nan
    s["gain_stripped"] = s.j1_stripped - s.j1_noexpl
    rows, tests = [], []
    for scope, ss, _ in scopes(s, folds=False):
        for (llm, cond), g in ss.groupby(["llm", "condition"]):
            g1 = g.dropna(subset=["j1_noexpl", "j1_expl", "j1_text_only"])
            leak = g1.j1_text_only == 1
            las = np.nanmean([g1.gain_j1[leak].mean() if leak.any() else np.nan,
                              g1.gain_j1[~leak].mean() if (~leak).any() else np.nan])
            r = {"scope": scope, "llm": llm, "condition": cond, "n": len(g1),
                 "n_datasets": g1.dataset.nunique(),
                 "j1_noexpl": g1.j1_noexpl.mean(), "j1_expl": g1.j1_expl.mean(),
                 "gain_j1": g1.gain_j1.mean(),                      # instances (Table 8)
                 "gain_j1_datasets": dataset_level(g1, "gain_j1", []).gain_j1.mean(),
                 "leak_rate": leak.mean(), "LAS": las,
                 "gain_stripped": g1.gain_stripped.mean(),
                 "stripped_text_share": g1.stripped_frac.mean()}
            g2 = g.dropna(subset=["j2_noexpl", "j2_expl"]) if "j2_expl" in g else g.iloc[:0]
            if len(g2):
                r.update({"n_j2": len(g2), "n_datasets_j2": g2.dataset.nunique(),
                          "j2_noexpl": g2.j2_noexpl.mean(), "j2_expl": g2.j2_expl.mean(),
                          "gain_j2": g2.gain_j2.mean(),
                          "gain_j2_datasets": dataset_level(g2, "gain_j2", []).gain_j2.mean()})
            rows.append(r)
        for judge in ("j1", "j2"):
            col = f"gain_{judge}"
            for llm, g in ss.dropna(subset=[col]).groupby("llm"):
                # gain against zero, per condition
                for cond, gc in g.groupby("condition"):
                    d = dataset_level(gc, col, []).set_index("dataset")[col].dropna().values
                    if len(d) < 3:
                        continue
                    try:
                        pv = wilcoxon(d).pvalue
                    except ValueError:
                        pv = np.nan
                    lo, hi = boot_ci(d)
                    tests.append({"scope": scope, "judge": judge, "llm": llm, "metric": col,
                                  "contrast": f"{cond} - no explanation", "n_datasets": len(d),
                                  "diff": d.mean(), "ci_low": lo, "ci_high": hi,
                                  "rank_biserial": rank_biserial(d), "p": pv})
                for a_, b_ in [("evidence", "evidence_random"), ("evidence", "raw")]:
                    r = paired(g, col, "condition", a_, b_, {"scope": scope, "judge": judge, "llm": llm})
                    if r:
                        tests.append(r)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(T, "T_simulatability.csv"), index=False)
    print("  wrote T_simulatability.csv")
    finish(tests, "T_simulatability_tests.csv")


def downsample():
    p = os.path.join(REV["eval_downsample"], "ALL.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d[["cond", "pts"]] = d.condition.str.split("@", expand=True)
    ev = load_main()
    if ev is not None:
        base = ev[(ev.fold == 0) & ev.llm.isin(d.llm.unique()) & ev.condition.isin(d.cond.unique())].copy()
        base["cond"], base["pts"] = base.condition, "64"
        d = pd.concat([d, base], ignore_index=True)
    cols = ["faith_gain", "faith_percentile", "iou_attr", "claim_accuracy"]
    d.groupby(["llm", "cond", "pts"])[cols].mean().round(4).to_csv(os.path.join(T, "T_downsample.csv"))
    d["long"] = d.series_length > 512 if "series_length" in d else False
    d.groupby(["llm", "cond", "pts", "long"])[cols].mean().round(4).to_csv(
        os.path.join(T, "T_downsample_by_length.csv"))
    print("  wrote T_downsample*.csv")


def copy_tables():
    """Small result files of the other scripts, summarised."""
    pairs = [(os.path.join(REV["claims"], "tolerance_sweep.csv"), "T_claims_tolerance.csv"),
             (os.path.join(REV["claims"], "kappa.csv"), "T_claims_kappa.csv"),
             (os.path.join(REV["claims"], "agreement_by_type.csv"), "T_claims_by_type.csv"),
             (os.path.join(REV["select"], "selection.csv"), "T_attribution_selection.csv")]
    for src, dst in pairs:
        if os.path.exists(src):
            pd.read_csv(src).to_csv(os.path.join(T, dst), index=False)
            print(f"  wrote {dst}")
    p = os.path.join(REV["metrics"], "ALL.csv")
    if os.path.exists(p):
        m = pd.read_csv(p)
        cols = [c for c in m if c.startswith(("aopc", "abpc", "ins_", "single"))]
        m.groupby(["model", "method"])[cols].mean().round(4).to_csv(os.path.join(T, "T_metric_robustness.csv"))
        print("  wrote T_metric_robustness.csv")
    for part in ("alpha", "resamples"):
        p = os.path.join(REV["stability"], f"{part}.csv")
        if os.path.exists(p):
            s = pd.read_csv(p)
            key = "log10_alpha" if part == "alpha" else "model"
            s.groupby(key)[[c for c in s if c not in ("dataset", "model", "instance", "factor", "alpha",
                                                       "log10_alpha", "fold_other", "alpha_cv")]].mean().round(4) \
             .to_csv(os.path.join(T, f"T_stability_{part}.csv"))
            print(f"  wrote T_stability_{part}.csv")


if __name__ == "__main__":
    ev = load_main()
    if ev is not None:
        condition_contrasts(ev)
        relay_ratio(ev)
        explainer_contrasts(ev)
        multi_fold(ev)
    fills(); ablation(); simulatability(); downsample(); copy_tables()
    print(f"\n=== TABLES IN {T} ===")
