"""
stage7_report.py  --  STAGE 7: TABLES, STATISTICS, FIGURES
==========================================================
Produces the paper's result tables (CSV + LaTeX) and figures:

  T1  accuracy of the explained classifiers (+ average ranks, Wilcoxon)
  T2  attribution faithfulness per model x method (AOPC gain, ABPC),
      Wilcoxon vs random, robustness over fill strategies
  T3  LLM explanation quality per LLM x condition:
      claim accuracy, faithfulness gain/percentile, IoU, simulatability gain
      + Friedman test over conditions and Holm-corrected pairwise Wilcoxon
  T4  T3 restricted to MISCLASSIFIED instances (does the explanation track the
      model rather than the ground truth?)
  F1  mean deletion curves (MoRF / LeRF / random) per method
  F2  example explanations: series, attribution, LLM regions per condition

Statistics are done over "units" = (dataset, model) means, not over instances,
so datasets with many explained instances do not dominate.
"""

import os
import glob
import json
import itertools
import warnings
warnings.filterwarnings("ignore")   # RDST nan->0 notices, keras optimizer-restore notices
import numpy as np
import pandas as pd
from scipy import stats

import xai_config as C

OUT = C.DIRS["stage7"]


def to_latex(df, path, caption="", fmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}",
             "\\begin{tabular}{" + "l" * (df.index.nlevels) + "r" * len(cols) + "}", "\\toprule",
             " & ".join([str(n or "") for n in df.index.names] + [str(c) for c in cols]) + " \\\\",
             "\\midrule"]
    for idx, row in df.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        cells = [str(i).replace("_", "\\_") for i in idx]
        cells += [fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                  else str(v).replace("_", "\\_") for v in row.values]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, (m - rank) * p[j])
        adj[j] = min(1.0, running)
    return adj


def wilcoxon_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.allclose(a[ok], b[ok]):
        return np.nan
    return float(stats.wilcoxon(a[ok], b[ok]).pvalue)


# ---------------------------------------------------------------------
def table1_accuracy():
    p = os.path.join(C.DIRS["stage1"], "ALL_DATASETS_CLASSIFIERS.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    piv = s.pivot(index="dataset", columns="model", values="mean_acc")
    summary = pd.DataFrame({"mean_acc": piv.mean(), "avg_rank": piv.rank(axis=1, ascending=False).mean()})
    piv.to_csv(os.path.join(OUT, "T1_accuracy_per_dataset.csv"))
    summary.to_csv(os.path.join(OUT, "T1_accuracy_summary.csv"))
    to_latex(summary, os.path.join(OUT, "T1_accuracy_summary.tex"),
             "Accuracy of the explained classifiers (mean over resamples and datasets).")
    if {"rdst", "minirocket"} <= set(piv.columns):
        print("T1 Wilcoxon rdst vs minirocket p =", wilcoxon_safe(piv["rdst"], piv["minirocket"]))
    print("\nT1\n", summary.round(4))


def table2_attr():
    p = os.path.join(C.DIRS["stage3"], "ALL_ATTR_FAITHFULNESS.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    main = s[s.fill == "interp"]       # already one row per (dataset, model, method, fill)
    t2 = main.groupby(["model", "method"])[["aopc_morf", "aopc_rand", "aopc_gain", "abpc", "flip_morf"]].mean()
    pv = []
    for (m, meth), g in main.groupby(["model", "method"]):     # Wilcoxon across datasets
        pv.append(wilcoxon_safe(g["aopc_morf"], g["aopc_rand"]) if meth != "random" else np.nan)
    t2["p_vs_random"] = pv
    t2.to_csv(os.path.join(OUT, "T2_attr_faithfulness.csv"))
    to_latex(t2, os.path.join(OUT, "T2_attr_faithfulness.tex"),
             "Attribution faithfulness (segment deletion, interpolation fill).")
    rob = s.groupby(["model", "method", "fill"])["aopc_gain"].mean().unstack("fill")
    rob.to_csv(os.path.join(OUT, "T2b_attr_fill_robustness.csv"))
    print("\nT2\n", t2.round(4))


def _explanation_tables(df, tag, caption):
    metrics = [c for c in ["parse_ok", "claim_accuracy", "claims_false", "faith_gain",
                           "faith_percentile", "flip", "iou_attr", "sim_correct", "sim_gain"]
               if c in df]
    unit = df.groupby(["llm", "condition", "dataset", "model"])[metrics].mean().reset_index()
    t = unit.groupby(["llm", "condition"])[metrics].mean()
    t.to_csv(os.path.join(OUT, f"{tag}.csv"))
    to_latex(t, os.path.join(OUT, f"{tag}.tex"), caption)
    print(f"\n{tag}\n", t.round(3))

    # Friedman + Holm-Wilcoxon over conditions, per LLM and metric
    rows = []
    for llm, g in unit.groupby("llm"):
        conds = [c for c in C.CONDITIONS if c in set(g.condition)]
        for met in ["claim_accuracy", "faith_gain", "sim_gain"]:
            if met not in g:
                continue
            w = g.pivot_table(index=["dataset", "model"], columns="condition", values=met)[conds].dropna()
            if len(w) >= 5 and len(conds) >= 3:
                fr = stats.friedmanchisquare(*[w[c] for c in conds]).pvalue
            else:
                fr = np.nan
            pairs = list(itertools.combinations(conds, 2))
            raw = [wilcoxon_safe(w[a], w[b]) for a, b in pairs]
            finite = [p for p in raw if np.isfinite(p)]
            adj = iter(holm(finite)) if finite else iter([])
            for (a, b), p in zip(pairs, raw):
                rows.append({"llm": llm, "metric": met, "friedman_p": fr, "a": a, "b": b,
                             "mean_a": w[a].mean(), "mean_b": w[b].mean(),
                             "p_wilcoxon": p, "p_holm": next(adj) if np.isfinite(p) else np.nan,
                             "n_units": len(w)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{tag}_stats.csv"), index=False)


def table5_llm_comparison(df):
    """Explainer LLMs compared per condition and metric (Wilcoxon over (dataset, model) units)."""
    llms = sorted(df.llm.unique())
    if len(llms) < 2:
        return
    metrics = [m for m in ["claim_accuracy", "claims_false", "faith_gain", "faith_percentile",
                           "flip", "iou_attr", "sim_gain"] if m in df]
    unit = df.groupby(["llm", "condition", "dataset", "model"])[metrics].mean().reset_index()
    rows = []
    for a, b in itertools.combinations(llms, 2):
        for cond in [c for c in C.CONDITIONS + ["attribution_regions"] if c in set(unit.condition)]:
            for m in metrics:
                w = unit[unit.condition == cond].pivot_table(index=["dataset", "model"],
                                                             columns="llm", values=m)
                if a not in w or b not in w:
                    continue
                w = w[[a, b]].dropna()
                rows.append({"llm_a": a, "llm_b": b, "condition": cond, "metric": m,
                             "mean_a": w[a].mean(), "mean_b": w[b].mean(),
                             "diff_b_minus_a": (w[b] - w[a]).mean(),
                             "p_wilcoxon": wilcoxon_safe(w[a], w[b]), "n_units": len(w)})
    t = pd.DataFrame(rows)
    if t.empty:
        return
    ok = t.p_wilcoxon.notna()
    t.loc[ok, "p_holm"] = holm(t.loc[ok, "p_wilcoxon"].values)
    t.to_csv(os.path.join(OUT, "T5_llm_comparison.csv"), index=False)
    print("\nT5 (LLM comparison, evidence condition)\n",
          t[t.condition == "evidence"][["metric", "mean_a", "mean_b", "p_holm"]].round(4))


def table3_explanations():
    p = os.path.join(C.DIRS["stage6"], "ALL_EXPLANATION_EVAL.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    _explanation_tables(df, "T3_explanations", "LLM explanation quality per input condition.")
    table5_llm_comparison(df[df.condition != "attribution_regions"])
    wrong = df[~df.model_correct.astype(bool)]
    if len(wrong):
        _explanation_tables(wrong, "T4_explanations_misclassified",
                            "LLM explanation quality on misclassified instances.")


# ---------------------------------------------------------------------
def figure_deletion_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(C.DIRS["stage3"], "*__curves.npz")))
    for fpath in files[:6]:
        cur = np.load(fpath)
        methods = sorted({k.split("__")[0] for k in cur.files})
        fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 2.8), squeeze=False)
        for ax, m in zip(axes[0], methods):
            for kind, ls in (("morf", "-"), ("lerf", "--"), ("rand", ":")):
                k = f"{m}__interp__{kind}"
                if k in cur:
                    ax.plot(cur[k], ls, label=kind.upper() if kind != "rand" else "random")
            ax.set_title(m); ax.set_xlabel("segments removed"); ax.set_ylim(0, 1.02)
        axes[0][0].set_ylabel("score of predicted class"); axes[0][0].legend(fontsize=7)
        fig.suptitle(os.path.basename(fpath).replace("__curves.npz", ""), fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "F1_" + os.path.basename(fpath).replace("__curves.npz", ".png")), dpi=150)
        plt.close(fig)


def figure_examples(n_per_file=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for jpath in sorted(glob.glob(os.path.join(C.DIRS["stage5"], "*.jsonl")))[:6]:
        base = os.path.basename(jpath).replace(".jsonl", "")
        stem = "__".join(base.split("__")[:3])
        d = np.load(os.path.join(C.DIRS["stage2"], f"{stem}.npz"), allow_pickle=True)
        E = json.load(open(os.path.join(C.DIRS["stage4"], f"{stem}.json")))
        expl = [json.loads(l) for l in open(jpath)]
        for i in range(min(n_per_file, len(d["X"]))):
            rec = E["records"][i]
            x = d["X"][i]
            a = d[f"attr_{rec['attribution_used']}"][i]
            conds = [c for c in C.CONDITIONS]
            fig, axes = plt.subplots(len(conds), 1, figsize=(8, 1.9 * len(conds)), sharex=True)
            for ax, cond in zip(np.atleast_1d(axes), conds):
                ax.plot(x, "k", lw=1)
                ax2 = ax.twinx(); ax2.fill_between(range(len(a)), 0, a, alpha=0.25, color="tab:orange")
                am = np.abs(a).max() + 1e-12; ax2.set_ylim(-am, am)
                ax2.set_yticks([])
                e = next((r for r in expl if r["instance"] == i and r["condition"] == cond), None)
                if e and e["parsed"]:
                    for kr in e["parsed"].get("key_regions", []):
                        try:
                            ax.axvspan(int(kr["start"]), int(kr["end"]), color="tab:blue", alpha=0.2)
                        except Exception:
                            pass
                    txt = (e["parsed"].get("explanation") or "")[:160]
                else:
                    txt = "(no parsable output)"
                ax.set_title(f"{cond}: {txt}", fontsize=7, loc="left")
            names = E["class_names"]
            fig.suptitle(f"{stem} #{i}  true={names[rec['y_true']]}  pred={names[rec['y_pred']]}  "
                         f"(orange = attribution, blue = LLM regions)", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"F2_{base}_inst{i}.png"), dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    table1_accuracy()
    table2_attr()
    table3_explanations()
    try:
        figure_deletion_curves()
        figure_examples()
    except ImportError as e:
        print("matplotlib missing, figures skipped:", e)
    print(f"\n=== STAGE 7 COMPLETE -> {OUT} ===")
