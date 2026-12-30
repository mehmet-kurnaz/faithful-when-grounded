"""
stage8_figures.py  --  STAGE 8: PAPER FIGURES
=============================================
Journal-style figures (PNG 300 dpi + vector PDF).

    python stage8_figures.py                  # full figure set from results/xai
    python stage8_figures.py --report <dir>   # summary figures from T*.csv files only

With the full results (Stage 6 file present) it draws, in paper order:
  fig01 framework · fig02 accuracy scatter · fig03 deletion curves with CI ·
  fig04 qualitative example · fig05 main results per LLM x condition with 95% CI ·
  fig06 critical-difference diagrams · fig07 simulatability · fig08 per-dataset dumbbell ·
  fig09 claim breakdown · fig10 misclassified · fig11 significance heatmaps
(see figs_full.py). Without it, the summary figures from the Stage 7 tables.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import *          # noqa: F401,F403
# ---------------------------------------------------------------------
def fig1_accuracy(rep, out):
    p = os.path.join(rep, "T1_accuracy_per_dataset.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).dropna(subset=["rdst", "minirocket"])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    lo = min(d.rdst.min(), d.minirocket.min()) - 0.02
    ax.plot([lo, 1.005], [lo, 1.005], color=NEUTRAL, lw=1, ls="--", zorder=1)
    ax.scatter(d.minirocket, d.rdst, s=26, color=S1, edgecolor="white", linewidth=1, zorder=3)
    for _, r in d.iterrows():
        if min(r.rdst, r.minirocket) < 0.88:          # label only the spread-out points
            ax.annotate(r.dataset, (r.minirocket, r.rdst), xytext=(4, -3),
                        textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlim(lo, 1.005); ax.set_ylim(lo, 1.005)
    ax.set_xlabel("MiniROCKET accuracy (black-box)")
    ax.set_ylabel("RDST accuracy (glass-box)")
    ax.grid(axis="both")
    wins = int((d.rdst > d.minirocket).sum())
    ax.set_title(f"RDST wins on {wins} of {len(d)} datasets", loc="left")
    save(fig, out, "fig02_accuracy")


def fig2_attr(rep, out):
    p = os.path.join(rep, "T2b_attr_fill_robustness.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d["label"] = d["model"].map({"rdst": "RDST", "minirocket": "MiniROCKET"}).fillna(d["model"]) \
        + "\n" + d["method"]
    fills = [f for f in ["interp", "mean", "noise"] if f in d]
    fcol = {"interp": S1, "mean": S2, "noise": S3}
    x = np.arange(len(d))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for j, f in enumerate(fills):
        bars = ax.bar(x + (j - 1) * w, d[f], w - 0.03, color=fcol[f], label=f"{f} fill")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(d["label"])
    ax.set_ylabel("AOPC gain over random ranking")
    ax.set_title("Attribution faithfulness (higher = removing top segments hurts the model more)",
                 loc="left")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 0.98), fontsize=8)
    ax.set_title("Attribution faithfulness (higher = removing top segments hurts the model more)",
                 loc="left", pad=22)
    save(fig, out, "fig2_attr_faithfulness")


def _cond_panel(ax, means, title, ylabel, ref=None, chance=None, cis=None, fmt="{:.2f}"):
    conds = [c for c in COND_ORDER if c in means]
    vals = [means[c] for c in conds]
    errs = None
    if cis is not None:
        lo = [vals[i] - cis[c][0] for i, c in enumerate(conds)]
        hi = [cis[c][1] - vals[i] for i, c in enumerate(conds)]
        errs = np.array([lo, hi])
    bars = ax.bar(range(len(conds)), vals, 0.66, color=[COND_COLOR[c] for c in conds],
                  yerr=errs, error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
    if ref is not None and np.isfinite(ref):
        ax.axhline(ref, color=INK2, ls="--", lw=1)
        ax.text(-0.45, ref, "evidence-region ceiling", ha="left", va="bottom",
                fontsize=7, color=INK2)
    if chance is not None:
        ax.axhline(chance, color=NEUTRAL, ls=":", lw=1)
        ax.text(len(conds) - 0.55, chance, "chance", ha="right", va="top", fontsize=7, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([COND_LABEL[c] for c in conds], fontsize=8)
    ax.set_title(title, loc="left"); ax.set_ylabel(ylabel)
    top = max([v for v in vals if np.isfinite(v)] + [ref or 0, chance or 0])
    ax.set_ylim(min(0, min(vals) * 1.3), top * 1.22)
    bar_labels(ax, bars, vals, fmt, errs)


def fig3_main(rep, out, full=None):
    p = os.path.join(rep, "T3_explanations.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p)
    for llm, g in t.groupby("llm"):
        g = g.set_index("condition")
        cis = {}
        if full is not None:
            u = (full[full.llm == llm].groupby(["condition", "dataset", "model"])
                 [["faith_gain", "faith_percentile", "iou_attr", "claim_accuracy"]].mean().reset_index())
            for m in ["faith_gain", "faith_percentile", "iou_attr", "claim_accuracy"]:
                cis[m] = {c: boot_ci(u[u.condition == c][m]) for c in COND_ORDER}
        ref = g.loc["attribution_regions"] if "attribution_regions" in g.index else None
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
        axes = axes.ravel()
        _cond_panel(axes[0], g["faith_gain"].to_dict(), "(a) Faithfulness gain",
                    "score drop: LLM regions − random", ref["faith_gain"] if ref is not None else None,
                    cis=cis.get("faith_gain"), fmt="{:.3f}")
        _cond_panel(axes[1], g["faith_percentile"].to_dict(), "(b) Faithfulness percentile",
                    "rank among random regions", ref["faith_percentile"] if ref is not None else None,
                    chance=0.5, cis=cis.get("faith_percentile"))
        _cond_panel(axes[2], g["iou_attr"].to_dict(), "(c) Agreement with attribution",
                    "IoU", ref["iou_attr"] if ref is not None else None, cis=cis.get("iou_attr"))
        _cond_panel(axes[3], g["claim_accuracy"].to_dict(), "(d) Claim accuracy",
                    "verified-true claims", cis=cis.get("claim_accuracy"))
        fig.suptitle(f"LLM explanation quality by input condition ({llm})", x=0.01, ha="left",
                     fontsize=10, fontweight="bold", color=INK)
        fig.tight_layout(w_pad=1.6, h_pad=1.8)
        save(fig, out, f"fig3_main_conditions__{llm}")


def fig4_misclassified(rep, out):
    pa, pw = os.path.join(rep, "T3_explanations.csv"), os.path.join(rep, "T4_explanations_misclassified.csv")
    if not (os.path.exists(pa) and os.path.exists(pw)):
        return
    a, w = pd.read_csv(pa), pd.read_csv(pw)
    for llm in a.llm.unique():
        A, W = a[a.llm == llm].set_index("condition"), w[w.llm == llm].set_index("condition")
        conds = COND_ORDER + ["attribution_regions"]
        labels = [COND_LABEL.get(c, c) for c in COND_ORDER] + ["Evidence\nregions"]
        x = np.arange(len(conds)); bw = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
        for ax, m, ttl, yl in ((axes[0], "faith_gain", "(a) Faithfulness gain", "score drop vs random"),
                               (axes[1], "flip", "(b) Prediction flips when regions removed", "flip rate")):
            va = [A[m].get(c, np.nan) for c in conds]
            vw = [W[m].get(c, np.nan) for c in conds]
            b1 = ax.bar(x - bw / 2, va, bw - 0.03, color=S1, label="all explained instances")
            b2 = ax.bar(x + bw / 2, vw, bw - 0.03, color=S2, label="misclassified only")
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
            ax.set_title(ttl, loc="left"); ax.set_ylabel(yl)
            lo = min(0, np.nanmin(va + vw) * 1.4)
            ax.set_ylim(lo, np.nanmax(va + vw) * 1.25)
            bar_labels(ax, b1, va, "{:.2f}"); bar_labels(ax, b2, vw, "{:.2f}")
        axes[0].legend(loc="upper left", fontsize=8)
        fig.tight_layout(w_pad=2)
        save(fig, out, f"fig4_misclassified__{llm}")


def fig5_significance(rep, out):
    p = os.path.join(rep, "T3_explanations_stats.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    if s.empty:
        return
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    for llm, g in s.groupby("llm"):
        metrics = [m for m in ["faith_gain", "claim_accuracy", "sim_gain"] if m in set(g.metric)]
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics) + 1.4, 3.1),
                                 gridspec_kw={"wspace": 0.12})
        axes = np.atleast_1d(axes)
        for k, (ax, m) in enumerate(zip(axes, metrics)):
            h = g[g.metric == m]
            conds = [c for c in COND_ORDER if c in set(h.a) | set(h.b)]
            M = np.full((len(conds), len(conds)), np.nan)
            for _, r in h.iterrows():
                i, j = conds.index(r.a), conds.index(r.b)
                v = -np.log10(max(r.p_holm, 1e-16)) if np.isfinite(r.p_holm) else np.nan
                M[i, j] = M[j, i] = v
            im = ax.imshow(M, cmap=cmap, vmin=0, vmax=12)
            for i in range(len(conds)):
                for j in range(len(conds)):
                    if i != j and np.isfinite(M[i, j]):
                        pv = 10 ** -M[i, j]
                        txt = "<1e-10" if pv < 1e-10 else (f"{pv:.0e}" if pv < 0.001 else f"{pv:.2f}")
                        ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                                color="white" if M[i, j] > 6 else INK)
            ax.set_xticks(range(len(conds))); ax.set_yticks(range(len(conds)))
            short = [COND_LABEL[c].replace("\n", " ") for c in conds]
            ax.set_xticklabels(short, rotation=35, ha="right", fontsize=7.5)
            ax.set_yticklabels(short if k == 0 else [], fontsize=7.5)
            ax.grid(False)
            fp = h.friedman_p.iloc[0]
            ax.set_title(f"{m}\nFriedman p = {fp:.1e}", loc="left", fontsize=8.5)
        cb = fig.colorbar(im, ax=axes, shrink=0.8)
        cb.set_label("−log10 Holm-adjusted p", color=INK2)
        save(fig, out, f"fig11_significance__{llm}")




if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--full", default=None, help="ALL_EXPLANATION_EVAL.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    in_pipeline = a.report is None
    if in_pipeline:
        import xai_config as C
        a.report = C.DIRS["stage7"]
        a.full = a.full or os.path.join(C.DIRS["stage6"], "ALL_EXPLANATION_EVAL.csv")
        a.out = a.out or os.path.join(C.RESULTS_ROOT, "stage8_figures")
    a.out = a.out or os.path.join(a.report, "figures")
    os.makedirs(a.out, exist_ok=True)

    fig1_accuracy(a.report, a.out)                        # -> fig02_accuracy
    if in_pipeline and a.full and os.path.exists(a.full):
        import figs_full
        figs_full.make_all(a.full, a.out)
    else:
        print("  (summary mode: no per-explanation file -> summary figures only)")
        fig2_attr(a.report, a.out)
        fig3_main(a.report, a.out, None)
        fig4_misclassified(a.report, a.out)
    fig5_significance(a.report, a.out)                    # -> fig11_significance
    print(f"\n=== STAGE 8 COMPLETE -> {a.out} ===")
