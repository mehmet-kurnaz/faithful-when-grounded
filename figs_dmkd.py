"""figs_dmkd.py -- new and redrawn figures for the DMKD revision.

    python figs_dmkd.py <xai results dir> <xai_rev results dir> <out dir>

Every number is aggregated with the dataset as the unit: mean within
(dataset, classifier), then mean over classifiers; error bars are 95 %
bootstrap intervals over datasets.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, "/home/claude/ws_in/wiley_submission/figure_code")
sys.path.insert(0, "/home/claude/xai_cur")
from _style import INK, INK2, MUTED, GRID, NEUTRAL, S1, S2, S3, S4, save, boot_ci
import ucr_semantics as U

MM = 1 / 25.4
W = 160 * MM
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
})
EXT = {k for k, v in U.DATASETS.items() if v.get("role") == "ext"}
COND = ["raw", "attr", "evidence", "evidence_random"]
CLAB = {"raw": "Raw", "attr": "Attribution", "evidence": "Evidence", "evidence_random": "Random\nevidence"}
CCOL = {"raw": S1, "attr": S2, "evidence": S3, "evidence_random": S4}
EXPL = ["gpt-oss-120b", "gpt-oss-20b", "qwen2.5-7b", "llama3.1-8b", "template"]
ELAB = {"gpt-oss-120b": "GPT-OSS-120B", "gpt-oss-20b": "GPT-OSS-20B", "qwen2.5-7b": "Qwen2.5-7B",
        "llama3.1-8b": "Llama-3.1-8B", "template": "Template"}


def dlev(df, col):
    """dataset-level values of `col`."""
    g = df.groupby(["dataset", "model"])[col].mean().groupby("dataset").mean()
    return g.dropna()


def mci(v):
    v = np.asarray(v, float)
    lo, hi = boot_ci(v, n=5000)
    return v.mean(), lo, hi


# ---------------------------------------------------------------------
def fig_framework(out):
    fig, ax = plt.subplots(figsize=(W, W * 0.40))
    ax.set_xlim(0, 100); ax.set_ylim(-1, 39); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=6.9, ec=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=INK2, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, linestyle=ls))

    def note(x, y, t):
        ax.text(x, y, t, ha="center", va="top", fontsize=6.2, color=INK2, style="italic", linespacing=1.2)

    y, h, w, gap = 22, 11, 13.2, 2.2
    xs = [0.5 + k * (w + gap) for k in range(5)]
    labels = ["Time series\n45 UCR\ndatasets", "Classifier\nRDST |\nMiniROCKET", "Attribution\nshapelet |\nocclusion",
              "Structured\nevidence", "Explainer\n4 LLMs |\ntemplate"]
    fcs = ["#f4f8fd", "#f4f8fd", "#f4f8fd", "#e8f7f0", "#fdf1e9"]
    for x, t, fc in zip(xs, labels, fcs):
        box(x, y, w, h, t, fc)
    for a_, b_ in zip(xs[:-1], xs[1:]):
        arrow(a_ + w + 0.3, y + h / 2, b_ - 0.3, y + h / 2)
    ex = xs[4] + w + gap
    box(ex, 8, 99.6 - ex, 30, "Evaluation\n\n(1) Faithfulness:\nnamed regions\ndeleted vs random\nregions\n\n(2) Claims checked\non the series\n\n(3) Simulatability:\ntwo judges,\nlabel-masked", "#f6f6f4", fs=6.2)
    arrow(xs[4] + w + 0.3, y + h / 2, ex - 0.3, y + h / 2)
    note(xs[1] + w / 2, y - 1.0, "decides every\nprediction;\nup to 5 resamples")
    note(xs[2] + w / 2, y - 1.0, "link 1 tested:\ndeletion vs\nrandom ranking")
    note(xs[3] + w / 2, y - 1.0, "regions, prototypes,\nunlike neighbour,\nshapelets")
    note(xs[4] + w / 2, y - 1.0, "link 2 tested\nagainst the\nclassifier")
    yc, hc = 0, 7.5
    box(xs[1], yc, 2 * w + gap, hc, "Input conditions: raw series, attribution\nmap, structured or random evidence", "#ffffff", fs=6.0)
    box(xs[3], yc, 2 * w + gap, hc, "Controls: random regions, random\nevidence, template, four fills", "#ffffff", fs=6.0)
    arrow(xs[2] + w + gap / 2, yc + hc + 0.3, xs[4] + 2, y - 0.3, color=MUTED, ls="--")
    arrow(xs[4] + w, yc + hc / 2, ex - 0.3, yc + hc / 2 + 6, color=MUTED, ls="--")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, out, "fig01_framework")


# ---------------------------------------------------------------------
def fig_main(ev, out):
    """conditions x explainers, core datasets, all explain folds (5 / 3 / 5)."""
    d = ev[~ev.dataset.isin(EXT)]
    llms = ["gpt-oss-120b", "qwen2.5-7b", "template"]
    metrics = [("faith_gain", "Faithfulness gain"), ("faith_percentile", "Faithfulness percentile"),
               ("claim_accuracy", "Claim accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(W, W * 0.33))
    ref = dlev(d[(d.condition == "attribution_regions") & (d.llm == "gpt-oss-120b")], "faith_gain").mean()
    refp = dlev(d[(d.condition == "attribution_regions") & (d.llm == "gpt-oss-120b")], "faith_percentile").mean()
    bw = 0.2
    for ax, (m, lab) in zip(axes, metrics):
        for j, c in enumerate(COND):
            for i, l in enumerate(llms):
                g = d[(d.llm == l) & (d.condition == c)]
                if g.empty or g[m].notna().sum() == 0:
                    continue
                mu, lo, hi = mci(dlev(g, m).values)
                x = i + (j - 1.5) * bw
                ax.bar(x, mu, bw * 0.92, color=CCOL[c], label=CLAB[c].replace("\n", " ") if i == 0 else None)
                ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
        ax.set_xticks(range(len(llms))); ax.set_xticklabels([ELAB[l].replace("-", "-\n", 1) for l in llms], fontsize=7)
        ax.set_title(lab, loc="left")
        if m == "faith_gain":
            ax.axhline(ref, color=INK2, ls="--", lw=0.8); ax.axhline(0, color=INK, lw=0.6)
            ax.text(-0.45, ref * 1.02, "evidence regions", fontsize=6.3, color=INK2, va="bottom", ha="left")
        if m == "faith_percentile":
            ax.axhline(0.5, color=MUTED, ls=":", lw=0.8); ax.axhline(refp, color=INK2, ls="--", lw=0.8)
            ax.set_ylim(0.4, 1.0)
        if m == "claim_accuracy":
            ax.set_ylim(0, 1.05)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.06), frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_main")


# ---------------------------------------------------------------------
def fig_robustness(rev, out):
    """forest plot: evidence - random evidence, faithfulness gain."""
    T = os.path.join(rev, "tables")
    c = pd.read_csv(os.path.join(T, "T_condition_contrasts_dataset_level.csv"))
    c = c[(c.metric == "faith_gain") & (c.contrast == "evidence - evidence_random")]
    f = pd.read_csv(os.path.join(T, "T_fills_contrasts.csv"))
    f = f[(f.metric == "faith_gain") & (f.contrast == "evidence - evidence_random")]
    rows = []
    def add(group, label, r, l):
        rows.append((group, label, r["diff"], r.ci_low, r.ci_high, r.n_datasets, l))
    for l in ["gpt-oss-120b", "qwen2.5-7b", "template"]:
        for sc, lab in [("core", "22 original, fold 0"), ("core_folds", "22 original, all folds"),
                        ("ext", "23 added datasets"), ("all", "all 45 datasets")]:
            r = c[(c.scope == sc) & (c.llm == l)]
            if len(r):
                add("Datasets and resamples", lab, r.iloc[0], l)
    for l in ["gpt-oss-120b", "qwen2.5-7b", "template"]:
        for fl, lab in [("interp", "interpolation"), ("mean", "series mean"), ("noise", "Gaussian noise"),
                        ("nun", "unlike-neighbour segment")]:
            r = f[(f.fill == fl) & (f.llm == l)]
            if len(r):
                add("Perturbation fill (22, fold 0)", lab, r.iloc[0], l)
    for l in EXPL:
        r = c[(c.scope == "core") & (c.llm == l)]
        if len(r):
            add("Explainer (22, fold 0)", ELAB[l], r.iloc[0], l)
    R = pd.DataFrame(rows, columns=["group", "label", "diff", "lo", "hi", "n", "llm"])
    COL = {"gpt-oss-120b": S1, "qwen2.5-7b": S2, "template": NEUTRAL, "gpt-oss-20b": S3, "llama3.1-8b": S4}
    groups = list(dict.fromkeys(R.group))
    # one line per (group,label); explainers as colored markers on that line
    lines = []
    for g in groups:
        for lab in dict.fromkeys(R[R.group == g].label):
            lines.append((g, lab))
    fig, ax = plt.subplots(figsize=(W * 0.85, W * 0.70))
    ypos, y = {}, 0
    yt, ylab = [], []
    for g in groups:
        y -= 1.0
        ax.text(-0.012, y, g, fontsize=7.8, weight="bold", ha="right", va="center", transform=ax.get_yaxis_transform())
        for lab in [l for gg, l in lines if gg == g]:
            y -= 1
            ypos[(g, lab)] = y; yt.append(y); ylab.append(lab)
    off = {"gpt-oss-120b": 0.22, "qwen2.5-7b": 0.0, "template": -0.22}
    for _, r in R.iterrows():
        yy = ypos[(r.group, r.label)] + (off.get(r.llm, 0) if r.group != "Explainer (22, fold 0)" else 0)
        ax.errorbar(r["diff"], yy, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=3.2,
                    color=COL[r.llm], lw=0.9, capsize=0)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(yt); ax.set_yticklabels(ylab)
    ax.set_xlabel("Faithfulness gain: evidence minus random evidence (95% bootstrap CI over datasets)")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.04, 0.17)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=COL[l], label=ELAB[l]) for l in ["gpt-oss-120b", "qwen2.5-7b", "template"]]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_robustness")


# ---------------------------------------------------------------------
def fig_explainers(ev, sim, out):
    """relay ratio, claim accuracy and simulatability gain per explainer (22 datasets, fold 0)."""
    d = ev[(ev.fold == 0) & ~ev.dataset.isin(EXT)]
    s = sim[(sim.fold == 0) & ~sim.dataset.isin(EXT)].copy()
    s["gain"] = s.j1_expl - s.j1_noexpl
    fig, axes = plt.subplots(1, 3, figsize=(W, W * 0.42))
    ref = dlev(d[(d.condition == "attribution_regions") & (d.llm == "gpt-oss-120b")], "faith_gain")
    x = np.arange(len(EXPL))
    for i, l in enumerate(EXPL):
        v = dlev(d[(d.llm == l) & (d.condition == "evidence")], "faith_gain")
        r = (v / ref.reindex(v.index)).dropna()
        mu = v.mean() / ref.reindex(v.index).mean(); lo, hi = boot_ci(r.values, n=5000)
        axes[0].bar(i, mu, 0.62, color=S3 if l != "template" else NEUTRAL)
        axes[0].errorbar(i, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
        for k, c in enumerate(["evidence", "evidence_random"]):
            g = d[(d.llm == l) & (d.condition == c)]
            mu, lo, hi = mci(dlev(g, "claim_accuracy").values)
            xx = i + (k - 0.5) * 0.36
            axes[1].bar(xx, mu, 0.33, color=CCOL[c], label=CLAB[c].replace("\n", " ") if i == 0 else None)
            axes[1].errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
            g = s[(s.llm == l) & (s.condition == c)]
            if len(g):
                mu, lo, hi = mci(dlev(g, "gain").values)
                axes[2].bar(xx, mu, 0.33, color=CCOL[c])
                axes[2].errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
    titles = ["(a) Relay ratio", "(b) Claim accuracy", "(c) Simulatability gain"]
    for ax, t in zip(axes, titles):
        ax.set_xticks(x); ax.set_xticklabels([ELAB[l] for l in EXPL], rotation=35, ha="right")
        ax.set_title(t, loc="left")
    axes[0].set_ylim(0, 1.1); axes[0].axhline(1, color=INK2, ls="--", lw=0.8)
    axes[1].set_ylim(0, 1.05)
    axes[2].axhline(0, color=INK, lw=0.6)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_explainers")


# ---------------------------------------------------------------------
def fig_sim(ev, sim, out):
    """(a) leak: stage-6 fold-0 gain with the original mask vs the fixed mask;
       (b) GPT-OSS-120B, two judges, without and with explanation."""
    d0 = ev[(ev.fold == 0) & ~ev.dataset.isin(EXT)].copy()
    d0["g_old"] = d0.sim_correct - d0.sim_correct_noexpl
    s = sim[sim.fold == 0].copy()
    s["g_new"] = s.j1_expl - s.j1_noexpl
    fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.42), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    llms = [l for l in EXPL if l != "template"]
    for i, l in enumerate(llms):
        a = d0[(d0.llm == l) & (d0.condition == "evidence")]
        b = s[(s.llm == l) & (s.condition == "evidence") & ~s.dataset.isin(EXT)]
        for k, (g, col, lab) in enumerate([(dlev(a, "g_old"), MUTED, "original mask"),
                                            (dlev(b, "g_new"), S3, "fixed mask")]):
            mu, lo, hi = mci(g.values)
            xx = i + (k - 0.5) * 0.36
            ax.bar(xx, mu, 0.33, color=col, label=lab if i == 0 else None)
            ax.errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(len(llms))); ax.set_xticklabels([ELAB[l] for l in llms], rotation=25, ha="right")
    ax.set_title("(a) Simulatability gain with evidence,\nbefore and after fixing the label mask", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[1]
    g = s[(s.llm == "gpt-oss-120b")]
    g2 = g.dropna(subset=["j2_expl", "j2_noexpl"])
    for j, c in enumerate(COND):
        for k, (col_ne, col_e, gg, lab) in enumerate([("j1_noexpl", "j1_expl", g, "GPT-4o-mini"),
                                                     ("j2_noexpl", "j2_expl", g2, "Mistral Medium 3.5")]):
            h = gg[gg.condition == c]
            ne = dlev(h, col_ne).mean(); ex = dlev(h, col_e).mean()
            xx = j + (k - 0.5) * 0.36
            ax.plot([xx, xx], [ne, ex], color=INK2, lw=0.8)
            ax.plot(xx, ne, "o", ms=3.5, mfc="white", mec=[S1, S2][k])
            ax.plot(xx, ex, "o", ms=3.5, color=[S1, S2][k], label=lab if j == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([CLAB[c] for c in COND])
    ax.set_ylabel("Judge recovers the prediction")
    ax.set_title("(b) GPT-OSS-120B explanations: without\n(open) and with (filled) the explanation", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    save(fig, out, "fig_simulatability")


# ---------------------------------------------------------------------
def fig_mis(ev, out):
    d = ev[(ev.fold == 0) & (ev.model_correct == 0)]
    llms = ["gpt-oss-120b", "qwen2.5-7b", "template"]
    fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.33))
    for ax, (m, t) in zip(axes, [("faith_gain", "(a) Faithfulness gain"),
                                ("flip", "(b) Flip rate of the wrong prediction")]):
        conds = COND
        for i, l in enumerate(llms):
            for j, c in enumerate(conds):
                g = d[(d.llm == l) & (d.condition == c)]
                if g.empty:
                    continue
                mu, lo, hi = mci(dlev(g, m).values)
                xx = i + (j - 1.5) * 0.2
                ax.bar(xx, mu, 0.18, color=CCOL[c], label=CLAB[c].replace("\n", " ") if i == 0 else None)
                ax.errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.7, capsize=1.5)
        r = dlev(d[(d.llm == "gpt-oss-120b") & (d.condition == "attribution_regions")], m).mean()
        ax.axhline(r, color=INK2, ls="--", lw=0.8)
        ax.set_xticks(range(len(llms))); ax.set_xticklabels([ELAB[l] for l in llms], fontsize=7)
        ax.set_title(t, loc="left")
    axes[0].axhline(0, color=INK, lw=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_misclassified")


if __name__ == "__main__":
    xai, rev, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    ev = pd.read_csv(os.path.join(xai, "stage6_explanation_eval", "ALL_EXPLANATION_EVAL.csv"))
    sim = pd.read_csv(os.path.join(rev, "sim", "ALL.csv"))
    sim.loc[sim.llm != "gpt-oss-120b", ["j2_noexpl", "j2_expl"]] = np.nan
    fig_framework(out)
    fig_main(ev, out)
    fig_robustness(rev, out)
    fig_explainers(ev, sim, out)
    fig_sim(ev, sim, out)
    fig_mis(ev, out)
