"""
figs_full.py  --  journal-style figures built from the full per-explanation results
=================================================================================
Called by stage8_figures.py when results/xai/stage6_explanation_eval/ALL_EXPLANATION_EVAL.csv
exists. Figure set follows what TSC / time-series-XAI / LLM-explanation papers use:

  fig01_framework        pipeline overview (every method paper opens with one)
  fig02_accuracy         per-dataset accuracy scatter, glass-box vs black-box
  fig03_deletion_curves  MoRF / LeRF / random deletion curves, mean +- 95% CI over datasets
                         (TimeX, Schlegel & Keim style occlusion curves)
  fig04_qualitative      one instance: series, attribution strip, evidence regions and the
                         regions + text each LLM produced per condition (TimeX Fig. 6 style)
  fig05_main             faithfulness / IoU / claim accuracy per LLM x condition, 95% bootstrap CI
  fig06_cd_*             critical-difference diagrams over (LLM, condition) (TSC-standard)
  fig07_simulatability   judge accuracy without vs with explanation ("positive case" style)
  fig08_per_dataset      dumbbell: raw -> evidence faithfulness for every dataset
  fig09_claims           share of true / false / invalid claims
  fig10_misclassified    faithfulness and flip rate on misclassified instances
"""

import os
import glob
import json
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

import xai_config as C
from _style import (INK, INK2, MUTED, GRID, NEUTRAL, COND_ORDER, COND_LABEL, COND_COLOR,
                    save, boot_ci, bar_value_labels)

METRICS = {"faith_gain": "Faithfulness gain\n(score drop vs random regions)",
           "faith_percentile": "Faithfulness percentile\n(0.5 = chance)",
           "iou_attr": "IoU with attribution",
           "claim_accuracy": "Claim accuracy\n(verified-true claims)"}


def _units(df, metrics):
    """Mean per (llm, condition, dataset, model) -> the unit every statistic uses."""
    return df.groupby(["llm", "condition", "dataset", "model"])[metrics].mean().reset_index()


def _llm_label(name):
    return name.replace("-", " ").replace("qwen2.5", "Qwen2.5").replace("llama3.3", "Llama-3.3") \
               .replace("llama3.1", "Llama-3.1").replace("gpt", "GPT")


# =====================================================================
def fig01_framework(out):
    fig, ax = plt.subplots(figsize=(7.4, 1.9))
    ax.set_xlim(0, 100); ax.set_ylim(4, 28); ax.axis("off")
    steps = [
        ("Time series\n(22 UCR\ndatasets)", "#f4f8fd", ""),
        ("Classifier\nRDST /\nMiniROCKET", "#f4f8fd", "30 resamples"),
        ("Attribution\nshapelet /\nocclusion", "#f4f8fd", "deletion test\nvs random"),
        ("Structured\nevidence", "#e8f7f0", "regions, prototypes,\nunlike neighbour"),
        ("LLM\nexplainer", "#fdf1e9", "4 input\nconditions"),
        ("Evaluation", "#f6f6f4", "faithfulness, claims,\nsimulatability"),
    ]
    w, gap, y, h = 13.6, 3.2, 12, 14
    for k, (t, fc, sub) in enumerate(steps):
        x = 0.8 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=fc, ec=MUTED, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.4, color=INK)
        if sub:
            ax.text(x + w / 2, y - 4.2, sub, ha="center", va="center", fontsize=6.3,
                    color=INK2, style="italic")
        if k < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.4, y + h / 2), xytext=(x + w + 0.4, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
    save(fig, out, "fig01_framework")


# =====================================================================
def fig03_deletion_curves(out):
    files = sorted(glob.glob(os.path.join(C.DIRS["stage3"], "*__curves.npz")))
    if not files:
        return
    rec = {}
    for f in files:
        base = os.path.basename(f).replace("__curves.npz", "")
        _, model, _ = base.split("__")
        cur = np.load(f)
        for k in cur.files:
            meth, fill, kind = k.split("__")
            if fill != "interp":
                continue
            rec.setdefault((model, meth, kind), []).append(cur[k])
    models = sorted({k[0] for k in rec})
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.9), squeeze=False,
                             sharey=True)
    mcol = {"occlusion": COND_COLOR["raw"], "shapelet": COND_COLOR["attr"],
            "ig": COND_COLOR["evidence"], "random": NEUTRAL}
    for ax, model in zip(axes[0], models):
        meths = sorted(k[1] for k in rec if k[0] == model and k[1] != "random")
        meths = list(dict.fromkeys(meths))
        for meth in meths:
            Y = np.array(rec[(model, meth, "morf")])
            x = np.arange(Y.shape[1]) / (Y.shape[1] - 1) * C.DELETION_MAX_FRAC * 100
            m = Y.mean(0)
            se = Y.std(0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else np.zeros_like(m)
            ax.plot(x, m, color=mcol.get(meth, INK2), lw=2, label=f"{meth} (MoRF)")
            ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=mcol.get(meth, INK2), alpha=0.15, lw=0)
        R = np.array(rec.get((model, meths[0], "rand"), []))
        if len(R):
            ax.plot(x, R.mean(0), color=INK2, lw=1.2, ls=":", label="random segment order")
        ax.set_title({"rdst": "RDST", "minirocket": "MiniROCKET", "tcn": "TCN"}.get(model, model), loc="left")
        ax.set_xlabel("% of series removed (most relevant first)")
        ax.grid(axis="both")
    axes[0][0].set_ylabel("score of predicted class")
    hs, ls_ = {}, {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(list(hs.values()), list(hs.keys()), ncol=len(hs), fontsize=7.5,
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig03_deletion_curves")


# =====================================================================
def _pick_instance():
    """A correctly classified instance whose explanations exist for every LLM x condition,
    preferring synthetic CBF (known ground truth), then the best evidence faithfulness."""
    p = os.path.join(C.DIRS["stage6"], "ALL_EXPLANATION_EVAL.csv")
    df = pd.read_csv(p)
    df = df[df.condition.isin(COND_ORDER)]
    llms = sorted(df.llm.unique())
    full = df.groupby(["dataset", "model", "instance"]).filter(
        lambda g: len(g) >= len(llms) * len(COND_ORDER) and g.parse_ok.all() and g.model_correct.all())
    if full.empty:
        full = df
    pref = full[full.dataset == "CBF"] if (full.dataset == "CBF").any() else full
    ev = pref[pref.condition == "evidence"].groupby(["dataset", "model", "instance"])["faith_gain"].mean()
    return ev.idxmax(), llms


def fig04_qualitative(out, conds=("raw", "evidence", "evidence_random")):
    try:
        (dset, model, inst), llms = _pick_instance()
    except Exception:
        return
    stem = f"{dset}__{model}__fold{C.EXPLAIN_FOLDS[0]}"
    d = np.load(os.path.join(C.DIRS["stage2"], f"{stem}.npz"), allow_pickle=True)
    E = json.load(open(os.path.join(C.DIRS["stage4"], f"{stem}.json")))
    rec = E["records"][inst]
    x = d["X"][inst]
    a = d[f"attr_{rec['attribution_used']}"][inst]
    L = len(x)
    expl = {}
    for llm in llms:
        pth = os.path.join(C.DIRS["stage5"], f"{stem}__{llm}.jsonl")
        if os.path.exists(pth):
            for line in open(pth):
                r = json.loads(line)
                if r["instance"] == inst:
                    expl[(llm, r["condition"])] = r["parsed"] or {}
    rows = [("evidence", None)] + [(c, l) for l in llms for c in conds]
    fig = plt.figure(figsize=(7.4, 0.95 * len(rows) + 0.6))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1.5, 1], hspace=0.35, wspace=0.05)
    names = E["class_names"]
    for r, (cond, llm) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        tx = fig.add_subplot(gs[r, 1]); tx.axis("off")
        ax.plot(x, color=INK, lw=1)
        lo, hi = x.min() - 0.3 * x.std(), x.max() + 0.3 * x.std()
        if llm is None:      # header row: attribution strip + evidence regions
            an = a / (np.abs(a).max() + 1e-12)
            ax.imshow(an[None, :], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.55,
                      extent=(0, L - 1, lo, hi), zorder=0)
            for s, e in rec["evidence_regions"]:
                ax.axvspan(s, e, fill=False, ec=INK, lw=1.0, ls="--")
            label = "Model input\n+ attribution"
            txt = (f"true: {names[rec['y_true']]}   predicted: {names[rec['y_pred']]}\n"
                   f"red = supports prediction, blue = against;\ndashed boxes = evidence regions")
        else:
            p = expl.get((llm, cond), {})
            for kr in p.get("key_regions") or []:
                try:
                    ax.axvspan(int(kr["start"]), int(kr["end"]), color=COND_COLOR[cond], alpha=0.30, lw=0)
                except Exception:
                    pass
            label = f"{_llm_label(llm)}\n{COND_LABEL[cond].replace(chr(10), ' ')}"
            txt = textwrap.fill((p.get("explanation") or "(no valid output)").strip(), 52)
            txt = "\n".join(txt.split("\n")[:4]) + (" …" if txt.count("\n") > 3 else "")
        ax.set_ylim(lo, hi); ax.set_xlim(0, L - 1)
        ax.set_yticks([]); ax.grid(False)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7, color=INK2)
        if r < len(rows) - 1:
            ax.set_xticklabels([])
        tx.text(0.02, 0.5, txt, fontsize=6.4, va="center", ha="left", color=INK, family="DejaVu Sans")
    fig.axes[-2].set_xlabel("time index")
    fig.suptitle(f"{dset} ({'RDST' if model == 'rdst' else 'MiniROCKET'}), test instance {inst}: "
                 f"regions named by each LLM (shaded) per input condition",
                 x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    save(fig, out, "fig04_qualitative")


# =====================================================================
def fig05_main(df, out):
    llms = sorted(df.llm.unique())
    u = _units(df, list(METRICS))
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    nb = len(COND_ORDER)
    bw = 0.8 / nb
    for ax, (m, lab) in zip(axes.ravel(), METRICS.items()):
        for j, cond in enumerate(COND_ORDER):
            xs, ms, lo, hi = [], [], [], []
            for i, llm in enumerate(llms):
                v = u[(u.llm == llm) & (u.condition == cond)][m]
                if v.notna().sum() == 0:
                    continue
                c = boot_ci(v)
                xs.append(i + (j - (nb - 1) / 2) * bw); ms.append(v.mean())
                lo.append(v.mean() - c[0]); hi.append(c[1] - v.mean())
            ax.bar(xs, ms, bw * 0.92, color=COND_COLOR[cond], label=COND_LABEL[cond].replace("\n", " "),
                   yerr=[lo, hi], error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5})
        ref = u[u.condition == "attribution_regions"]
        if m in ref and ref[m].notna().any():
            for i, llm in enumerate(llms):
                r = ref[ref.llm == llm][m].mean()
                ax.hlines(r, i - 0.45, i + 0.45, color=INK, ls="--", lw=1)
        if m == "faith_percentile":
            ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(llms))); ax.set_xticklabels([_llm_label(l) for l in llms])
        ax.set_title(lab.split("\n")[0], loc="left")
        ax.set_ylabel(lab.split("\n")[-1].strip("()") if "\n" in lab else "")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, ls="--", lw=1)); l.append("evidence regions (ceiling)")
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.6)
    save(fig, out, "fig05_main")


# =====================================================================
def fig06_cd(df, out):
    try:
        from aeon.visualisation import plot_critical_difference
    except Exception:
        return
    llms = sorted(df.llm.unique())
    for m, lower in (("faith_gain", False), ("claim_accuracy", False)):
        u = _units(df[df.condition.isin(COND_ORDER)], [m])
        u["label"] = u.llm.map(_llm_label) + " · " + u.condition.map(lambda c: COND_LABEL[c].replace("\n", " "))
        w = u.pivot_table(index=["dataset", "model"], columns="label", values=m).dropna()
        if w.shape[0] < 5 or w.shape[1] < 3:
            continue
        try:
            fig, ax = plot_critical_difference(w.values, list(w.columns), lower_better=lower,
                                               test="wilcoxon", correction="holm", alpha=0.05,
                                               width=6.2, textspace=1.7)
        except Exception as e:
            print("  CD diagram skipped:", e)
            continue
        fig.suptitle(f"Average rank on {m.replace('_', ' ')} (lines join groups not significantly "
                     f"different, Wilcoxon-Holm, α = 0.05; n = {w.shape[0]} units)",
                     fontsize=7.5, y=1.02)
        save(fig, out, f"fig06_cd_{m}")


# =====================================================================
def fig07_simulatability(df, out):
    if "sim_correct" not in df or df.sim_correct.notna().sum() == 0:
        return
    llms = sorted(df.llm.unique())
    u = _units(df[df.condition.isin(COND_ORDER)], ["sim_correct", "sim_correct_noexpl"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    nb = len(COND_ORDER) + 1
    bw = 0.82 / nb
    for i, llm in enumerate(llms):
        g = u[u.llm == llm]
        base = g.groupby(["dataset", "model"])["sim_correct_noexpl"].mean()
        c = boot_ci(base)
        x0 = i + (0 - (nb - 1) / 2) * bw
        ax.bar(x0, base.mean(), bw * 0.92, color="#d9d8d3",
               yerr=[[base.mean() - c[0]], [c[1] - base.mean()]],
               error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5},
               label="no explanation" if i == 0 else None)
        for j, cond in enumerate(COND_ORDER, start=1):
            v = g[g.condition == cond]["sim_correct"]
            if v.notna().sum() == 0:
                continue
            c = boot_ci(v)
            ax.bar(i + (j - (nb - 1) / 2) * bw, v.mean(), bw * 0.92, color=COND_COLOR[cond],
                   hatch="////", edgecolor="white", lw=0,
                   yerr=[[v.mean() - c[0]], [c[1] - v.mean()]],
                   error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5},
                   label=f"+ {COND_LABEL[cond].replace(chr(10), ' ').lower()} explanation" if i == 0 else None)
    ax.set_xticks(range(len(llms))); ax.set_xticklabels([f"explainer: {_llm_label(l)}" for l in llms])
    judge = _llm_label(C.JUDGE_LLM.get("name", "judge"))
    ax.set_ylabel(f"judge ({judge}) predicts\nthe model's label")
    ax.set_ylim(0, 1); ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1)
    ax.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig07_simulatability")


# =====================================================================
def fig08_per_dataset(df, out):
    llms = sorted(df.llm.unique())
    g = df[df.condition.isin(["raw", "evidence"])]
    piv = g.groupby(["llm", "dataset", "condition"])["faith_gain"].mean().unstack("condition")
    order = piv.groupby("dataset")["evidence"].mean().sort_values().index
    fig, axes = plt.subplots(1, len(llms), figsize=(3.4 * len(llms) + 0.8, 0.22 * len(order) + 1.2),
                             sharey=True, squeeze=False)
    for ax, llm in zip(axes[0], llms):
        p = piv.loc[llm].reindex(order)
        y = np.arange(len(p))
        ax.hlines(y, p["raw"], p["evidence"], color=GRID, lw=2.2, zorder=1)
        ax.scatter(p["raw"], y, s=24, color=COND_COLOR["raw"], zorder=3, label="raw series",
                   edgecolor="white", lw=0.8)
        ax.scatter(p["evidence"], y, s=24, color=COND_COLOR["evidence"], zorder=3,
                   label="structured evidence", edgecolor="white", lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(p.index, fontsize=7)
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
        better = int((p["evidence"] > p["raw"]).sum())
        ax.set_title(f"{_llm_label(llm)}: evidence better on {better}/{len(p)}", loc="left", fontsize=8.5)
        ax.set_xlabel("faithfulness gain")
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig08_per_dataset")


# =====================================================================
def fig09_claims(df, out):
    if "claims_true" not in df:
        return
    g = df[df.condition.isin(COND_ORDER)]
    s = g.groupby(["llm", "condition"])[["claims_true", "claims_false", "claims_invalid"]].sum()
    rows = [(l, c) for l in sorted(df.llm.unique()) for c in COND_ORDER if (l, c) in s.index]
    frac = s.loc[rows].div(s.loc[rows].sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(rows) + 1.0))
    left = np.zeros(len(frac))
    for col, c, lab in (("claims_true", "#1c5cab", "true"), ("claims_false", "#e34948", "false (contradicted)"),
                        ("claims_invalid", "#c9c8c2", "invalid / unknown type")):
        ax.barh(range(len(frac)), frac[col], 0.7, left=left, color=c, label=lab, edgecolor="white", lw=1.5)
        for i, (l0, v) in enumerate(zip(left, frac[col])):
            if v > 0.08:
                ax.text(l0 + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if col != "claims_invalid" else INK)
        left += frac[col].values
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{_llm_label(l)} · {COND_LABEL[c].replace(chr(10), ' ')}" for l, c in rows], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of typed claims")
    ax.legend(ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig09_claims")


# =====================================================================
def fig10_misclassified(df, out):
    w = df[~df.model_correct.astype(bool)]
    if w.empty:
        return
    llms = sorted(df.llm.unique())
    u = _units(w, ["faith_gain", "flip"])
    conds = COND_ORDER + ["attribution_regions"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    bw = 0.8 / len(conds)
    for ax, (m, ttl) in zip(axes, (("faith_gain", "Faithfulness gain"),
                                   ("flip", "Wrong prediction flips when regions removed"))):
        for j, cond in enumerate(conds):
            xs, ms, lo, hi = [], [], [], []
            for i, llm in enumerate(llms):
                v = u[(u.llm == llm) & (u.condition == cond)][m]
                if v.notna().sum() == 0:
                    continue
                c = boot_ci(v)
                xs.append(i + (j - (len(conds) - 1) / 2) * bw); ms.append(v.mean())
                lo.append(v.mean() - c[0]); hi.append(c[1] - v.mean())
            col = COND_COLOR.get(cond, "#d9d8d3")
            ax.bar(xs, ms, bw * 0.92, color=col, yerr=[lo, hi],
                   error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5},
                   label=COND_LABEL.get(cond, "evidence regions\n(ceiling)").replace("\n", " "))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(llms))); ax.set_xticklabels([_llm_label(l) for l in llms])
        ax.set_title(ttl, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Misclassified instances only", x=0.01, y=0.99, ha="left", fontsize=9, fontweight="bold")
    save(fig, out, "fig10_misclassified")


def make_all(full_csv, out):
    df = pd.read_csv(full_csv)
    fig01_framework(out)
    fig03_deletion_curves(out)
    for f in (fig05_main, fig06_cd, fig07_simulatability, fig08_per_dataset, fig09_claims,
              fig10_misclassified):
        try:
            f(df, out)
        except Exception as e:
            print(f"  !! {f.__name__} failed: {e}")
    try:
        fig04_qualitative(out)
    except Exception as e:
        print(f"  !! fig04_qualitative failed: {e}")
