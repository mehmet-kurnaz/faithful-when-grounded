"""
rev_claims.py  --  validating the programmatic claim checker (roadmap #5)
========================================================================
    python rev_claims.py kit      # sample claims -> two annotation workbooks + key
    python rev_claims.py kappa    # after annotation: agreement tables
    python rev_claims.py tol      # claim accuracy at tolerance 0.1 / 0.25 / 0.5 SD

kit   REV_N_CLAIMS (default 300) claims from the fold-0 explanations of the
      explainer LLMs, stratified by claim type and checker verdict. Each item
      has a picture (series, shaded region, typical series of the predicted and
      runner-up class) and the claim in plain words. annotate_A.xlsx and
      annotate_B.xlsx are identical; two people fill the "label" column
      independently (1 = true, 0 = false, leave empty if impossible to tell).
      The checker's verdicts are in claims_key.csv; annotators must not see it.
kappa Cohen's kappa annotator A vs B, each annotator vs the checker, and the
      majority (A and B agree) vs the checker; confusion tables per claim type.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd

import xai_config as C
from prompts import CLAIM_TYPES
from explain_eval import clean_regions, verify_claim
from rev_common import REV, Stem, stems, read_jsonl

OUT = REV["claims"]
N = int(os.environ.get("REV_N_CLAIMS", 300))
EXCLUDE_LLMS = {"template"}


def all_claims(tol=C.CLAIM_TOL, with_stem=False):
    rows = []
    for stem in stems(folds=[0]):
        S = Stem(stem, need_model=False)
        for p in sorted(glob.glob(os.path.join(C.DIRS["stage5"], f"{stem}__*.jsonl"))):
            for r in read_jsonl(p):
                if r["llm"] in EXCLUDE_LLMS:
                    continue
                i = r["instance"]
                rec = S.recs[i]
                x = S.x(i)
                parsed = r["parsed"] or {}
                regs = clean_regions(parsed.get("key_regions"), len(x))
                for k, cl in enumerate(parsed.get("claims") or []):
                    try:
                        s, e = regs[int(cl["region"])]
                        t = str(cl["type"])
                    except Exception:
                        continue
                    if t not in CLAIM_TYPES:
                        continue
                    ok = {f"ok_{tt}": verify_claim(t, x, s, e, S.protos.get(rec["y_pred"]),
                                                   S.protos.get(rec["c_other"]), tol=tt)
                          for tt in (tol if isinstance(tol, (list, tuple)) else [tol])}
                    row = {"stem": stem, "dataset": S.dataset, "model": S.label, "llm": r["llm"],
                           "condition": r["condition"], "instance": i, "claim_no": k,
                           "type": t, "start": s, "end": e, **ok}
                    rows.append((row, S) if with_stem else row)
    return rows


def kit():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage

    items = all_claims(with_stem=True)
    df = pd.DataFrame([r for r, _ in items])
    df["verdict"] = df[f"ok_{C.CLAIM_TOL}"].astype(int)
    rng = np.random.default_rng(0)
    strata = df.groupby(["type", "verdict"]).groups
    per = max(1, N // len(strata))
    pick = []
    for idx in strata.values():
        idx = list(idx)
        pick += list(rng.choice(idx, min(per, len(idx)), replace=False))
    rest = [i for i in df.index if i not in set(pick)]
    if len(pick) < N:
        pick += list(rng.choice(rest, min(N - len(pick), len(rest)), replace=False))
    rng.shuffle(pick)

    img_dir = os.path.join(OUT, "images")
    os.makedirs(img_dir, exist_ok=True)
    key = []
    for n, j in enumerate(pick):
        row, S = items[j]
        rec = S.recs[row["instance"]]
        x = S.x(row["instance"])
        fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=110)
        ax.axvspan(row["start"] - 0.5, row["end"] + 0.5, color="#f2c14e", alpha=0.35, lw=0)
        if rec["y_pred"] in S.protos:
            ax.plot(S.protos[rec["y_pred"]], "--", color="#2f6fd6", lw=1, label="typical series, predicted class")
        if rec["c_other"] in S.protos:
            ax.plot(S.protos[rec["c_other"]], "--", color="#999999", lw=1, label="typical series, runner-up class")
        ax.plot(x, color="black", lw=1.3, label="series")
        ax.set_title(f"item {n + 1}: region t{row['start']}-t{row['end']}", fontsize=9)
        ax.legend(fontsize=6, loc="upper right")
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        f = os.path.join(img_dir, f"item_{n + 1:03d}.png")
        fig.savefig(f)
        plt.close(fig)
        key.append({"item": n + 1, **{k: v for k, v in row.items() if not k.startswith("ok_")},
                    "checker": row["verdict"] if "verdict" in row else int(row[f"ok_{C.CLAIM_TOL}"])})

    for who in ("A", "B"):
        wb = Workbook()
        ws = wb.active
        ws.title = "claims"
        ws.append(["item", "claim about the shaded region", "label (1 true / 0 false / empty = cannot tell)",
                   "comment", "picture"])
        ws.column_dimensions["B"].width = 55
        ws.column_dimensions["C"].width = 22
        ws.column_dimensions["E"].width = 90
        for k in key:
            r = ws.max_row + 1
            ws.append([k["item"], CLAIM_TYPES[k["type"]], None, None])
            ws.row_dimensions[r].height = 200
            im = XLImage(os.path.join(img_dir, f"item_{k['item']:03d}.png"))
            im.width, im.height = 640, 240
            ws.add_image(im, f"E{r}")
        wb.save(os.path.join(OUT, f"annotate_{who}.xlsx"))
    pd.DataFrame(key).to_csv(os.path.join(OUT, "claims_key.csv"), index=False)
    print(f"kit: {len(key)} items -> {OUT}/annotate_A.xlsx, annotate_B.xlsx (key: claims_key.csv)")


def kappa():
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(os.path.join(OUT, "claims_key.csv"))
    lab = {}
    for who in ("A", "B"):
        a = pd.read_excel(os.path.join(OUT, f"annotate_{who}.xlsx"))
        lab[who] = a.set_index("item").iloc[:, 1]
    df = key.set_index("item").join(pd.DataFrame({"A": lab["A"], "B": lab["B"]}))
    res = []

    def k(a, b, name, sub=df):
        m = sub[[a, b]].dropna()
        if len(m) > 1:
            res.append({"pair": name, "n": len(m), "agreement": float((m[a] == m[b]).mean()),
                        "kappa": float(cohen_kappa_score(m[a].astype(int), m[b].astype(int)))})
    k("A", "B", "annotator A vs B")
    k("A", "checker", "annotator A vs checker")
    k("B", "checker", "annotator B vs checker")
    agree = df[(df.A == df.B) & df.A.notna()].copy()
    agree["human"] = agree["A"]
    k("human", "checker", "A=B consensus vs checker", agree)
    pd.DataFrame(res).to_csv(os.path.join(OUT, "kappa.csv"), index=False)
    by = (agree.groupby("type").apply(lambda g: pd.Series({
        "n": len(g), "agreement": (g.human == g.checker).mean(),
        "checker_true_human_false": ((g.checker == 1) & (g.human == 0)).sum(),
        "checker_false_human_true": ((g.checker == 0) & (g.human == 1)).sum()})))
    by.to_csv(os.path.join(OUT, "agreement_by_type.csv"))
    print(pd.DataFrame(res).round(3)); print(by.round(3))


def tol():
    tols = [0.1, 0.25, 0.5]
    df = pd.DataFrame(all_claims(tol=tols))
    g = df.groupby(["llm", "condition"])[[f"ok_{t}" for t in tols]].mean()
    g.columns = [f"claim_acc_tol_{t}" for t in tols]
    g.to_csv(os.path.join(OUT, "tolerance_sweep.csv"))
    print(g.round(3))


if __name__ == "__main__":
    {"kit": kit, "kappa": kappa, "tol": tol}[sys.argv[1] if len(sys.argv) > 1 else "kit"]()
