"""
rev_shapelet_stability.py  --  how stable are the RDST shapelet contributions? (roadmap #8)
=========================================================================================
(a) Ridge regularisation. The RDST ridge is refitted on the same training
    features with alpha x {0.01, 0.1, 10, 100} and with alpha = 1, 100, 10^4
    (the cross-validated alpha is the reference). For every explained instance: overlap of the top-5
    shapelets (by id), Spearman correlation of the time-domain maps, and
    whether the prediction is unchanged.
(b) Resamples. The fold-0 explained instances are re-explained by the models
    of the other explain folds (only instances that are NOT in that fold's
    training set). Shapelet ids differ between resamples, so the comparison is
    on the time-domain maps: Spearman rho and Jaccard overlap of the top-20 %
    time points. Occlusion maps of RDST and MiniROCKET get the same test, as a
    reference for what "stable" means.

Output: results/xai_rev/stability/alpha.csv and resamples.csv
Run (b) after rev_train_extra_folds.py with XAI_EXPLAIN_FOLDS=0,1,2,3,4.
"""

import os
import copy
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeClassifier

import xai_config as C
from models import load_model, model_path
from attribution import occlusion_attribution
from rev_common import REV, Stem, stems

FACTORS = [0.01, 0.1, 10.0, 100.0]
# RidgeClassifierCV often picks the smallest alpha of its grid when features
# outnumber training series; relative factors then barely move the solution,
# so fixed values across the whole grid are tested as well.
ABSOLUTE = [1.0, 1e2, 1e4]


def rho(a, b):
    return float(spearmanr(a, b).correlation) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def jaccard_top(a, b, frac=0.2):
    k = max(1, int(round(frac * len(a))))
    A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


def alpha_part():
    rows = []
    for stem in stems(models=["rdst"], folds=[0]):
        S = Stem(stem)
        X_tr, y_tr, _ = S.train()
        Z = S.model.scaler.transform(S.model.transformer.transform(X_tr[:, None, :]))
        a0 = float(S.model.ridge.alpha_)
        base = {i: S.model.shapelet_contributions(S.x(i), S.recs[i]["y_pred"], S.recs[i]["c_other"])
                for i in S.recs}
        alphas = sorted({a0 * f for f in FACTORS} | {a for a in ABSOLUTE if a != a0})
        for alpha in alphas:
            fct = alpha / a0
            m2 = copy.copy(S.model)
            m2.ridge = RidgeClassifier(alpha=alpha).fit(Z, y_tr)
            pred2 = m2.predict(S.d["X"])
            for i, rec in S.recs.items():
                info0, attr0, _ = base[i]
                info1, attr1, _ = m2.shapelet_contributions(S.x(i), rec["y_pred"], rec["c_other"])
                top0 = {d["shapelet_id"] for d in info0[:5]}
                top1 = {d["shapelet_id"] for d in info1[:5]}
                rows.append({"dataset": S.dataset, "alpha_cv": a0, "alpha": alpha, "factor": fct,
                             "log10_alpha": round(float(np.log10(alpha)), 2), "instance": i,
                             "top5_overlap": len(top0 & top1) / 5, "map_rho": rho(attr0, attr1),
                             "same_prediction": bool(pred2[i] == rec["y_pred"])})
        print(f"  alpha: {stem} done (alpha_cv={a0:.3g})")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REV["stability"], "alpha.csv"), index=False)
    print(df.groupby("log10_alpha")[["top5_overlap", "map_rho", "same_prediction"]].mean().round(3))


def resample_part():
    rows = []
    other = [f for f in C.EXPLAIN_FOLDS if f != 0]
    for stem in stems(folds=[0]):
        S = Stem(stem)
        gidx = S.d["global_idx"]
        for k in other:
            p = model_path(S.dataset, S.label, k)
            if not os.path.exists(p + ".pkl"):
                continue
            mk, meta_k = load_model(S.dataset, S.label, k)
            ok = np.where(~np.isin(gidx, np.asarray(meta_k["idx_tr"])))[0]
            if len(ok) == 0:
                continue
            Xs, tg = S.d["X"][ok], S.d["y_pred"][ok]
            occ_k = occlusion_attribution(mk, Xs, tg)
            for j, i in enumerate(ok):
                row = {"dataset": S.dataset, "model": S.label, "fold_other": k, "instance": int(i),
                       "occ_rho": rho(S.d["attr_occlusion"][i], occ_k[j]),
                       "occ_jacc20": jaccard_top(S.d["attr_occlusion"][i], occ_k[j])}
                if S.label == "rdst" and "attr_shapelet" in S.d:
                    _, a_k, _ = mk.shapelet_contributions(S.x(i), S.recs[i]["y_pred"], S.recs[i]["c_other"])
                    row.update(shp_rho=rho(S.d["attr_shapelet"][i], a_k),
                               shp_jacc20=jaccard_top(S.d["attr_shapelet"][i], a_k))
                rows.append(row)
        print(f"  resamples: {stem} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REV["stability"], "resamples.csv"), index=False)
    if len(df):
        print(df.groupby("model")[[c for c in df if c.endswith(("rho", "jacc20"))]].mean().round(3))


if __name__ == "__main__":
    import sys
    part = sys.argv[1] if len(sys.argv) > 1 else "both"
    if part in ("alpha", "both"):
        alpha_part()
    if part in ("resamples", "both"):
        resample_part()
    print("\n=== SHAPELET STABILITY COMPLETE ===")
