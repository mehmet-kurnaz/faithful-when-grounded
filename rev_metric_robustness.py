"""
rev_metric_robustness.py  --  are the attribution-validation results metric-specific? (roadmap #7)
=================================================================================================
For every explained instance and attribution method of stage 2 (explain fold 0):

  deletion AOPC gain / ABPC with 10 and 40 segments (stage 3 used 20)
  insertion: start from a series whose segments are all replaced by the series
             mean, put segments back most-relevant-first (and in random order);
             ins_gain = mean score recovered by the ranking minus by random order
  single-segment deletion: remove each of the 20 segments ALONE (interpolation)
             and correlate the attribution mass of the segment with the score
             drop it causes (Spearman rho per instance), which does not depend
             on removing large parts of the series at once

Output: results/xai_rev/metrics/<stem>.csv (+ ALL.csv)
"""

import os
import glob
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import xai_config as C
from models import load_model
from attribution import deletion_curves, curve_metrics, fill_masked, segment_bounds
from rev_common import REV

SEGMENTS = [int(s) for s in os.environ.get("REV_SEGMENTS", "10,40").split(",")]
N_RAND = C.N_RANDOM_RANKINGS


def insertion(model, X, targets, A, n_segments=C.N_SEGMENTS, max_frac=C.DELETION_MAX_FRAC, seed=0):
    rng = np.random.default_rng(seed)
    n, L = X.shape
    segs = segment_bounds(L, n_segments)
    S, K = len(segs), int(np.ceil(max_frac * len(segs)))
    batch, index = [], []
    for i in range(n):
        sc = np.array([A[i, s:e].sum() for s, e in segs])
        orders = [("rank", np.argsort(-sc))] + [("rand", rng.permutation(S)) for _ in range(N_RAND)]
        for kind, o in orders:
            for k in range(K + 1):
                keep = np.zeros(L, bool)
                for j in o[:k]:
                    keep[segs[j][0]:segs[j][1]] = True
                batch.append(fill_masked(X[i], ~keep, "mean")); index.append((i, kind, k))
    P = model.proba(np.asarray(batch, np.float32))
    rank = np.zeros((n, K + 1)); rand = np.zeros((n, K + 1))
    for (i, kind, k), p in zip(index, P):
        if kind == "rank":
            rank[i, k] = p[targets[i]]
        else:
            rand[i, k] += p[targets[i]] / N_RAND
    ins_rank = (rank[:, 1:] - rank[:, :1]).mean(1)
    ins_rand = (rand[:, 1:] - rand[:, :1]).mean(1)
    return ins_rank, ins_rand


def single_segment(model, X, targets, A, n_segments=C.N_SEGMENTS):
    n, L = X.shape
    segs = segment_bounds(L, n_segments)
    batch = []
    for i in range(n):
        batch.append(X[i])
        for s, e in segs:
            m = np.zeros(L, bool); m[s:e] = True
            batch.append(fill_masked(X[i], m, "interp"))
    P = model.proba(np.asarray(batch, np.float32)).reshape(n, len(segs) + 1, -1)
    rho = np.full(n, np.nan)
    for i in range(n):
        drops = P[i, 0, targets[i]] - P[i, 1:, targets[i]]
        sc = np.array([A[i, s:e].sum() for s, e in segs])
        if np.std(drops) > 0 and np.std(sc) > 0:
            rho[i] = spearmanr(sc, drops).correlation
    return rho


def run(npz_path):
    stem = os.path.basename(npz_path)[:-4]
    out = os.path.join(REV["metrics"], f"{stem}.csv")
    if os.path.exists(out):
        return pd.read_csv(out)
    ds, label, f = stem.split("__")
    d = np.load(npz_path, allow_pickle=True)
    model, _ = load_model(ds, label, int(f.replace("fold", "")))
    X, t = d["X"], d["y_pred"]
    rows = []
    for method in d["methods"]:
        A = d[f"attr_{method}"]
        rec = {i: {"dataset": ds, "model": label, "method": method, "instance": i}
               for i in range(len(X))}
        for ns in SEGMENTS:
            met = curve_metrics(deletion_curves(model, X, t, A, fill="interp", n_segments=ns))
            for i in rec:
                rec[i][f"aopc_gain_seg{ns}"] = float(met["aopc_gain"][i])
                rec[i][f"abpc_seg{ns}"] = float(met["abpc"][i])
        ir, ia = insertion(model, X, t, A)
        rho = single_segment(model, X, t, A)
        for i in rec:
            rec[i].update(ins_rank=float(ir[i]), ins_rand=float(ia[i]),
                          ins_gain=float(ir[i] - ia[i]), single_seg_rho=float(rho[i]))
        rows += rec.values()
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  {stem}: done")
    return df


if __name__ == "__main__":
    dfs = []
    for p in sorted(glob.glob(os.path.join(C.DIRS["stage2"], "*__fold0.npz"))):
        try:
            dfs.append(run(p))
        except Exception as e:
            print(f" !! {p} failed: {e}")
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(os.path.join(REV["metrics"], "ALL.csv"), index=False)
        cols = [c for c in df if c.startswith(("aopc", "abpc", "ins_gain", "single"))]
        print(df.groupby(["model", "method"])[cols].mean().round(3))
    print("\n=== METRIC ROBUSTNESS COMPLETE ===")
