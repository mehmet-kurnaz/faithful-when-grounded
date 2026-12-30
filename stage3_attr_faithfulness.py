"""
stage3_attr_faithfulness.py  --  STAGE 3: IS THE EVIDENCE ITSELF FAITHFUL?
=========================================================================
Before asking an LLM to talk about an attribution we check the attribution:
segment-level deletion curves (MoRF = most-relevant-first, LeRF = least-
relevant-first) under three fill strategies (interp / mean / noise).

Per instance:
    aopc_morf   mean score drop when deleting top segments       (higher = better)
    aopc_rand   same with random segment order                   (control)
    aopc_gain   aopc_morf - aopc_rand                            (> 0 required)
    abpc        area between LeRF and MoRF curves                (higher = better)
    flip_morf   fraction of deletion steps that flip the label

Output: per-instance CSV + mean curves (npz) for the report figure.
"""

import os
import glob
import warnings
warnings.filterwarnings("ignore")   # RDST nan->0 notices, keras optimizer-restore notices
import numpy as np
import pandas as pd

import xai_config as C
from models import load_model
from attribution import deletion_curves, curve_metrics

IN_DIR, OUT_DIR = C.DIRS["stage2"], C.DIRS["stage3"]


def run(npz_path):
    base = os.path.basename(npz_path).replace(".npz", "")
    out_csv = os.path.join(OUT_DIR, f"{base}.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv)
    dset_name, label, fold = base.split("__")
    fold = int(fold.replace("fold", ""))
    d = np.load(npz_path, allow_pickle=True)
    model, _ = load_model(dset_name, label, fold)
    X, targets = d["X"], d["y_pred"]
    correct = d["y_true"] == d["y_pred"]

    rows, curves_out = [], {}
    for method in d["methods"]:
        A = d[f"attr_{method}"]
        for fill in C.PERTURBATIONS:
            cur = deletion_curves(model, X, targets, A, fill=fill)
            met = curve_metrics(cur)
            curves_out[f"{method}__{fill}__morf"] = cur["p_morf"].mean(0)
            curves_out[f"{method}__{fill}__lerf"] = cur["p_lerf"].mean(0)
            curves_out[f"{method}__{fill}__rand"] = cur["p_rand"].mean(0)
            for i in range(len(X)):
                rows.append({"dataset": dset_name, "model": label, "fold": fold,
                             "instance": i, "correct": bool(correct[i]),
                             "method": method, "fill": fill,
                             **{k: float(v[i]) for k, v in met.items()}})
        print(f"  {base} {method:>9s}: aopc_gain(interp)="
              f"{np.mean([r['aopc_gain'] for r in rows if r['method'] == method and r['fill'] == 'interp']):+.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    np.savez(os.path.join(OUT_DIR, f"{base}__curves.npz"), **curves_out)
    return df


if __name__ == "__main__":
    dfs = []
    try:
        from data_io import in_scope
    except ImportError:      # an older data_io already loaded in this process
        def in_scope(stem):
            return True
    for p in sorted(glob.glob(os.path.join(IN_DIR, "*.npz"))):
        stem = os.path.basename(p)[:-4]
        if not in_scope(stem):          # other runs' units: only collected if already done
            q = os.path.join(OUT_DIR, f"{stem}.csv")
            if os.path.exists(q):
                dfs.append(pd.read_csv(q))
            continue
        try:
            dfs.append(run(p))
        except Exception as e:
            print(f" !! {p} failed: {e}")
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        summ = (df.groupby(["dataset", "model", "method", "fill"])
                  [["aopc_morf", "aopc_rand", "aopc_gain", "abpc", "flip_morf", "flip_rand"]]
                  .mean().reset_index())
        summ.to_csv(os.path.join(OUT_DIR, "ALL_ATTR_FAITHFULNESS.csv"), index=False)
        print(summ[summ.fill == "interp"].groupby(["model", "method"])[["aopc_gain", "abpc"]]
              .mean().round(4))
    print("\n=== STAGE 3 COMPLETE ===")
