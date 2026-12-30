"""
stage1_classifiers.py  --  STAGE 1: STRONG CLASSIFIERS
======================================================
Trains every classifier on the 30 resamples (same protocol as
stage1_baseline.py) and records accuracy, macro-F1, parameter count and
timing per fold. Models for the folds in EXPLAIN_FOLDS are saved; later stages
explain THOSE models.

Models
    rdst        Random Dilated Shapelet Transform + RidgeCV     [glass-box, main]
    minirocket  MiniROCKET + RidgeCV                             [black-box ref.]
    tcn         your TCN (or any Keras model)                    [neural, IG]

Claim this stage supports in the paper:
    "The explained model is not a toy: RDST is within X points of MiniROCKET
     on the semantic subset, so explanations are of a competitive classifier."

Resumable: a dataset whose <dset>_folds.csv exists is skipped.
"""

import os
import numpy as np
import pandas as pd
from time import time

os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import warnings
warnings.filterwarnings("ignore")

import xai_config as C
from data_io import load_dataset, resample_indices, get_dataset_list
from models import make_model, is_neural, save_model, KerasModel

OUT_DIR = C.DIRS["stage1"]


def run_sklearn_model(label, X, y_enc, y_raw, n_train, dset_name, meta_base):
    rows = []
    for fold in range(C.N_FOLDS):
        idx_tr, idx_te = resample_indices(dset_name, fold, y_raw, n_train)
        m = make_model(label, fold)
        t0 = time(); m.fit(X[idx_tr], y_enc[idx_tr]); fit_s = time() - t0
        t0 = time(); pred = m.predict(X[idx_te]); pred_s = time() - t0
        acc = accuracy_score(y_enc[idx_te], pred)
        f1 = f1_score(y_enc[idx_te], pred, average="macro")
        rows.append({"fold": fold, "model": label, "acc": acc, "f1": f1,
                     "fit_s": fit_s, "predict_s": pred_s, "params": m.n_params()})
        if fold in C.EXPLAIN_FOLDS:
            save_model(m, dset_name, label, fold,
                       dict(meta_base, idx_tr=idx_tr, idx_te=idx_te, fold=fold))
        print(f" [{label}] fold {fold:02d} | acc={acc:.4f} f1={f1:.4f} fit={fit_s:.1f}s")
    return rows


def run_neural_model(label, X, y_enc, y_raw, n_train, dset_name, meta_base):
    """Graph-reuse pattern (as in stage1_baseline.py) when your helpers exist."""
    rows = []
    km = KerasModel(kind=label).build(X.shape[1], meta_base["n_classes"])
    try:
        from common import initialize_and_save_states, restore_optimizer_state
        sample_n = min(C.BATCH_SIZE, len(X))
        init_w, init_opt = initialize_and_save_states(km.model, X[:sample_n, :, None], y_enc[:sample_n])
        reset = lambda: (km.model.set_weights(init_w), restore_optimizer_state(km.model, init_opt))
    except ImportError:
        reset = lambda: km.build(X.shape[1], meta_base["n_classes"])   # rebuild each fold

    for fold in range(C.N_FOLDS):
        idx_tr, idx_te = resample_indices(dset_name, fold, y_raw, n_train)
        if fold > 0:
            reset()
        t0 = time(); km.fit(X[idx_tr], y_enc[idx_tr], X[idx_te], y_enc[idx_te]); fit_s = time() - t0
        t0 = time(); pred = km.predict(X[idx_te]); pred_s = time() - t0
        acc = accuracy_score(y_enc[idx_te], pred)
        f1 = f1_score(y_enc[idx_te], pred, average="macro")
        rows.append({"fold": fold, "model": label, "acc": acc, "f1": f1,
                     "fit_s": fit_s, "predict_s": pred_s, "params": km.n_params()})
        if fold in C.EXPLAIN_FOLDS:
            save_model(km, dset_name, label, fold,
                       dict(meta_base, idx_tr=idx_tr, idx_te=idx_te, fold=fold))
        print(f" [{label}] fold {fold:02d} | acc={acc:.4f} f1={f1:.4f} fit={fit_s:.1f}s")
    return rows


def run_dataset(dset_name):
    fold_csv = os.path.join(OUT_DIR, f"{dset_name}_folds.csv")
    if os.path.exists(fold_csv):
        print(f"[{dset_name}] already done -> skip")
        return pd.read_csv(fold_csv)

    X, y_raw, n_train = load_dataset(dset_name)
    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    meta_base = {"dataset": dset_name, "L": X.shape[1], "n_classes": len(le.classes_),
                 "classes": [str(c) for c in le.classes_], "n_train_orig": n_train}
    print(f"\n=== {dset_name}: N={len(X)} L={X.shape[1]} classes={len(le.classes_)} ===")

    rows = []
    for label in C.MODELS:
        print(f"\n[{dset_name}] model = {label}")
        try:
            if is_neural(label):
                rows += run_neural_model(label, X, y_enc, y_raw, n_train, dset_name, meta_base)
            else:
                rows += run_sklearn_model(label, X, y_enc, y_raw, n_train, dset_name, meta_base)
        except ImportError as e:
            print(f" !! skipping {label} ({e})")

    df = pd.DataFrame(rows)
    df["dataset"] = dset_name
    df.to_csv(fold_csv, index=False)
    return df


def summarise(all_folds):
    df = pd.concat(all_folds, ignore_index=True)
    summ = (df.groupby(["dataset", "model"])
              .agg(mean_acc=("acc", "mean"), std_acc=("acc", "std"),
                   mean_f1=("f1", "mean"), std_f1=("f1", "std"),
                   params=("params", "first"), fit_time=("fit_s", "mean"),
                   pred_time=("predict_s", "mean"), n_folds=("fold", "count"))
              .reset_index())
    summ.to_csv(os.path.join(OUT_DIR, "ALL_DATASETS_CLASSIFIERS.csv"), index=False)
    piv = summ.pivot(index="dataset", columns="model", values="mean_acc")
    print("\nMean accuracy per dataset:\n", piv.round(4))
    print("\nAverage rank (1 = best):\n", piv.rank(axis=1, ascending=False).mean().round(2))
    return summ


if __name__ == "__main__":
    all_folds = []
    for dset_name in get_dataset_list():
        try:
            all_folds.append(run_dataset(dset_name))
        except Exception as e:
            print(f" !! {dset_name} failed: {e}")
    if all_folds:
        summarise(all_folds)
    print("\n=== STAGE 1 COMPLETE ===")
