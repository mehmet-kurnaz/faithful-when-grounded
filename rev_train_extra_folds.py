"""
rev_train_extra_folds.py  --  save trained models for additional explain folds
=============================================================================
Stage 1 skips a dataset whose accuracy file already exists, so it will not save
models for new explain folds. This script trains ONLY the missing
(dataset, model, fold) models, on exactly the same resample as stage 1, and
saves them where stages 2-6 look for them. Accuracy results are untouched.

    XAI_EXPLAIN_FOLDS=0,1,2,3,4 python rev_train_extra_folds.py
    # then the normal pipeline handles the new folds (existing files are skipped):
    XAI_EXPLAIN_FOLDS=0,1,2,3,4 python run_all.py 2 3 4 5 6
"""

import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder

import xai_config as C
from data_io import load_dataset, resample_indices, get_dataset_list
from models import make_model, is_neural, save_model, model_path


def exists(dset, label, fold):
    p = model_path(dset, label, fold)
    return os.path.exists(p + ".pkl") or os.path.exists(p + ".meta.pkl")


if __name__ == "__main__":
    labels = [m for m in C.MODELS if not is_neural(m)]        # TCN was excluded from the paper
    for dset in get_dataset_list():
        todo = [(l, f) for l in labels for f in C.EXPLAIN_FOLDS if not exists(dset, l, f)]
        if not todo:
            continue
        X, y_raw, n_train = load_dataset(dset)
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        meta_base = {"dataset": dset, "L": X.shape[1], "n_classes": len(le.classes_),
                     "classes": [str(c) for c in le.classes_], "n_train_orig": n_train}
        for label, fold in todo:
            idx_tr, idx_te = resample_indices(dset, fold, y_raw, n_train)
            m = make_model(label, fold)
            m.fit(X[idx_tr], y[idx_tr])
            acc = float((m.predict(X[idx_te]) == y[idx_te]).mean())
            save_model(m, dset, label, fold, dict(meta_base, idx_tr=idx_tr, idx_te=idx_te, fold=fold))
            print(f"  {dset}/{label}/fold{fold}: saved (acc={acc:.4f})")
    print("\n=== EXTRA FOLDS SAVED ===")
