"""
data_io.py  --  data loading + resample indices
===============================================
Uses YOUR project loaders when they are importable (utils.prep_data and
experiment_minirocket_combos.load_resample_indices), so results are on exactly
the same resamples as stage1_baseline.py. Falls back to aeon + a tsml-style
stratified resample otherwise (fold 0 = original train/test split), which makes
the package runnable stand-alone (e.g. in a fresh Colab).
"""

import os
import json
import pickle
import numpy as np

from xai_config import RESAMPLE_ROOT

LOCAL_UCR_ROOT = "ucr_data"    # written by download_ucr.py

try:                                    # your project
    from utils import prep_data as _prep_data
except Exception:                       # stand-alone
    _prep_data = None

try:
    from experiment_minirocket_combos import load_resample_indices as _load_resample_indices
except Exception:
    _load_resample_indices = None


# ---------------------------------------------------------------------
def z_normalize(X, eps=1e-8):
    """Per-series z-normalisation, X: (N, L)."""
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + eps)


def _squeeze_2d(X):
    X = np.asarray(X)
    if X.ndim == 3:                      # (N, 1, L) or (N, L, 1)
        X = X[:, 0, :] if X.shape[1] == 1 else X[:, :, 0]
    return X.astype(np.float32)


def load_dataset(dset_name):
    """
    Returns
    -------
    X      : (N, L) float32, z-normalised, train then test (original split order)
    y      : (N,) str raw labels
    n_train: size of the original train split
    """
    if _prep_data is not None:
        dset, _ = _prep_data(dset_name, repo="ucr_drive", orig_split=True)
        X_train, X_test, y_train, y_test = dset
    elif os.path.exists(os.path.join(LOCAL_UCR_ROOT, dset_name, f"{dset_name}_TRAIN.tsv")):
        import pandas as pd                      # files written by download_ucr.py
        base = os.path.join(LOCAL_UCR_ROOT, dset_name, dset_name)
        tr = pd.read_csv(base + "_TRAIN.tsv", sep="\t", header=None)
        te = pd.read_csv(base + "_TEST.tsv", sep="\t", header=None)
        X_train, y_train = tr.iloc[:, 1:].values, tr.iloc[:, 0].astype(str).values
        X_test, y_test = te.iloc[:, 1:].values, te.iloc[:, 0].astype(str).values
    else:
        from aeon.datasets import load_classification
        X_train, y_train = load_classification(dset_name, split="train")
        X_test, y_test = load_classification(dset_name, split="test")
    X_train, X_test = _squeeze_2d(X_train), _squeeze_2d(X_test)
    X = np.vstack([X_train, X_test])
    y = np.concatenate([np.asarray(y_train), np.asarray(y_test)]).astype(str)
    X = np.nan_to_num(z_normalize(X))
    return X, y, len(X_train)


def resample_indices(dset_name, fold, y, n_train):
    """Train/test indices for a fold (your resample files if available)."""
    if _load_resample_indices is not None and os.path.isdir(RESAMPLE_ROOT):
        idx_tr, idx_te = _load_resample_indices(RESAMPLE_ROOT, dset_name, fold)
        return np.asarray(idx_tr), np.asarray(idx_te)

    n = len(y)
    if fold == 0:
        return np.arange(n_train), np.arange(n_train, n)
    # tsml-style stratified resample: keep the train class counts of the original split
    rng = np.random.RandomState(fold)
    y_tr0 = y[:n_train]
    idx_tr, idx_te = [], []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        k = int((y_tr0 == c).sum())
        idx_tr.append(idx_c[:k])
        idx_te.append(idx_c[k:])
    return np.sort(np.concatenate(idx_tr)), np.sort(np.concatenate(idx_te))


# ---------------------------------------------------------------------
def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def get_dataset_list():
    from xai_config import DATASETS_OVERRIDE, DATASET_ROLES
    from ucr_semantics import dataset_names
    if DATASETS_OVERRIDE:
        return list(DATASETS_OVERRIDE)
    return [n for r in DATASET_ROLES for n in dataset_names(r)]


def in_scope(stem):
    """True if <dataset>__<model>__fold<k> belongs to the current run: its dataset is in
    get_dataset_list() and its fold in EXPLAIN_FOLDS. Lets parallel Colab runs (extra folds,
    extension datasets) share the results folder without computing each other's units."""
    from xai_config import EXPLAIN_FOLDS
    parts = os.path.basename(stem).split("__")
    if len(parts) < 3 or not parts[2].startswith("fold"):
        return True
    try:
        fold = int(parts[2].replace("fold", "").split(".")[0])
    except ValueError:
        return True
    return parts[0] in set(get_dataset_list()) and fold in EXPLAIN_FOLDS
