"""
rev_common.py  --  shared helpers for the revision analyses (rev_*.py)
=====================================================================
The revision scripts never overwrite the original results. They read
results/xai/stage* and write to results/xai_rev/<analysis>/.

    REV["template"]     template (no-LLM) baseline: explained by stage 6 itself
    REV["ablation"]     evidence-ablation explanations (+ RDST shapelet-evidence arm)
    REV["downsample"]   explanations with 32 / 128 / full-resolution series
    REV["eval_*"]       evaluations of the above (rev_eval.py)
    REV["fills"]        region faithfulness under 4 fills and 100+ random sets
    REV["sim"]          simulatability clean-up (LAS, stripped, second judge)
    REV["claims"]       claim-checker validation kit + tolerance sweep
    REV["metrics"]      segment-count / insertion / single-segment robustness
    REV["stability"]    shapelet-contribution stability (alpha, resamples)
    REV["select"]       attribution selection without reuse of the evaluation
    REV["tables"]       final tables (rev_stats.py)
"""

import os
import glob
import json
import numpy as np

import xai_config as C
from data_io import load_json, load_dataset
from models import load_model
from ucr_semantics import domain_text

REV_ROOT = C.RESULTS_ROOT.replace("results/xai", "results/xai_rev", 1)
REV = {k: os.path.join(REV_ROOT, k) for k in
       ["template", "ablation", "downsample", "eval_ablation", "eval_downsample",
        "fills", "sim", "claims", "metrics", "stability", "select", "tables", "cache"]}
for _d in REV.values():
    os.makedirs(_d, exist_ok=True)


def stems(models=None, folds=None, datasets=None):
    """All <dset>__<model>__fold<k> that have stage-4 evidence."""
    out = []
    for p in sorted(glob.glob(os.path.join(C.DIRS["stage4"], "*.json"))):
        stem = os.path.basename(p)[:-5]
        try:
            ds, m, f = stem.split("__")
        except ValueError:
            continue
        fold = int(f.replace("fold", ""))
        if models and m not in models:
            continue
        if folds is not None and fold not in folds:
            continue
        if datasets and ds not in datasets:
            continue
        out.append(stem)
    return out


class Stem:
    """Everything the revision needs for one (dataset, model, fold)."""

    def __init__(self, stem, need_model=True):
        self.stem = stem
        self.dataset, self.label, f = stem.split("__")
        self.fold = int(f.replace("fold", ""))
        self.d = np.load(os.path.join(C.DIRS["stage2"], f"{stem}.npz"), allow_pickle=True)
        self.E = load_json(os.path.join(C.DIRS["stage4"], f"{stem}.json"))
        pz = np.load(os.path.join(C.DIRS["stage4"], f"{stem}__prototypes.npz"))
        self.protos = {int(k): pz[k] for k in pz.files}
        self.names = self.E["class_names"]
        self.domain = domain_text(self.dataset)
        self.recs = {r["instance"]: r for r in self.E["records"]}
        shp = os.path.join(C.DIRS["stage2"], f"{stem}__shapelets.json")
        self.shapelets = load_json(shp) if os.path.exists(shp) else None
        self.model, self.meta = load_model(self.dataset, self.label, self.fold) if need_model else (None, None)
        self._train = None

    def x(self, i):
        return self.d["X"][i]

    def attr(self, i, key=None):
        key = key or self.recs[i]["attribution_used"]
        return self.d[f"attr_{key}"][i]

    def train(self):
        """(X_tr, y_tr, model predictions on X_tr), cached on disk per stem."""
        if self._train is None:
            X, y_raw, _ = load_dataset(self.dataset)
            y_enc = np.searchsorted(np.array(self.meta["classes"]), y_raw)
            idx_tr = np.asarray(self.meta["idx_tr"])
            cache = os.path.join(REV["cache"], f"{self.stem}__train_pred.npy")
            if os.path.exists(cache):
                pred = np.load(cache)
            else:
                pred = self.model.predict(X[idx_tr])
                np.save(cache, pred)
            self._train = (X[idx_tr], y_enc[idx_tr], pred)
        return self._train


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_keys(path, keys=("instance", "condition")):
    if not os.path.exists(path):
        return set()
    return {tuple(r[k] for k in keys) for r in read_jsonl(path)}


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
