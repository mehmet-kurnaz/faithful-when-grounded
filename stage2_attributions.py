"""
stage2_attributions.py  --  STAGE 2: ATTRIBUTIONS
=================================================
For every (dataset, model, explain-fold):
  1. pick the test instances to explain: up to N_CORRECT_PER_CLASS correctly
     classified per predicted class + up to N_MISCLASSIFIED errors
  2. compute attribution maps for the model's PREDICTED class:
        rdst        shapelet (exact, glass-box) + occlusion
        minirocket  occlusion
        tcn         integrated gradients + occlusion
        all         random (control)
Output: <dset>__<model>__fold<k>.npz  (+ shapelet json for RDST)
"""

import os
import zlib
import warnings
warnings.filterwarnings("ignore")   # RDST nan->0 notices, keras optimizer-restore notices
import numpy as np

import xai_config as C
from data_io import load_dataset, get_dataset_list, save_json
from models import load_model, model_path, is_neural
from attribution import (occlusion_attribution, integrated_gradients,
                         random_attribution, shapelet_attribution)

OUT_DIR = C.DIRS["stage2"]


def select_instances(y_true, y_pred, n_correct=C.N_CORRECT_PER_CLASS,
                     n_wrong=C.N_MISCLASSIFIED, seed=C.EXPLAIN_SEED):
    rng = np.random.default_rng(seed)
    sel = []
    for c in np.unique(y_pred):
        ok = np.where((y_pred == c) & (y_true == c))[0]
        sel += list(rng.choice(ok, min(n_correct, len(ok)), replace=False))
    wrong = np.where(y_pred != y_true)[0]
    sel += list(rng.choice(wrong, min(n_wrong, len(wrong)), replace=False))
    return np.array(sorted(sel), dtype=int)


def run(dset_name, label, fold):
    out = os.path.join(OUT_DIR, f"{dset_name}__{label}__fold{fold}.npz")
    if os.path.exists(out):
        print(f"  exists -> skip {os.path.basename(out)}")
        return
    if not (os.path.exists(model_path(dset_name, label, fold) + ".pkl")
            or os.path.exists(model_path(dset_name, label, fold) + ".meta.pkl")):
        print(f"  no saved model for {dset_name}/{label}/fold{fold} -> run stage 1")
        return

    model, meta = load_model(dset_name, label, fold)
    X, y_raw, _ = load_dataset(dset_name)
    y_enc = np.searchsorted(np.array(meta["classes"]), y_raw)
    idx_te = np.asarray(meta["idx_te"])
    Xte, yte = X[idx_te], y_enc[idx_te]

    P = model.proba(Xte)
    pred = P.argmax(1)
    loc = select_instances(yte, pred)
    Xs, P_s = Xte[loc], P[loc]
    order = np.argsort(-P_s, axis=1)
    c_pred, c_other = order[:, 0], order[:, 1]
    print(f"  {dset_name}/{label}: explaining {len(loc)} instances "
          f"({int((yte[loc] != pred[loc]).sum())} misclassified)")

    attrs = {}
    methods = C.ATTR_METHODS.get(label, ["occlusion"])
    shp_info = None
    if "shapelet" in methods:
        A, shp_info = [], []
        for i in range(len(loc)):
            a, info = shapelet_attribution(model, Xs[i], c_pred[i], c_other[i])
            A.append(a)
            shp_info.append(info[:C.N_TOP_SHAPELETS * 4])        # keep the strongest only
        attrs["shapelet"] = np.array(A)
    if "occlusion" in methods:
        attrs["occlusion"] = occlusion_attribution(model, Xs, c_pred)
    if "ig" in methods and is_neural(label):
        attrs["ig"] = integrated_gradients(model.model, Xs, c_pred)
    rng = np.random.default_rng([C.EXPLAIN_SEED + 1, zlib.crc32(f"{dset_name}/{label}/{fold}".encode())])
    attrs["random"] = np.array([random_attribution(X.shape[1], rng) for _ in range(len(loc))])

    np.savez_compressed(
        out, global_idx=idx_te[loc], X=Xs, y_true=yte[loc], y_pred=c_pred, c_other=c_other,
        proba=P_s, methods=np.array(list(attrs.keys())),
        **{f"attr_{k}": v for k, v in attrs.items()})
    if shp_info is not None:
        save_json(shp_info, out.replace(".npz", "__shapelets.json"))


if __name__ == "__main__":
    for dset_name in get_dataset_list():
        for label in C.MODELS:
            for fold in C.EXPLAIN_FOLDS:
                try:
                    run(dset_name, label, fold)
                except Exception as e:
                    print(f" !! {dset_name}/{label}/fold{fold} failed: {e}")
    print("\n=== STAGE 2 COMPLETE ===")
