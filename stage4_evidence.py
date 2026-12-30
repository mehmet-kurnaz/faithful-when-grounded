"""
stage4_evidence.py  --  STAGE 4: STRUCTURED EVIDENCE
====================================================
Turns each attribution into the JSON evidence the LLM will read (see
evidence.py): top attributed regions with numeric stats, contrast with the
medoid prototypes of the predicted and runner-up class, nearest unlike
neighbour, and (RDST) the top shapelets.

Also builds the CONTROL evidence ("evidence_random"): identical structure, but
regions come from the random attribution and shapelet spans are moved to
random positions. If LLM explanations built from real and random evidence score
the same in Stage 6, the LLM is not grounding its text in the evidence.
"""

import os
import glob
import copy
import warnings
warnings.filterwarnings("ignore")   # RDST nan->0 notices, keras optimizer-restore notices
import numpy as np

import xai_config as C
from data_io import load_dataset, load_json, save_json
from models import load_model
from ucr_semantics import class_names
from evidence import build_evidence, class_prototypes

IN_DIR, OUT_DIR = C.DIRS["stage2"], C.DIRS["stage4"]


def randomise_shapelets(ev, L, rng):
    ev = copy.deepcopy(ev)
    for s in ev.get("top_shapelets", []):
        span = s["matched_span"][1] - s["matched_span"][0]
        st = int(rng.integers(0, max(1, L - span)))
        s["matched_span"] = [st, st + span]
    return ev


def best_method_from_stage3(base, d):
    """Method with the highest mean AOPC gain (interp fill) for this dataset/model."""
    import pandas as pd
    p = os.path.join(C.DIRS["stage3"], f"{base}.csv")
    cands = [m for m in d["methods"] if m != "random"]
    if not os.path.exists(p):
        print(f"  (no stage-3 result for {base}; run stage 3 first -> using {cands[0]})")
        return cands[0]
    s = pd.read_csv(p)
    s = s[(s.fill == "interp") & (s.method.isin(cands))]
    return s.groupby("method")["aopc_gain"].mean().idxmax()


def run(npz_path):
    base = os.path.basename(npz_path).replace(".npz", "")
    out_json = os.path.join(OUT_DIR, f"{base}.json")
    if os.path.exists(out_json):
        return
    dset_name, label, fold = base.split("__")
    fold = int(fold.replace("fold", ""))
    d = np.load(npz_path, allow_pickle=True)
    model, meta = load_model(dset_name, label, fold)
    X, y_raw, _ = load_dataset(dset_name)
    y_enc = np.searchsorted(np.array(meta["classes"]), y_raw)
    idx_tr = np.asarray(meta["idx_tr"])
    X_tr, y_tr = X[idx_tr], y_enc[idx_tr]
    train_pred = model.predict(X_tr)
    protos = class_prototypes(X_tr, y_tr, meta["n_classes"])
    names = class_names(dset_name, meta["classes"])

    attr_key = C.EVIDENCE_ATTRIBUTION.get(label, "auto")
    if attr_key == "auto":
        attr_key = best_method_from_stage3(base, d)
    if f"attr_{attr_key}" not in d:
        attr_key = "occlusion"
    shp_path = npz_path.replace(".npz", "__shapelets.json")
    shp = load_json(shp_path) if os.path.exists(shp_path) else None
    rng = np.random.default_rng(C.EXPLAIN_SEED + 2)

    records = []
    for i in range(len(d["X"])):
        x, p = d["X"][i], d["proba"][i]
        ev, priv = build_evidence(x, p, d[f"attr_{attr_key}"][i], protos, names, X_tr, train_pred,
                                  shapelet_info=shp[i] if shp else None)
        ev_r, priv_r = build_evidence(x, p, d["attr_random"][i], protos, names, X_tr, train_pred,
                                      shapelet_info=shp[i] if shp else None)
        ev_r = randomise_shapelets(ev_r, len(x), rng)
        records.append({
            "instance": i, "global_idx": int(d["global_idx"][i]),
            "y_true": int(d["y_true"][i]), "y_pred": int(d["y_pred"][i]),
            "c_other": int(d["c_other"][i]),
            "attribution_used": attr_key,
            "evidence": ev, "evidence_random": ev_r,
            "evidence_regions": priv["regions"], "random_regions": priv_r["regions"],
        })

    save_json({"dataset": dset_name, "model": label, "fold": fold, "class_names": names,
               "attribution_used": attr_key, "records": records}, out_json)
    np.savez(os.path.join(OUT_DIR, f"{base}__prototypes.npz"),
             **{str(c): v for c, v in protos.items()})
    print(f"  {base}: {len(records)} evidence records (attribution = {attr_key})")


if __name__ == "__main__":
    try:
        from data_io import in_scope
    except ImportError:      # an older data_io already loaded in this process
        def in_scope(stem):
            return True
    for p in sorted(glob.glob(os.path.join(IN_DIR, "*.npz"))):
        if not in_scope(os.path.basename(p)[:-4]):
            continue
        try:
            run(p)
        except Exception as e:
            print(f" !! {p} failed: {e}")
    print("\n=== STAGE 4 COMPLETE ===")
