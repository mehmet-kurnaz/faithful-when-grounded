"""
rev_region_fills.py  --  region faithfulness under four fills and 100+ random sets
==================================================================================
Roadmap #2 and #7 (and the circularity point in section 3): the main test
removes the named regions by linear interpolation and compares with 20 random
region sets. Here every explanation of stage 5 (all LLMs, the template
baseline, and the evidence regions themselves) is re-tested with

  fills       interp | mean | noise | nun
              nun = the removed points are replaced by the same time points of
              the nearest unlike neighbour (the closest training series the model
              assigns to the runner-up class): an in-distribution replacement
  random sets REV_N_RANDOM (default 100) random region sets of identical lengths;
              faith_percentile_20 uses only the first 20 of them, so the effect
              of the number of draws can be reported.

Output: results/xai_rev/fills/<stem>.csv   (+ ALL.csv)
"""

import os
import glob
import zlib
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import xai_config as C
from attribution import fill_masked
from evidence import regions_to_mask, nearest_unlike_neighbour
from explain_eval import clean_regions, random_region_sets
from rev_common import REV, Stem, stems, read_jsonl

FILLS = os.environ.get("REV_FILLS", "interp,mean,noise,nun").split(",")
N_RANDOM = int(os.environ.get("REV_N_RANDOM", 100))
LLM_FILTER = [s for s in os.environ.get("REV_FILL_LLMS", "").split(",") if s]


def fill(x, mask, mode, rng, nun):
    if mode == "nun":
        x2 = x.copy()
        x2[mask] = nun[mask]
        return x2
    return fill_masked(x, mask, mode, rng)


def faith(model, x, target, regions, mode, nun, seed):
    L = len(x)
    rng = np.random.default_rng(seed)
    rsets = random_region_sets(regions, L, N_RANDOM, rng)
    batch = [x, fill(x, regions_to_mask(regions, L), mode, rng, nun)]
    batch += [fill(x, regions_to_mask(rs, L), mode, rng, nun) for rs in rsets]
    P = model.proba(np.asarray(batch, np.float32))
    p0 = P[0, target]
    drop, dr = p0 - P[1, target], p0 - P[2:, target]

    def pct(a):
        return float((a < drop).mean() + 0.5 * (a == drop).mean())
    return {"drop": float(drop), "drop_random": float(dr.mean()),
            "faith_gain": float(drop - dr.mean()), "faith_percentile": pct(dr),
            "faith_percentile_20": pct(dr[:20]), "faith_gain_20": float(drop - dr[:20].mean()),
            "flip": float(P[1].argmax() != target),
            "flip_random": float((P[2:].argmax(1) != target).mean())}


def run(stem):
    out = os.path.join(REV["fills"], f"{stem}.csv")
    if os.path.exists(out):
        return pd.read_csv(out)
    S = Stem(stem)
    X_tr, _, train_pred = S.train()
    items = []                                        # (llm, condition, instance, regions)
    for p in sorted(glob.glob(os.path.join(C.DIRS["stage5"], f"{stem}__*.jsonl"))):
        for r in read_jsonl(p):
            if LLM_FILTER and r["llm"] not in LLM_FILTER:
                continue
            regs = clean_regions((r["parsed"] or {}).get("key_regions"), S.d["X"].shape[1])
            items.append((r["llm"], r["condition"], r["instance"], regs))
    for i, rec in S.recs.items():
        items.append(("reference", "attribution_regions", i, [tuple(t) for t in rec["evidence_regions"]]))

    nun = {}
    for i, rec in S.recs.items():
        nn = nearest_unlike_neighbour(S.x(i), X_tr, train_pred, rec["c_other"])
        nun[i] = None if nn is None else nn["_series"]

    cache, rows = {}, []
    for llm, cond, i, regs in items:
        base = {"dataset": S.dataset, "model": S.label, "fold": S.fold, "llm": llm,
                "condition": cond, "instance": i, "n_random": N_RANDOM}
        if not regs:
            rows += [dict(base, fill=m) for m in FILLS]
            continue
        x, y_pred = S.x(i), S.recs[i]["y_pred"]
        for m in FILLS:
            if m == "nun" and nun[i] is None:
                continue
            key = (i, tuple(regs), m)
            if key not in cache:
                seed = zlib.crc32(repr(key).encode())
                cache[key] = faith(S.model, x, y_pred, regs, m, nun[i], seed)
            rows.append(dict(base, fill=m, **cache[key]))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  {stem}: {len(df)} rows ({len(cache)} distinct region sets x fills)")
    return df


if __name__ == "__main__":
    dfs = []
    for stem in stems(folds=[0]):
        try:
            dfs.append(run(stem))
        except Exception as e:
            print(f" !! {stem} failed: {e}")
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(os.path.join(REV["fills"], "ALL.csv"), index=False)
        print(df.groupby(["fill", "llm", "condition"])["faith_gain"].mean().unstack(0).round(3))
    print("\n=== REGION FILLS COMPLETE ===")
