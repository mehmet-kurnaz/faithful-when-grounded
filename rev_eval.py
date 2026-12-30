"""
rev_eval.py  --  stage-6 metrics for the revision explanation sets
==================================================================
    python rev_eval.py ablation       # results/xai_rev/ablation   -> eval_ablation
    python rev_eval.py downsample     # results/xai_rev/downsample -> eval_downsample

Same metrics and code as stage 6 (claim verification, region faithfulness with
interpolation fill and N_RANDOM_REGION_SETS random sets, IoU with the
attribution). The judge is off by default (REV_EVAL_JUDGE=1 to switch it on).
For the RDST shapelet arm the IoU is computed against the shapelet map, and a
reference row ("ref_shapelet_regions") scores the shapelet evidence regions
themselves, like "attribution_regions" in stage 6.
"""

import os
import sys
import glob
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import xai_config as C
from llm_client import LLMClient
from explain_eval import clean_regions, verify_claims, region_faithfulness, iou_with_attribution
from rev_common import REV, Stem, read_jsonl

JUDGE = os.environ.get("REV_EVAL_JUDGE") == "1"


def evaluate_file(path, out_dir, judge_llm=None):
    base = os.path.basename(path)[:-6]
    out_csv = os.path.join(out_dir, f"{base}.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv)
    rows_in = read_jsonl(path)
    if not rows_in:
        return None
    stem = "__".join(base.split("__")[:3])
    S = Stem(stem)
    if judge_llm is not None:
        from stage6_explanation_eval import judge
    rows, ref_done, sim_base = [], set(), {}
    for r in rows_in:
        i = r["instance"]
        rec = S.recs[i]
        x = S.x(i)
        key = r.get("attr_key") or rec["attribution_used"]
        attr = S.attr(i, key)
        y_pred, c_other = rec["y_pred"], rec["c_other"]
        parsed = r["parsed"] or {}
        regs = clean_regions(parsed.get("key_regions"), len(x))
        row = {"dataset": S.dataset, "model": S.label, "fold": S.fold, "llm": r["llm"],
               "instance": i, "condition": r["condition"], "attr_key": key,
               "points": r.get("points"), "series_length": len(x),
               "model_correct": rec["y_true"] == y_pred, "parse_ok": r["parse_ok"],
               "n_regions": len(regs)}
        row.update(verify_claims(parsed, x, S.protos.get(y_pred), S.protos.get(c_other)))
        row.update(region_faithfulness(S.model, x, y_pred, regs, seed=i))
        row["iou_attr"] = iou_with_attribution(regs, attr)
        if judge_llm is not None:
            if i not in sim_base:
                c0 = judge(judge_llm, S.domain, S.names, x, S.protos, None)
                sim_base[i] = float(c0 == y_pred) if c0 is not None else np.nan
            c1 = judge(judge_llm, S.domain, S.names, x, S.protos, parsed.get("explanation"))
            row["sim_correct"] = float(c1 == y_pred) if c1 is not None else np.nan
            row["sim_gain"] = row["sim_correct"] - sim_base[i]
        rows.append(row)
        if key == "shapelet" and r.get("evidence_regions") is not None and i not in ref_done:
            ref_done.add(i)
            ref = [tuple(t) for t in r["evidence_regions"]]
            rr = {"dataset": S.dataset, "model": S.label, "fold": S.fold, "llm": r["llm"],
                  "instance": i, "condition": "ref_shapelet_regions", "attr_key": "shapelet",
                  "model_correct": rec["y_true"] == y_pred, "parse_ok": True,
                  "n_regions": len(ref), "series_length": len(x)}
            rr.update(region_faithfulness(S.model, x, y_pred, ref, seed=i))
            rr["iou_attr"] = iou_with_attribution(ref, attr)
            rows.append(rr)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"  {base}: {len(df)} rows")
    return df


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ablation"
    in_dir, out_dir = REV[which], REV[f"eval_{which}"]
    judge_llm = LLMClient(C.JUDGE_LLM) if JUDGE else None
    dfs = []
    for p in sorted(glob.glob(os.path.join(in_dir, "*.jsonl"))):
        try:
            d = evaluate_file(p, out_dir, judge_llm)
            if d is not None:
                dfs.append(d)
        except Exception as e:
            print(f" !! {p} failed: {e}")
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(os.path.join(out_dir, "ALL.csv"), index=False)
        print(df.groupby(["llm", "condition"])[["faith_gain", "faith_percentile", "iou_attr",
                                                "claim_accuracy"]].mean().round(3))
    print(f"\n=== rev_eval {which} COMPLETE ===")
