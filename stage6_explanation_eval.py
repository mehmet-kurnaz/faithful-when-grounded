"""
stage6_explanation_eval.py  --  STAGE 6: EVALUATING THE LLM EXPLANATIONS
=======================================================================
Per explanation (instance x LLM x condition):

  parse_ok            valid JSON in the required schema
  claim_accuracy      typed claims that are TRUE on the actual data / prototypes
  claims_false        -> hallucination count
  faith_gain          score drop when the LLM's regions are removed minus the
                      drop for random regions of the same total length
  faith_percentile    where that drop falls among the random drops (0.5 = chance)
  flip                does removing the LLM's regions flip the model's label?
  iou_attr            IoU of LLM regions with the top-attribution mask
  sim_correct         (judge) predicts the MODEL's label from series + prototypes
                      + label-masked explanation
  sim_gain            sim_correct - sim_correct of the no-explanation judge

Reference rows (condition = "attribution_regions") evaluate the evidence regions
themselves, i.e. what a perfect copier of the evidence would score.
"""

import os
import glob
import json
import warnings
warnings.filterwarnings("ignore")   # RDST nan->0 notices, keras optimizer-restore notices
import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor

import xai_config as C
from data_io import load_json
from models import load_model
from llm_client import LLMClient
from prompts import JUDGE_SYSTEM, simulatability_prompt, mask_labels
from explain_eval import clean_regions, verify_claims, region_faithfulness, iou_with_attribution
from ucr_semantics import domain_text

EXP_DIR, EV_DIR, ATTR_DIR, OUT_DIR = (C.DIRS["stage5"], C.DIRS["stage4"],
                                      C.DIRS["stage2"], C.DIRS["stage6"])


def judge(judge_llm, domain, names, x, protos, expl_text):
    user = simulatability_prompt(domain, names, x, protos,
                                 mask_labels(expl_text, names) if expl_text else None)
    parsed, _ = judge_llm.ask_json(JUDGE_SYSTEM, user)
    if not parsed:
        return None
    ans = str(parsed.get("model_prediction", "")).strip().lower()
    for c, n in enumerate(names):
        if ans == n.lower():
            return c
    return None


def run(jsonl_path, judge_llm):
    base = os.path.basename(jsonl_path).replace(".jsonl", "")
    out_csv = os.path.join(OUT_DIR, f"{base}.csv")
    # Revision: reuse the CSV only if it is newer than the explanations file
    # (a CSV made from a half-written jsonl is redone; judge calls come from the cache)
    if os.path.exists(out_csv) and os.path.getmtime(out_csv) >= os.path.getmtime(jsonl_path):
        return pd.read_csv(out_csv)
    dset_name, label, fold_s, llm_name = base.split("__")
    fold = int(fold_s.replace("fold", ""))
    stem = f"{dset_name}__{label}__{fold_s}"

    model, _ = load_model(dset_name, label, fold)
    d = np.load(os.path.join(ATTR_DIR, f"{stem}.npz"), allow_pickle=True)
    E = load_json(os.path.join(EV_DIR, f"{stem}.json"))
    pz = np.load(os.path.join(EV_DIR, f"{stem}__prototypes.npz"))
    protos = {int(k): pz[k] for k in pz.files}
    names, domain = E["class_names"], domain_text(dset_name)
    recs = {r["instance"]: r for r in E["records"]}

    with open(jsonl_path, encoding="utf-8") as f:
        expl = [json.loads(line) for line in f]
    if not expl:
        print(f"  {base}: no explanations in stage-5 file -> skipped (re-run stage 5)")
        return None

    rows = []
    sim_base, sim_expl = {}, {}
    if C.RUN_SIMULATABILITY and judge_llm is not None:
        # judge calls in parallel (STAGE6_WORKERS, default 6); answers are identical to the
        # sequential version because every call is cached by its prompt
        def ask(job):
            kind, k, i, text = job
            return kind, k, judge(judge_llm, domain, names, d["X"][i], protos, text)
        jobs = [("base", i, i, None) for i in sorted({r["instance"] for r in expl})]
        jobs += [("expl", k, r["instance"], (r["parsed"] or {}).get("explanation"))
                 for k, r in enumerate(expl)]
        with ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("STAGE6_WORKERS", 6)))) as ex:
            for kind, k, c in ex.map(ask, jobs):
                (sim_base if kind == "base" else sim_expl)[k] = c
        for i, c0 in list(sim_base.items()):
            sim_base[i] = float(c0 == recs[i]["y_pred"]) if c0 is not None else np.nan
    for k, r in enumerate(expl):
        i = r["instance"]
        rec = recs[i]
        x = d["X"][i]
        attr = d[f"attr_{rec['attribution_used']}"][i]
        y_pred, c_other = rec["y_pred"], rec["c_other"]
        row = {"dataset": dset_name, "model": label, "fold": fold, "llm": llm_name,
               "instance": i, "condition": r["condition"],
               "model_correct": rec["y_true"] == y_pred, "parse_ok": r["parse_ok"]}
        parsed = r["parsed"] or {}
        regs = clean_regions(parsed.get("key_regions"), len(x))
        row["n_regions"] = len(regs)
        row.update(verify_claims(parsed, x, protos.get(y_pred), protos.get(c_other)))
        row.update(region_faithfulness(model, x, y_pred, regs, seed=i))
        row["iou_attr"] = iou_with_attribution(regs, attr)

        if C.RUN_SIMULATABILITY and judge_llm is not None:
            c1 = sim_expl[k]
            row["sim_correct"] = float(c1 == y_pred) if c1 is not None else np.nan
            row["sim_correct_noexpl"] = sim_base[i]
            row["sim_gain"] = row["sim_correct"] - sim_base[i]
        rows.append(row)

    # reference: the evidence regions themselves (once per instance)
    for i, rec in recs.items():
        x = d["X"][i]
        attr = d[f"attr_{rec['attribution_used']}"][i]
        regs = [tuple(t) for t in rec["evidence_regions"]]
        row = {"dataset": dset_name, "model": label, "fold": fold, "llm": llm_name,
               "instance": i, "condition": "attribution_regions",
               "model_correct": rec["y_true"] == rec["y_pred"], "parse_ok": True,
               "n_regions": len(regs)}
        row.update(region_faithfulness(model, x, rec["y_pred"], regs, seed=i))
        row["iou_attr"] = iou_with_attribution(regs, attr)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"  {base}: {len(df)} rows")
    return df


if __name__ == "__main__":
    judge_llm = LLMClient(C.JUDGE_LLM) if C.RUN_SIMULATABILITY else None
    dfs = []
    # Revision: only the explainers in XAI_LLMS (plus template) and in-scope dataset/fold units
    want = {l["name"] for l in C.LLMS} | {"template"} if os.environ.get("XAI_LLMS") else None
    try:
        from data_io import in_scope
    except ImportError:
        def in_scope(stem): return True
    for p in sorted(glob.glob(os.path.join(EXP_DIR, "*.jsonl"))):
        b = os.path.basename(p)[:-6].split("__")
        if len(b) == 4 and (not in_scope("__".join(b[:3])) or (want and b[3] not in want)):
            continue
        try:
            r = run(p, judge_llm)
            if r is not None:
                dfs.append(r)
        except Exception as e:
            print(f" !! {p} failed: {e}")
    if dfs:
        print(pd.concat(dfs, ignore_index=True).groupby(["llm", "condition"]).size().rename("n_this_run"))
        # combined table always covers every per-unit CSV, not only this run's subset
        allp = [q for q in sorted(glob.glob(os.path.join(OUT_DIR, "*.csv")))
                if os.path.basename(q).count("__") == 3]
        df = pd.concat([pd.read_csv(q) for q in allp], ignore_index=True)
        df.to_csv(os.path.join(OUT_DIR, "ALL_EXPLANATION_EVAL.csv"), index=False)
        cols = [c for c in ["parse_ok", "claim_accuracy", "claims_false", "faith_gain",
                            "faith_percentile", "flip", "iou_attr", "sim_correct", "sim_gain"]
                if c in df]
        print(df.groupby(["llm", "condition"])[cols].mean().round(3))
    print("\n=== STAGE 6 COMPLETE ===")
