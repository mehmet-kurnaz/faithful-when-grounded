"""
rev_ablation_explain.py  --  evidence ablation + RDST shapelet-evidence arm
==========================================================================
Roadmap #3 (which parts of the evidence matter, and does the nearest unlike
neighbour or the prototype contrast leak the answer?) and roadmap section 3
(report the exact, non-perturbation RDST shapelet evidence separately).

New conditions (same prompt, same schema as "evidence"; only the evidence differs):

  ev_regions_only   regions with their own statistics; no prototype contrast,
                    no nearest unlike neighbour, no shapelets
  ev_no_nun         full evidence without the nearest unlike neighbour
  ev_no_proto       full evidence without the prototype contrast in the regions
  ev_no_shapelets   full evidence without the shapelet list        (RDST only)
  ev_shapelet       evidence whose REGIONS come from the RDST shapelet
                    decomposition instead of the selected attribution (RDST only)

Output: results/xai_rev/ablation/<stem>__<llm>.jsonl, evaluated by
    python rev_eval.py ablation
LLMs: xai_config.LLMS (set XAI_LLMS to restrict, e.g. XAI_LLMS=gpt-oss-120b).
"""

import os
import copy
import warnings
warnings.filterwarnings("ignore")

import xai_config as C
from llm_client import LLMClient
from prompts import SYSTEM, explanation_prompt
from evidence import build_evidence
from rev_common import REV, Stem, stems, append_jsonl, done_keys

PROTO_KEYS = ("predicted_class_prototype_mean", "runner_up_class_prototype_mean",
              "mean_abs_diff_to_predicted_prototype", "mean_abs_diff_to_runner_up_prototype")
CONDS = ["ev_regions_only", "ev_no_nun", "ev_no_proto", "ev_no_shapelets", "ev_shapelet"]
RDST_ONLY = {"ev_no_shapelets", "ev_shapelet"}


def strip_proto(ev):
    ev = copy.deepcopy(ev)
    for r in ev.get("regions", []):
        for k in PROTO_KEYS:
            r.pop(k, None)
    return ev


def variant(cond, ev):
    if cond == "ev_regions_only":
        ev = strip_proto(ev)
        ev.pop("nearest_unlike_neighbour", None)
        ev.pop("top_shapelets", None)
        return ev
    if cond == "ev_no_nun":
        ev = copy.deepcopy(ev)
        ev.pop("nearest_unlike_neighbour", None)
        return ev
    if cond == "ev_no_proto":
        return strip_proto(ev)
    if cond == "ev_no_shapelets":
        ev = copy.deepcopy(ev)
        ev.pop("top_shapelets", None)
        return ev
    raise ValueError(cond)


def run(stem, llm, conds):
    S = Stem(stem, need_model=("ev_shapelet" in conds and stem.split("__")[1] == "rdst"))
    out = os.path.join(REV["ablation"], f"{stem}__{llm.name}.jsonl")
    done = done_keys(out)
    n = 0
    for i, rec in S.recs.items():
        x = S.x(i)
        for cond in conds:
            if cond in RDST_ONLY and S.label != "rdst":
                continue
            if (i, cond) in done:
                continue
            attr_key, ev_regions = rec["attribution_used"], rec["evidence_regions"]
            if cond == "ev_shapelet":
                if "attr_shapelet" not in S.d:
                    continue
                X_tr, _, train_pred = S.train()
                ev, priv = build_evidence(x, S.d["proba"][i], S.d["attr_shapelet"][i], S.protos,
                                          S.names, X_tr, train_pred,
                                          shapelet_info=S.shapelets[i] if S.shapelets else None)
                attr_key, ev_regions = "shapelet", [list(r) for r in priv["regions"]]
            else:
                ev = variant(cond, rec["evidence"])
            user = explanation_prompt("evidence", S.domain, S.names, x, ev)
            try:
                parsed, raw = llm.ask_json(SYSTEM, user)
            except Exception as e:
                print(f"   call failed ({e}); will retry on next run")
                continue
            append_jsonl(out, {"dataset": S.dataset, "model": S.label, "fold": S.fold,
                               "instance": i, "llm": llm.name, "condition": cond,
                               "attr_key": attr_key, "evidence_regions": ev_regions,
                               "parse_ok": parsed is not None, "parsed": parsed, "raw": raw,
                               "prompt_chars": len(user)})
            n += 1
    print(f"  {stem} [{llm.name}]: {n} new")


if __name__ == "__main__":
    conds = [c for c in os.environ.get("REV_ABLATION_CONDS", ",".join(CONDS)).split(",") if c]
    for spec in C.LLMS:
        llm = LLMClient(spec)
        for stem in stems(folds=[0]):
            try:
                run(stem, llm, conds)
            except Exception as e:
                print(f" !! {stem} [{spec['name']}] failed: {e}")
    print("\n=== ABLATION EXPLANATIONS DONE; evaluate with: python rev_eval.py ablation ===")
