"""
rev_template_baseline.py  --  NO-LLM template explainer (roadmap section 3)
==========================================================================
"Copying good regions gives good regions" is the obvious objection to the
relay result. This baseline makes it testable: a few lines of code read the
SAME evidence JSON the LLM reads and

  key_regions  = the evidence regions, in the order given
  claims       = rule-based claims computed ONLY from the numbers in the
                 evidence (slope, start/end/min/max values, prototype means)
  explanation  = a fixed sentence template

It writes <stem>__template.jsonl next to the LLM files in stage 5, so the
unchanged stage 6 scores it exactly like an LLM (faithfulness, claims, IoU,
simulatability). If the template matches the LLMs on faithfulness, the
message is: trust comes from the evidence, the LLM adds fluency.

    python rev_template_baseline.py
    python stage6_explanation_eval.py      # evaluates the new files (others are skipped)
"""

import os
import glob

import xai_config as C
from data_io import load_json
from rev_common import append_jsonl, done_keys

TOL = C.CLAIM_TOL          # series are z-normalised, so 1 unit = 1 series std
CONDITIONS = ["evidence", "evidence_random"]
NAME = "template"


def region_claims(r):
    """Claims a rule can read off one evidence region (no access to the raw series)."""
    out = []
    n = r["end"] - r["start"]
    change = r["slope_per_step"] * n
    if change > TOL:
        out.append("rising")
    elif change < -TOL:
        out.append("falling")
    elif (r["max"] - r["min"]) < TOL:
        out.append("flat")
    edge = max(r["value_at_start"], r["value_at_end"])
    if r["start"] < r["t_max"] < r["end"] and r["max"] - edge > TOL:
        out.append("peak")
    edge = min(r["value_at_start"], r["value_at_end"])
    if r["start"] < r["t_min"] < r["end"] and edge - r["min"] > TOL:
        out.append("trough")
    ru = r.get("runner_up_class_prototype_mean")
    if ru is not None:
        if r["mean"] - ru > TOL:
            out.append("above_runner_up_prototype")
        elif r["mean"] - ru < -TOL:
            out.append("below_runner_up_prototype")
    dp = r.get("mean_abs_diff_to_predicted_prototype")
    do = r.get("mean_abs_diff_to_runner_up_prototype")
    if dp is not None and do is not None and dp < do:
        out.append("closer_to_predicted_prototype")
    return out


WORDS = {"rising": "rises", "falling": "falls", "flat": "stays nearly constant",
         "peak": "has a local maximum", "trough": "has a local minimum",
         "above_runner_up_prototype": "lies above the typical runner-up-class series",
         "below_runner_up_prototype": "lies below the typical runner-up-class series",
         "closer_to_predicted_prototype": "resembles the typical predicted-class series more "
                                          "than the runner-up-class series"}


def template_explanation(ev):
    pred = ev["prediction"]
    regs = ev.get("regions", [])
    if not regs:
        return {"key_regions": [], "claims": [],
                "explanation": f"The model predicts {pred['predicted_class']}; the evidence "
                               f"names no region."}
    key, claims, sent = [], [], []
    for k, r in enumerate(regs):
        key.append({"start": r["start"], "end": r["end"]})
        cl = region_claims(r)
        claims += [{"region": k, "type": t} for t in cl]
        if cl:
            sent.append(f"between t{r['start']} and t{r['end']} the series "
                        + ", ".join(WORDS[t] for t in cl))
    text = (f"The model predicts {pred['predicted_class']} rather than {pred['runner_up_class']} "
            f"mainly because of {len(regs)} region(s). " + ("; ".join(sent).capitalize() + "."
                                                            if sent else ""))
    return {"key_regions": key, "claims": claims, "explanation": text}


if __name__ == "__main__":
    n = 0
    for ev_path in sorted(glob.glob(os.path.join(C.DIRS["stage4"], "*.json"))):
        stem = os.path.basename(ev_path)[:-5]
        out = os.path.join(C.DIRS["stage5"], f"{stem}__{NAME}.jsonl")
        done = done_keys(out)
        E = load_json(ev_path)
        for rec in E["records"]:
            for cond in CONDITIONS:
                if (rec["instance"], cond) in done:
                    continue
                ev = rec["evidence"] if cond == "evidence" else rec["evidence_random"]
                parsed = template_explanation(ev)
                append_jsonl(out, {"dataset": E["dataset"], "model": E["model"], "fold": E["fold"],
                                   "instance": rec["instance"], "llm": NAME, "condition": cond,
                                   "parse_ok": True, "parsed": parsed, "raw": None,
                                   "prompt_chars": 0})
                n += 1
    print(f"=== TEMPLATE BASELINE: {n} explanations written; now run stage6_explanation_eval.py ===")
