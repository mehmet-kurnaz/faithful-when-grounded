"""
rev_downsample_explain.py  --  prompt-resolution ablation (roadmap #6)
=====================================================================
The prompt shows the series (and the attribution map) as a 64-point piecewise
aggregate approximation (PAA). Short events can disappear in that compression.
This script re-runs the explainer with 32 and 128 points and, for series up to
REV_FULL_MAXLEN points, at full resolution. 64 points = the main run.

Conditions are written as "<condition>@<points>", e.g. "raw@32", "evidence@full".
Output: results/xai_rev/downsample/<stem>__<llm>.jsonl, evaluated by
    python rev_eval.py downsample
Defaults keep the cost down: one explainer (REV_DS_LLMS, default gpt-oss-120b),
conditions raw / attr / evidence, explain fold 0.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import xai_config as C
import prompts as P
from llm_client import LLMClient
from rev_common import REV, Stem, stems, append_jsonl, done_keys

LLM_NAMES = os.environ.get("REV_DS_LLMS", "gpt-oss-120b").split(",")
CONDS = os.environ.get("REV_DS_CONDS", "raw,attr,evidence").split(",")
POINTS = os.environ.get("REV_DS_POINTS", "32,128,full").split(",")
FULL_MAXLEN = int(os.environ.get("REV_FULL_MAXLEN", 512))

_orig_series, _orig_attr = P._fmt_series, P._fmt_attr


def set_points(m):
    C.LLM_SERIES_POINTS = m                                   # header text in the prompt
    P._fmt_series = lambda x, m=m: _orig_series(x, m)
    P._fmt_attr = lambda a, m=m: _orig_attr(a, m)


def run(stem, llm):
    S = Stem(stem, need_model=False)
    L = S.d["X"].shape[1]
    out = os.path.join(REV["downsample"], f"{stem}__{llm.name}.jsonl")
    done = done_keys(out)
    n = 0
    for pts in POINTS:
        if pts == "full":
            if L > FULL_MAXLEN:
                continue
            m = L
        else:
            m = int(pts)
        set_points(m)
        for i, rec in S.recs.items():
            x = S.x(i)
            for cond in CONDS:
                tag = f"{cond}@{pts}"
                if (i, tag) in done:
                    continue
                user = P.explanation_prompt(cond, S.domain, S.names, x, rec["evidence"],
                                            attr=S.attr(i), evidence_random=rec["evidence_random"])
                try:
                    parsed, raw = llm.ask_json(P.SYSTEM, user)
                except Exception as e:
                    print(f"   call failed ({e}); will retry on next run")
                    continue
                append_jsonl(out, {"dataset": S.dataset, "model": S.label, "fold": S.fold,
                                   "instance": i, "llm": llm.name, "condition": tag,
                                   "points": m, "series_length": L,
                                   "parse_ok": parsed is not None, "parsed": parsed, "raw": raw,
                                   "prompt_chars": len(user)})
                n += 1
    print(f"  {stem} [{llm.name}]: {n} new")


if __name__ == "__main__":
    for name in LLM_NAMES:
        llm = LLMClient(C.PRESETS[name.strip()])
        for stem in stems(folds=[0]):
            try:
                run(stem, llm)
            except Exception as e:
                print(f" !! {stem} [{name}] failed: {e}")
    print("\n=== DOWNSAMPLING EXPLANATIONS DONE; evaluate with: python rev_eval.py downsample ===")
