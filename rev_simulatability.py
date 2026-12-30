"""
rev_simulatability.py  --  simulatability clean-up (roadmap #4)
==============================================================
Three additions to the stage-6 judge (GPT-4o-mini sees the series, one medoid
per class and, in the treatment arm, the label-masked explanation):

1. Leakage-adjusted simulatability (LAS, Hase et al. 2020). A third arm shows
   the judge ONLY the masked explanation (no series, no prototypes). If the
   judge recovers the model's label from the text alone, the explanation leaks
   the label. LAS = mean over {leaking, non-leaking} explanations of the gain
   (with explanation - without), so leaking explanations cannot inflate it.
2. Prototype-stripped explanations. Sentences that compare with the class
   prototypes / typical series / runner-up / nearest neighbour are removed and
   the judge is asked again.
3. A second judge from another model family (xai_config.JUDGE2_LLM, default
   mistral-large; set XAI_JUDGE2 to change), base and treatment arms.

Calls that already exist in the stage-6 cache are not paid again.
Output: results/xai_rev/sim/<stem>__<llm>.csv (+ ALL.csv). LAS in rev_stats.py.
"""

import os
import re
import glob
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import xai_config as C
from llm_client import LLMClient
from prompts import JUDGE_SYSTEM, mask_labels
from stage6_explanation_eval import judge
from rev_common import REV, Stem, stems, read_jsonl

STRIP = re.compile(r"prototyp|typical|runner|resembl|closer to|compared (to|with)|than the|"
                   r"unlike neighbo|nearest|medoid", re.I)
LLM_FILTER = [s for s in os.environ.get("REV_SIM_LLMS", "").split(",") if s]
USE_JUDGE2 = os.environ.get("REV_SIM_JUDGE2", "0") == "1"   # second judge: opt-in
# parallel judge calls (OpenAI allows many requests per minute); 1 = sequential
WORKERS = int(os.environ.get("REV_SIM_WORKERS", 6))


def strip_prototype_sentences(text):
    sents = re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(s for s in sents if s and not STRIP.search(s))


def explanation_only_prompt(domain, names, expl_masked):
    return "\n\n".join([
        "WHICH_CLASS_TASK",
        f"DATASET: {domain}",
        f"CLASS OPTIONS: {' | '.join(names)}",
        "You do NOT see the series. An explanation of the model's decision "
        "(class names replaced by [CLASS]):\n" + (expl_masked or ""),
        'Which class did the MODEL predict? Return {"model_prediction": "<one of the class '
        'options>", "confidence": <0-1>}'])


def judge_text_only(llm, domain, names, expl):
    parsed, _ = llm.ask_json(JUDGE_SYSTEM, explanation_only_prompt(domain, names,
                                                                   mask_labels(expl, names)))
    if not parsed:
        return None
    ans = str(parsed.get("model_prediction", "")).strip().lower()
    return next((c for c, n in enumerate(names) if ans == n.lower()), None)


def acc(c, y):
    return np.nan if c is None else float(c == y)


def run(path, j1, j2):
    base = os.path.basename(path)[:-6]
    out = os.path.join(REV["sim"], f"{base}.csv")
    if os.path.exists(out):
        done = pd.read_csv(out)
        # a file written without the second judge is redone when the second judge is on;
        # first-judge calls come from the cache, so only the second judge is paid
        if j2 is None or "j2_expl" in done.columns:
            return done
    stem = "__".join(base.split("__")[:3])
    S = Stem(stem, need_model=False)
    recs = [r for r in read_jsonl(path) if not (LLM_FILTER and r["llm"] not in LLM_FILTER)]

    def base_arm(i):
        x, y = S.x(i), S.recs[i]["y_pred"]
        out_ = {"j1": acc(judge(j1, S.domain, S.names, x, S.protos, None), y)}
        if j2 is not None:
            out_["j2"] = acc(judge(j2, S.domain, S.names, x, S.protos, None), y)
        return i, out_

    def one(r):
        i = r["instance"]
        x, y = S.x(i), S.recs[i]["y_pred"]
        expl = (r["parsed"] or {}).get("explanation") or ""
        stripped = strip_prototype_sentences(expl)
        row = {"dataset": S.dataset, "model": S.label, "fold": S.fold, "llm": r["llm"],
               "instance": i, "condition": r["condition"],
               "j1_noexpl": bases[i]["j1"],
               "j1_expl": acc(judge(j1, S.domain, S.names, x, S.protos, expl), y),
               "j1_stripped": acc(judge(j1, S.domain, S.names, x, S.protos, stripped), y)
               if stripped.strip() else bases[i]["j1"],
               "j1_text_only": acc(judge_text_only(j1, S.domain, S.names, expl), y),
               "stripped_frac": 1 - len(stripped) / max(1, len(expl))}
        if j2 is not None:
            row["j2_noexpl"] = bases[i]["j2"]
            row["j2_expl"] = acc(judge(j2, S.domain, S.names, x, S.protos, expl), y)
        return row

    with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as ex:
        bases = dict(ex.map(base_arm, sorted({r["instance"] for r in recs})))
        rows = list(ex.map(one, recs))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  {base}: {len(df)} rows")
    return df


if __name__ == "__main__":
    j1 = LLMClient(C.JUDGE_LLM)
    j2 = LLMClient(C.JUDGE2_LLM) if USE_JUDGE2 else None
    keep = set(stems(folds=[0]))
    dfs = []
    for p in sorted(glob.glob(os.path.join(C.DIRS["stage5"], "*.jsonl"))):
        parts = os.path.basename(p)[:-6].split("__")
        if "__".join(parts[:3]) not in keep:
            continue
        # REV_SIM_LLMS limits the run to some explainers: other files are left untouched
        if LLM_FILTER and len(parts) == 4 and parts[3] not in LLM_FILTER:
            continue
        try:
            dfs.append(run(p, j1, j2))
        except Exception as e:
            print(f" !! {p} failed: {e}")
    if dfs:
        # ALL.csv always covers every per-file CSV, not only this run's explainers
        allp = [q for q in sorted(glob.glob(os.path.join(REV["sim"], "*.csv")))
                if os.path.basename(q).count("__") == 3]
        df = pd.concat([pd.read_csv(q) for q in allp], ignore_index=True)
        df.to_csv(os.path.join(REV["sim"], "ALL.csv"), index=False)
        print(df.groupby(["llm", "condition"])[[c for c in df if c.startswith("j")]].mean().round(3))
    print("\n=== SIMULATABILITY CLEAN-UP COMPLETE ===")
