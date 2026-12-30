"""
stage5_llm_explanations.py  --  STAGE 5: LLM EXPLANATIONS
=========================================================
For every explained instance, every explainer LLM in xai_config.LLMS and every
condition in CONDITIONS:

    raw              series + model prediction
    attr             + attribution map
    evidence         + structured evidence (Stage 4)
    evidence_random  + structured evidence built from a RANDOM attribution

the LLM returns key regions, typed claims and a short explanation (JSON).
All calls are cached (results/xai/llm_cache), so the stage is resumable.

Output: <dset>__<model>__fold<k>__<llm>.jsonl
"""

import os
import glob
import json
import numpy as np

import xai_config as C
from data_io import load_json
from llm_client import LLMClient
from prompts import SYSTEM, explanation_prompt
from ucr_semantics import domain_text

EV_DIR, ATTR_DIR, OUT_DIR = C.DIRS["stage4"], C.DIRS["stage2"], C.DIRS["stage5"]


def run(ev_path, llm):
    base = os.path.basename(ev_path).replace(".json", "")
    out = os.path.join(OUT_DIR, f"{base}__{llm.name}.jsonl")
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {(r["instance"], r["condition"]) for r in map(json.loads, f)}

    E = load_json(ev_path)
    d = np.load(os.path.join(ATTR_DIR, f"{base}.npz"), allow_pickle=True)
    domain = domain_text(E["dataset"])
    n_new, n_fail = 0, 0
    with open(out, "a", encoding="utf-8") as f:
        for rec in E["records"]:
            i = rec["instance"]
            x = d["X"][i]
            attr = d[f"attr_{rec['attribution_used']}"][i]
            for cond in C.CONDITIONS:
                if (i, cond) in done:
                    continue
                user = explanation_prompt(cond, domain, E["class_names"], x, rec["evidence"],
                                          attr=attr, evidence_random=rec["evidence_random"])
                try:
                    parsed, raw = llm.ask_json(SYSTEM, user)
                except Exception as e:
                    print(f"   call failed ({e}); will retry on next run")
                    continue
                n_fail += parsed is None
                f.write(json.dumps({
                    "dataset": E["dataset"], "model": E["model"], "fold": E["fold"],
                    "instance": i, "llm": llm.name, "condition": cond,
                    "parse_ok": parsed is not None, "parsed": parsed, "raw": raw,
                    "prompt_chars": len(user)}, ensure_ascii=False) + "\n")
                n_new += 1
    print(f"  {base} [{llm.name}]: {n_new} new explanations ({n_fail} unparsable)")


def preflight(llm):
    """Fail loudly if the LLM cannot be reached, instead of writing empty files."""
    if llm.backend == "dummy":
        return
    try:
        llm._init()
        llm._raw_call("Answer with JSON.", 'Return {"ok": true}')
    except Exception as e:
        print(f"\n!! Cannot reach LLM '{llm.name}' ({llm.backend}, model={llm.model}): {e}")
        print("   Ollama: is `ollama serve` running and was the model pulled "
              f"(`ollama pull {llm.model}`)? API: is the key env var set?")
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        from data_io import in_scope
    except ImportError:      # an older data_io already loaded in this process
        def in_scope(stem):
            return True
    ev_files = sorted(p for p in glob.glob(os.path.join(EV_DIR, "*.json"))
                      if in_scope(os.path.basename(p)[:-5]))
    for spec in C.LLMS:
        llm = LLMClient(spec)
        for p in ev_files:
            try:
                run(p, llm)
            except Exception as e:
                print(f" !! {p} [{spec['name']}] failed: {e}")
    print("\n=== STAGE 5 COMPLETE ===")
