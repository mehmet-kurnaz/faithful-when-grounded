"""
run_all.py  --  run the stages in order (each stage is resumable)

    python run_all.py            # all stages
    python run_all.py 2 3 4      # selected stages
    XAI_SMOKE=1 python run_all.py   # tiny end-to-end check with the dummy LLM
"""
import sys
import runpy

STAGES = {
    1: "stage1_classifiers.py",
    2: "stage2_attributions.py",
    3: "stage3_attr_faithfulness.py",
    4: "stage4_evidence.py",
    5: "stage5_llm_explanations.py",
    6: "stage6_explanation_eval.py",
    7: "stage7_report.py",
    8: "stage8_figures.py",
}

if __name__ == "__main__":
    todo = [int(a) for a in sys.argv[1:]] or sorted(STAGES)
    for s in todo:
        print(f"\n################ STAGE {s}: {STAGES[s]} ################")
        runpy.run_path(STAGES[s], run_name="__main__")
