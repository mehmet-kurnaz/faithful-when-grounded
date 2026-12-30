"""
xai_config.py  --  shared configuration for the explainable-TSC pipeline
=======================================================================
Every stage imports from here, so an experiment is defined in ONE place.

Pipeline (see README.md):
    Stage 1  train classifiers on 30 resamples  -> accuracy + saved models
    Stage 2  attributions (glass-box shapelet / occlusion / IG / random)
    Stage 3  attribution faithfulness (deletion curves, AOPC vs random)
    Stage 4  structured evidence (regions, prototypes, nearest-unlike-neighbour)
    Stage 5  LLM explanations under 4 input conditions
    Stage 6  explanation evaluation (region faithfulness, claim verification,
             IoU with attribution, simulatability)
    Stage 7  report (tables, Friedman/Wilcoxon, LaTeX, example figures)
"""

import os

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
RESAMPLE_ROOT = "dsets_ucr_ts_uv/PythonResampleIndices"   # your existing resamples
RESULTS_ROOT = "results/xai"

DIRS = {
    "stage1": os.path.join(RESULTS_ROOT, "stage1_classifiers"),
    "models": os.path.join(RESULTS_ROOT, "stage1_classifiers", "models"),
    "stage2": os.path.join(RESULTS_ROOT, "stage2_attributions"),
    "stage3": os.path.join(RESULTS_ROOT, "stage3_attr_faithfulness"),
    "stage4": os.path.join(RESULTS_ROOT, "stage4_evidence"),
    "stage5": os.path.join(RESULTS_ROOT, "stage5_llm_explanations"),
    "stage6": os.path.join(RESULTS_ROOT, "stage6_explanation_eval"),
    "stage7": os.path.join(RESULTS_ROOT, "stage7_report"),
    "llm_cache": os.path.join(RESULTS_ROOT, "llm_cache"),
}
for _d in DIRS.values():
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------
# Datasets are taken from ucr_semantics.DATASETS (the "semantic subset":
# series whose classes have a physical meaning an explanation can refer to).
# Override here to run a smaller list, e.g. ["GunPoint", "ItalyPowerDemand"].
DATASETS_OVERRIDE = None
# Revision: XAI_DATASETS="ext" adds the extension set (ucr_semantics role "ext"),
# "ext_only" runs only the extension, or give a comma-separated list of names.
_ds_env = os.environ.get("XAI_DATASETS", "").strip()
if _ds_env and _ds_env not in ("ext", "ext_only"):
    DATASETS_OVERRIDE = [d.strip() for d in _ds_env.split(",") if d.strip()]
DATASET_ROLES = {"": ("main", "sanity"), "ext": ("main", "sanity", "ext"),
                 "ext_only": ("ext",)}.get(_ds_env, ("main", "sanity"))

# ---------------------------------------------------------------------
# Stage 1: classifiers
# ---------------------------------------------------------------------
N_FOLDS = int(os.environ.get("XAI_N_FOLDS", 30))   # accuracy protocol (same as your stage1_baseline.py)
# folds whose trained models are saved and explained (revision: XAI_EXPLAIN_FOLDS="0,1,2,3,4")
EXPLAIN_FOLDS = [int(f) for f in os.environ.get("XAI_EXPLAIN_FOLDS", "0").split(",") if f.strip()]

# Which models to run. "rdst" = glass-box shapelet model (main model),
# "minirocket" = strong black-box reference, "tcn" = neural model for IG.
MODELS = ["rdst", "minirocket", "tcn"]
# Revision: the paper uses RDST and MiniROCKET only; XAI_MODELS=rdst,minirocket skips TCN
if os.environ.get("XAI_MODELS"):
    MODELS = [m.strip() for m in os.environ["XAI_MODELS"].split(",") if m.strip()]

RDST_MAX_SHAPELETS = 10_000  # aeon default; 1_000-3_000 is much faster for dev runs
RDST_N_JOBS = -1

# neural (same hyper-parameters as your stage1_baseline.py)
EPOCHS = 60
BATCH_SIZE = 32
PATIENCE = 10
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02

# ---------------------------------------------------------------------
# Stage 2: which instances to explain + attribution settings
# ---------------------------------------------------------------------
N_CORRECT_PER_CLASS = 5      # correctly classified test instances per class
N_MISCLASSIFIED = 5          # plus up to this many misclassified ones (important
                             # for simulatability: the explanation must predict
                             # the MODEL, not the ground truth)
EXPLAIN_SEED = 0

# attribution methods per model (random is always added as a control)
ATTR_METHODS = {
    "rdst": ["shapelet", "occlusion"],
    "minirocket": ["occlusion"],
    "tcn": ["ig", "occlusion"],
}
OCCLUSION_WINDOW_FRAC = 0.05   # window = 5% of series length (min 3 points)
OCCLUSION_STRIDE_FRAC = 0.5    # stride = half a window
IG_STEPS = 64

# ---------------------------------------------------------------------
# Stage 3: attribution faithfulness
# ---------------------------------------------------------------------
PERTURBATIONS = ["interp", "mean", "noise"]   # replacement strategies
N_SEGMENTS = 20                               # series split into equal segments
DELETION_MAX_FRAC = 0.5                       # delete up to 50% of segments
N_RANDOM_RANKINGS = 10

# ---------------------------------------------------------------------
# Stage 4: evidence
# ---------------------------------------------------------------------
# attribution used to build the evidence REGIONS the LLM sees.
#   "auto" -> per (dataset, model), the method with the highest AOPC gain in
#             Stage 3 (data-driven choice, report it in the paper)
#   or fix it, e.g. {"rdst": "shapelet", "minirocket": "occlusion", "tcn": "ig"}
# RDST's top shapelets are added to the evidence in every case.
EVIDENCE_ATTRIBUTION = {"rdst": "auto", "minirocket": "auto", "tcn": "auto"}
TOP_REGIONS = 3
REGION_QUANTILE = 0.80        # points above this attribution quantile form regions
MIN_REGION_FRAC = 0.02
PROTOTYPE_MAX_PER_CLASS = 150  # medoid computed on at most this many train series
N_TOP_SHAPELETS = 5
LLM_SERIES_POINTS = 64        # series is PAA-downsampled to this many points in prompts

# ---------------------------------------------------------------------
# Stage 5-6: LLM
# ---------------------------------------------------------------------
# Conditions (the core ablation of the paper):
#   raw             series + model prediction only
#   attr            + attribution map (downsampled)
#   evidence        + structured evidence (regions, prototypes, NUN, shapelets)
#   evidence_random structured evidence built from a RANDOM attribution (control:
#                   does the LLM just write plausible text whatever it is given?)
CONDITIONS = ["raw", "attr", "evidence", "evidence_random"]
if os.environ.get("XAI_CONDITIONS"):          # e.g. XAI_CONDITIONS=evidence,evidence_random
    CONDITIONS = [c.strip() for c in os.environ["XAI_CONDITIONS"].split(",") if c.strip()]

# ---------------------------------------------------------------------
# LLM presets (all OpenAI-compatible except "anthropic").
# Keys go in environment variables, never in this file, e.g. in Colab:
#     import os; os.environ["GROQ_API_KEY"] = "..."
# min_interval_s paces calls under free-tier per-minute limits; when a DAILY
# limit is hit the run stops with a message -> run again later, finished
# calls are cached and never repeated (and never paid twice).
# ---------------------------------------------------------------------
PRESETS = {
    # ---- local, free, unlimited (Ollama on the Colab T4 / your RTX 3060) ----
    "qwen2.5-7b": {"name": "qwen2.5-7b", "backend": "openai", "model": "qwen2.5:7b-instruct",
                   "base_url": "http://localhost:11434/v1", "api_key_env": None},
    # same Gemma-3-12B weights served by OpenRouter (key from openrouter.ai; ~$0.05/M input)
    # -- ~10x faster than Ollama on a T4; used for the 4th explainer family
    "gemma3-12b-or": {"name": "gemma3-12b", "backend": "openai", "model": "google/gemma-3-12b-it",
                      "base_url": "https://openrouter.ai/api/v1",
                      "api_key_env": "OPENROUTER_API_KEY", "min_interval_s": 0.5},
    "llama3.1-8b": {"name": "llama3.1-8b", "backend": "openai", "model": "llama3.1:8b",
                    "base_url": "http://localhost:11434/v1", "api_key_env": None},
    # fourth explainer family (Google), local through Ollama: `ollama pull gemma3:12b`
    "gemma3-12b": {"name": "gemma3-12b", "backend": "openai", "model": "gemma3:12b",
                   "base_url": "http://localhost:11434/v1", "api_key_env": None},
    # ---- free cloud, large models (key from console.groq.com, no card) ----
    # free tier limit is ~6k tokens/min for 70B -> one call every ~25 s
    "llama3.3-70b": {"name": "llama3.3-70b", "backend": "openai",
                     "model": "llama-3.3-70b-versatile",
                     "base_url": "https://api.groq.com/openai/v1",
                     "api_key_env": "GROQ_API_KEY", "min_interval_s": 1},
    "gpt-oss-120b": {"name": "gpt-oss-120b", "backend": "openai", "model": "openai/gpt-oss-120b",
                     "base_url": "https://api.groq.com/openai/v1",
                     "api_key_env": "GROQ_API_KEY", "min_interval_s": 1},
    # alternative free large model (key from console.mistral.ai; free plan may
    # use your requests for training -- UCR data is public, so this is fine)
    # Mistral Medium 3.5 has a true no-reasoning mode (plain-string answers); used as the
    # second judge because Large 4 always reasons and ran out of tokens before answering
    "mistral-medium": {"name": "mistral-medium", "backend": "openai", "model": "mistral-medium-latest",
                       "base_url": "https://api.mistral.ai/v1",
                       "api_key_env": "MISTRAL_API_KEY", "min_interval_s": 1,
                       "extra_body": {"reasoning_effort": "none"}},
    "mistral-large": {"name": "mistral-large", "backend": "openai", "model": "mistral-large-latest",
                      "base_url": "https://api.mistral.ai/v1",
                      "api_key_env": "MISTRAL_API_KEY", "min_interval_s": 2,
                      # reasoning-style answers spend tokens on a "thinking" part first
                      "max_tokens": 6000,
                      # Mistral Large 4 always reasons; "low" keeps the thinking part short
                      # (a judge answers a multiple-choice question, deep reasoning is not needed)
                      "extra_body": {"reasoning_effort": "low"}},
    # ---- paid, cheap: independent judge (key from platform.openai.com) ----
    # Groq retired llama-3.1-8b-instant and llama-3.3-70b-versatile on 16 Aug 2026.
    # Within-family size comparison instead: GPT-OSS 20B vs 120B, same provider and stack.
    "gpt-oss-20b": {"name": "gpt-oss-20b", "backend": "openai", "model": "openai/gpt-oss-20b",
                    "base_url": "https://api.groq.com/openai/v1",
                    "api_key_env": "GROQ_API_KEY", "min_interval_s": 1},
    "gpt-4o-mini": {"name": "gpt-4o-mini", "backend": "openai", "model": "gpt-4o-mini",
                    "base_url": None, "api_key_env": "OPENAI_API_KEY"},
}

# Explainers compared in the paper: a small local model and a large free model
# from a different family. Qwen results are reused from the cache.
LLMS = [PRESETS["qwen2.5-7b"], PRESETS["gpt-oss-120b"]]
# Revision: choose explainers by preset name, e.g. XAI_LLMS="llama3.1-8b-groq,llama3.3-70b"
if os.environ.get("XAI_LLMS"):
    LLMS = [PRESETS[n.strip()] for n in os.environ["XAI_LLMS"].split(",") if n.strip()]

# Simulatability judge: must differ from every explainer. gpt-4o-mini costs
# roughly 60-100 TL for both explainers; free alternative: PRESETS["llama3.1-8b"].
JUDGE_LLM = PRESETS[os.environ.get("XAI_JUDGE", "gpt-4o-mini")]
# second, independent judge for the revision (rev_simulatability.py)
JUDGE2_LLM = PRESETS[os.environ.get("XAI_JUDGE2", "mistral-large")]
# the model id can be overridden, e.g. XAI_JUDGE2_MODEL=mistral-small-latest when the
# account's tier does not include mistral-large-latest
if os.environ.get("XAI_JUDGE2_MODEL"):
    _m = os.environ["XAI_JUDGE2_MODEL"]
    JUDGE2_LLM = dict(JUDGE2_LLM, model=_m, name=_m.replace("-latest", ""))
# paid tiers allow faster pacing, e.g. XAI_JUDGE2_INTERVAL=0.3
if os.environ.get("XAI_JUDGE2_INTERVAL"):
    JUDGE2_LLM = dict(JUDGE2_LLM, min_interval_s=float(os.environ["XAI_JUDGE2_INTERVAL"]))

LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 2000
LLM_MAX_RETRIES = 2

# ---------------------------------------------------------------------
# Stage 6: explanation evaluation
# ---------------------------------------------------------------------
N_RANDOM_REGION_SETS = 20
CLAIM_TOL = 0.25              # tolerance (in units of series std) for claim checks
RUN_SIMULATABILITY = True

# ---------------------------------------------------------------------
# Quick end-to-end check:  XAI_SMOKE=1 python stage1_classifiers.py  (then 2..7)
# Tiny settings + dummy LLM, writes to results/xai_smoke. Use it to verify the
# pipeline in a new environment before the real (long) run.
# ---------------------------------------------------------------------
if os.environ.get("XAI_SMOKE") == "1":
    RESULTS_ROOT = "results/xai_smoke"
    DIRS = {k: v.replace("results/xai", RESULTS_ROOT, 1) for k, v in DIRS.items()}
    for _d in DIRS.values():
        os.makedirs(_d, exist_ok=True)
    DATASETS_OVERRIDE = ["GunPoint", "ItalyPowerDemand"]
    N_FOLDS = 3
    RDST_MAX_SHAPELETS = 500
    EPOCHS = 5
    N_CORRECT_PER_CLASS, N_MISCLASSIFIED = 2, 2
    N_RANDOM_RANKINGS = 3
    N_RANDOM_REGION_SETS = 5
    LLMS = [{"name": "dummy-small", "backend": "dummy"}, {"name": "dummy-large", "backend": "dummy"}]
    JUDGE_LLM = {"name": "dummy-judge", "backend": "dummy"}
    JUDGE2_LLM = {"name": "dummy-judge2", "backend": "dummy"}
    PRESETS.update({l["name"]: l for l in LLMS})
