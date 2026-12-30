# Faithful When Grounded

Code for **"Faithful When Grounded: Evaluating Evidence-Based LLM Explanations of Time Series Classifiers"**
(Mehmet Kurnaz, Celal Alagöz; Sivas University of Science and Technology).

A strong time series classifier (RDST or MiniROCKET) makes the prediction. An LLM is used only as the
*explainer*: it receives the series, an attribution map or structured evidence computed from the model
(regions, class prototypes, the nearest unlike neighbour, RDST shapelets) and writes a structured
explanation. Each explanation is scored for faithfulness (deleting the regions it names, against random
regions of the same length), claim correctness (rule-based checks on the series) and simulatability
(an LLM judge predicts the classifier's output with and without the explanation, after label masking).

```
series ─► classifier ─► prediction
             ├─► attributions (occlusion, shapelet decomposition, random)      stage 2
             │      └─► deletion faithfulness of the attributions              stage 3
             ├─► evidence: regions, prototypes, unlike neighbour, shapelets    stage 4
             └─► explanation under 4 conditions + template explainer           stage 5, rev_template_baseline
                    └─► faithfulness, IoU, claims, simulatability              stage 6, rev_*
```

Input conditions: `raw` (series only), `attr` (attribution map), `evidence` (structured evidence),
`evidence_random` (same structure, regions from a random attribution — the control that shows whether
the explainer follows its evidence). The `template` explainer writes the evidence into fixed sentences
without an LLM.

## Setup

```bash
pip install -r requirements.txt
python download_ucr.py            # UCR archive subset into ucr_data/
```

API keys are read from environment variables only — never put them in the code:

| Variable | Used for |
|---|---|
| `GROQ_API_KEY` | GPT-OSS-120B, GPT-OSS-20B, Llama-3.1-8B explainers |
| `OPENAI_API_KEY` | GPT-4o-mini judge (simulatability) |
| `MISTRAL_API_KEY` | second judge, Mistral Medium (optional, `REV_SIM_JUDGE2=1`) |
| — | Qwen2.5-7B runs locally through [Ollama](https://ollama.com) (`http://localhost:11434`) |

All LLM calls are cached, and every script resumes where it stopped.

## Running

Main pipeline (22 original datasets, resample 0):

```bash
python run_all.py            # stages 1–8; or e.g. `python run_all.py 5 6`
```

Useful environment variables (see `xai_config.py`):
`XAI_DATASETS=ext` (the 23 added datasets), `XAI_EXPLAIN_FOLDS=0,1,2,3,4` (more resamples),
`XAI_LLMS=gpt-oss-120b,qwen2.5-7b` (explainers), `XAI_MODELS=rdst,minirocket`, `XAI_CONDITIONS=...`.

Revision analyses (outputs in `results/xai_rev/`):

| Script | Paper |
|---|---|
| `rev_train_extra_folds.py` | resamples 1–4 (RQ2) |
| `rev_template_baseline.py` | template explainer, relay ratio (RQ1) |
| `rev_select_attribution.py` | attribution selection on held-out instances |
| `rev_region_fills.py` | mean / noise / unlike-neighbour fills, 100 random region sets (RQ2) |
| `rev_metric_robustness.py` | 10/40 segments, insertion, single-segment deletion |
| `rev_shapelet_stability.py` | RDST attribution across ridge alpha and resamples |
| `rev_downsample_explain.py`, `rev_eval.py downsample` | prompt resolution 32 / 128 / full |
| `rev_ablation_explain.py`, `rev_eval.py ablation` | evidence ablation and shapelet-evidence arm |
| `rev_claims.py tol` | claim tolerance sweep |
| `rev_simulatability.py` | corrected label mask, text-only leak judge, LAS, second judge (RQ3) |
| `rev_stats.py` | all dataset-level statistics and tables |
| `figs_dmkd.py` | figures of the manuscript |

`docs/runbook_colab_tr.md` lists the exact order and commands used on Google Colab (in Turkish).

## Statistics

The dataset is the unit of analysis: metrics are averaged within (dataset, classifier), then over the
two classifiers, and with several resamples over resamples. Contrasts use the Wilcoxon signed-rank test
over datasets, the rank-biserial correlation, a 10,000-sample percentile bootstrap for the 95% CI of the
mean difference, and Holm correction over all contrasts of a table.

## Data and results

The UCR datasets come from the [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/).
The cached LLM responses and per-instance results are archived separately on Zenodo (see the paper).

## Notes

- `models.py` and `data_io.py` try optional helpers from the authors' other projects and fall back to
  `aeon` / NumPy implementations when they are not importable; the fallbacks are what this repository uses.
- Claim correctness is measured by the rule-based checker in `explain_eval.py`; it has not been validated
  against human annotation (see the limitations section of the paper). `rev_claims.py kit|kappa` prepares
  and scores a two-annotator study.

## Citation

See `CITATION.cff`. License: MIT (`LICENSE`).
