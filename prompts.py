"""
prompts.py  --  prompt construction (Stage 5) and judge prompts (Stage 6)
========================================================================
All conditions share the same instruction and output schema; they differ ONLY
in what information is added, so differences in the metrics are attributable to
the input condition.

Output schema (every claim is machine-checkable in Stage 6):
{
  "key_regions": [{"start": int, "end": int}],          # original time indices
  "claims": [{"region": int, "type": <CLAIM_TYPES>}],   # region = index in key_regions
  "explanation": "2-4 sentences for a domain expert"
}
"""

import json
import re
import numpy as np

import xai_config as C
from evidence import paa

CLAIM_TYPES = {
    "rising": "the series increases over the region",
    "falling": "the series decreases over the region",
    "peak": "the region contains a clear local maximum",
    "trough": "the region contains a clear local minimum",
    "flat": "the series is nearly constant over the region",
    "above_runner_up_prototype": "values are higher than the typical runner-up-class series there",
    "below_runner_up_prototype": "values are lower than the typical runner-up-class series there",
    "closer_to_predicted_prototype": "the shape there is closer to the typical predicted-class "
                                     "series than to the typical runner-up-class series",
}

SYSTEM = (
    "You explain the prediction of a trained time series classifier to a domain expert. "
    "You do NOT re-classify the series: the model's prediction is given and you explain why "
    "the MODEL made it. Only state what the provided information supports; if something "
    "cannot be determined from it, do not claim it. Time indices refer to the ORIGINAL "
    "series (0-based). Answer with a single JSON object and nothing else."
)


def _fmt_series(x, m=C.LLM_SERIES_POINTS):
    v, t = paa(x, m)
    return ", ".join(f"t{int(ti)}:{vi:.2f}" for ti, vi in zip(t, v))


def _fmt_attr(a, m=C.LLM_SERIES_POINTS):
    v, t = paa(a, m)
    s = np.abs(v).max() + 1e-12
    return ", ".join(f"t{int(ti)}:{vi / s:+.2f}" for ti, vi in zip(t, v))


def _schema_text():
    types = "\n".join(f'  - "{k}": {v}' for k, v in CLAIM_TYPES.items())
    return (
        "Return JSON with exactly these keys:\n"
        '{"key_regions": [{"start": <int>, "end": <int>}, ...],   // 1-3 intervals that drove the prediction\n'
        ' "claims": [{"region": <index into key_regions>, "type": <claim type>}, ...],\n'
        ' "explanation": "<2-4 sentences>"}\n'
        f"Allowed claim types:\n{types}"
    )


def explanation_prompt(condition, dset_domain, class_names, x, evidence, attr=None,
                       evidence_random=None):
    pred = evidence["prediction"]
    parts = [
        f"DATASET: {dset_domain}",
        f"CLASSES: {', '.join(class_names)}",
        f"SERIES_LENGTH: {len(x)} (z-normalised; shown as a {min(len(x), C.LLM_SERIES_POINTS)}-point "
        f"piecewise average, each entry is t<start index>:<value>)",
        f"SERIES: {_fmt_series(x)}",
        f"MODEL PREDICTION: {pred['predicted_class']} (runner-up: {pred['runner_up_class']})",
    ]
    if condition == "attr":
        parts.append("ATTRIBUTION (importance for the predicted class, scaled to [-1, 1]; "
                     "positive = supports the prediction): " + _fmt_attr(attr))
    elif condition in ("evidence", "evidence_random"):
        ev = evidence if condition == "evidence" else evidence_random
        ev = {k: v for k, v in ev.items() if k != "prediction"}
        parts.append("EVIDENCE (computed from the data and the model):\n" + json.dumps(ev, indent=1))
    parts.append(_schema_text())
    return "\n\n".join(parts)


# ---------------------------------------------------------------------
# simulatability judge (Stage 6)
# ---------------------------------------------------------------------
def mask_labels(text, class_names):
    """Remove class names from an explanation so the judge cannot just read the label."""
    out = text or ""
    for n in sorted(class_names, key=len, reverse=True):
        out = re.sub(re.escape(n), "[CLASS]", out, flags=re.IGNORECASE)
    # any separator between "class" and the number: space, ASCII hyphen, the non-breaking
    # and other Unicode hyphens/dashes GPT-OSS writes ("class\u20111"), underscore, none
    out = re.sub(r"\bclass[\s\-\u2010-\u2015_]*\d+\b", "[CLASS]", out, flags=re.IGNORECASE)
    return out


JUDGE_SYSTEM = ("You predict what a trained classifier output for a time series. "
                "Answer with a single JSON object and nothing else.")


def simulatability_prompt(dset_domain, class_names, x, prototypes, explanation_masked=None):
    """
    The judge sees the series, one typical (medoid) series per class and,
    optionally, the label-masked explanation. Without prototypes a judge could
    not connect neutral class names to shapes, so both arms get them; the
    explanation's value is the accuracy GAIN over the no-explanation arm.
    """
    parts = [
        "WHICH_CLASS_TASK",
        f"DATASET: {dset_domain}",
        f"CLASS OPTIONS: {' | '.join(class_names)}",
        f"SERIES_LENGTH: {len(x)}",
        "TYPICAL SERIES PER CLASS:\n" + "\n".join(
            f"{class_names[c]}: {_fmt_series(p)}" for c, p in sorted(prototypes.items())),
        f"SERIES TO JUDGE: {_fmt_series(x)}",
    ]
    if explanation_masked:
        parts.append("An explanation of the model's decision (class names replaced by [CLASS]):\n"
                     + explanation_masked)
    parts.append('Which class did the MODEL predict? Return {"model_prediction": "<one of the '
                 'class options>", "confidence": <0-1>}')
    return "\n\n".join(parts)
