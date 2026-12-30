"""
explain_eval.py  --  metrics for LLM explanations (Stage 6)
==========================================================
1. Claim verification     each typed claim is checked against the actual series
                          and class prototypes  -> claim accuracy / hallucination rate
2. Region faithfulness    delete the regions the LLM called important and measure
                          the drop in the model's score, compared with random
                          regions of the same total length -> faithfulness gain,
                          percentile, flip rate
3. Region agreement       IoU between LLM regions and the top-attribution mask of
                          equal length (does the LLM follow the evidence?)
4. Simulatability         (in stage6 script) judge accuracy with vs without the
                          masked explanation
"""

import numpy as np

import xai_config as C
from attribution import fill_masked
from evidence import regions_to_mask, _slope

TOL = C.CLAIM_TOL


def clean_regions(key_regions, L):
    out = []
    for r in key_regions or []:
        try:
            s, e = int(r["start"]), int(r["end"])
        except Exception:
            continue
        if e < s:
            s, e = e, s
        s, e = max(0, s), min(L - 1, e)
        if e - s >= 1:
            out.append((s, e))
    return out


# ---------------------------------------------------------------------
# 1. claim verification
# ---------------------------------------------------------------------
def verify_claim(ctype, x, s, e, proto_pred, proto_other, tol=TOL):
    """Returns True / False, or None if the claim type is unknown."""
    seg = x[s:e + 1]
    sd = x.std() + 1e-8
    rise = _slope(seg) * (len(seg) - 1) / sd                  # total change in std units
    if ctype == "rising":
        return rise > tol
    if ctype == "falling":
        return rise < -tol
    if ctype == "flat":
        return seg.std() / sd < tol and abs(rise) < 2 * tol
    if ctype in ("peak", "trough"):
        v = seg if ctype == "peak" else -seg
        j = int(v.argmax())
        interior = 0 < j < len(seg) - 1
        prom = (v[j] - max(v[0], v[-1])) / sd
        return interior and prom > tol
    if ctype in ("above_runner_up_prototype", "below_runner_up_prototype"):
        if proto_other is None:
            return False
        d = (seg.mean() - proto_other[s:e + 1].mean()) / sd
        return d > tol if ctype.startswith("above") else d < -tol
    if ctype == "closer_to_predicted_prototype":
        if proto_pred is None or proto_other is None:
            return False
        return np.abs(seg - proto_pred[s:e + 1]).mean() < np.abs(seg - proto_other[s:e + 1]).mean()
    return None


def verify_claims(parsed, x, proto_pred, proto_other):
    L = len(x)
    regs = clean_regions(parsed.get("key_regions"), L)
    n_ok = n_bad = n_invalid = 0
    for cl in parsed.get("claims") or []:
        try:
            r = int(cl["region"])
            ctype = str(cl["type"])
            s, e = regs[r]
        except Exception:
            n_invalid += 1
            continue
        ok = verify_claim(ctype, x, s, e, proto_pred, proto_other)
        if ok is None:
            n_invalid += 1
        elif ok:
            n_ok += 1
        else:
            n_bad += 1
    n = n_ok + n_bad + n_invalid
    return {"n_claims": n, "claims_true": n_ok, "claims_false": n_bad, "claims_invalid": n_invalid,
            "claim_accuracy": n_ok / n if n else np.nan}


# ---------------------------------------------------------------------
# 2. region faithfulness
# ---------------------------------------------------------------------
def random_region_sets(regions, L, n_sets, rng):
    lens = [e - s + 1 for s, e in regions]
    sets = []
    for _ in range(n_sets):
        rs = []
        for ln in lens:
            s = int(rng.integers(0, max(1, L - ln + 1)))
            rs.append((s, s + ln - 1))
        sets.append(rs)
    return sets


def region_faithfulness(model, x, target, regions, fill="interp",
                        n_random=C.N_RANDOM_REGION_SETS, seed=0):
    L = len(x)
    if not regions:
        return {"coverage": 0.0, "drop": np.nan, "drop_random": np.nan, "faith_gain": np.nan,
                "faith_percentile": np.nan, "flip": np.nan, "flip_random": np.nan}
    rng = np.random.default_rng(seed)
    rsets = random_region_sets(regions, L, n_random, rng)
    batch = [x, fill_masked(x, regions_to_mask(regions, L), fill, rng)]
    batch += [fill_masked(x, regions_to_mask(rs, L), fill, rng) for rs in rsets]
    P = model.proba(np.asarray(batch, np.float32))
    p0 = P[0, target]
    drop = p0 - P[1, target]
    drops_r = p0 - P[2:, target]
    return {
        "coverage": float(regions_to_mask(regions, L).mean()),
        "drop": float(drop),
        "drop_random": float(drops_r.mean()),
        "faith_gain": float(drop - drops_r.mean()),
        "faith_percentile": float((drops_r < drop).mean() + 0.5 * (drops_r == drop).mean()),
        "flip": float(P[1].argmax() != target),
        "flip_random": float((P[2:].argmax(1) != target).mean()),
    }


# ---------------------------------------------------------------------
# 3. agreement with the attribution
# ---------------------------------------------------------------------
def iou_with_attribution(regions, attr):
    L = len(attr)
    m_llm = regions_to_mask(regions, L)
    k = int(m_llm.sum())
    if k == 0:
        return np.nan
    top = np.zeros(L, bool)
    top[np.argsort(-attr)[:k]] = True
    return float((m_llm & top).sum() / (m_llm | top).sum())
