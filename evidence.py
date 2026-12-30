"""
evidence.py  --  turn an attribution map into STRUCTURED, VERIFIABLE evidence
============================================================================
The LLM never sees a heat map it has to "read". It gets a small JSON of facts
computed from the data and the model:

  prediction      predicted class, runner-up class, scores
  regions         top-k attributed intervals [start, end] with numeric stats
                  (start/end/min/max values, slope) and a contrast against the
                  class prototypes of the predicted and runner-up class
  prototypes      medoid of each class (from the training fold)
  nearest_unlike  nearest training series the model assigns to the runner-up
                  class (Native-Guide style) and where it differs most
  shapelets       (RDST only) top shapelets with sign, span, length, dilation

All numbers are in z-normalised units and ORIGINAL time indices, so every claim
the LLM makes about them can be checked programmatically in Stage 6.
"""

import numpy as np
import xai_config as C


# ---------------------------------------------------------------------
def paa(x, m):
    """Piecewise aggregate approximation. Returns (values, start_indices)."""
    L = len(x)
    if L <= m:
        return x.copy(), np.arange(L)
    edges = np.linspace(0, L, m + 1).round().astype(int)
    vals = np.array([x[edges[i]:edges[i + 1]].mean() for i in range(m)])
    return vals, edges[:-1]


def regions_from_attr(attr, quantile=C.REGION_QUANTILE, min_frac=C.MIN_REGION_FRAC,
                      top_k=C.TOP_REGIONS):
    """Connected intervals of high POSITIVE attribution, ranked by mass."""
    L = len(attr)
    pos = np.clip(attr, 0, None)
    if pos.max() <= 0:
        return []
    thr = np.quantile(pos[pos > 0], quantile) if (pos > 0).sum() > 5 else 0.0
    on = pos >= max(thr, 1e-12)
    min_len = max(2, int(round(min_frac * L)))
    # close small gaps
    idx = np.where(on)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= min_len:
            on[a:b] = True
    regs, t = [], 0
    while t < L:
        if on[t]:
            s = t
            while t < L and on[t]:
                t += 1
            e = t - 1
            if e - s + 1 < min_len:          # widen tiny regions symmetrically
                pad = (min_len - (e - s + 1)) // 2 + 1
                s, e = max(0, s - pad), min(L - 1, e + pad)
            regs.append((s, e, float(pos[s:e + 1].sum())))
        t += 1
    regs.sort(key=lambda r: -r[2])
    return [(int(s), int(e)) for s, e, _ in regs[:top_k]]


def regions_to_mask(regions, L):
    m = np.zeros(L, bool)
    for s, e in regions:
        s, e = max(0, int(s)), min(L - 1, int(e))
        if e >= s:
            m[s:e + 1] = True
    return m


def medoid(Xc, max_n=C.PROTOTYPE_MAX_PER_CLASS, seed=0):
    rng = np.random.default_rng(seed)
    if len(Xc) > max_n:
        Xc = Xc[rng.choice(len(Xc), max_n, replace=False)]
    D = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(-1)
    return Xc[D.sum(1).argmin()]


def class_prototypes(X_train, y_train, n_classes):
    return {c: medoid(X_train[y_train == c]) for c in range(n_classes) if (y_train == c).any()}


def _slope(seg):
    if len(seg) < 2:
        return 0.0
    t = np.arange(len(seg))
    return float(np.polyfit(t, seg, 1)[0])


def region_stats(x, s, e, protos, c_pred, c_other, names):
    seg = x[s:e + 1]
    st = {
        "start": int(s), "end": int(e),
        "value_at_start": round(float(seg[0]), 3),
        "value_at_end": round(float(seg[-1]), 3),
        "min": round(float(seg.min()), 3), "t_min": int(s + seg.argmin()),
        "max": round(float(seg.max()), 3), "t_max": int(s + seg.argmax()),
        "mean": round(float(seg.mean()), 3),
        "slope_per_step": round(_slope(seg), 4),
    }
    for tag, c in (("predicted", c_pred), ("runner_up", c_other)):
        if c in protos:
            p = protos[c][s:e + 1]
            st[f"{tag}_class_prototype_mean"] = round(float(p.mean()), 3)
            st[f"mean_abs_diff_to_{tag}_prototype"] = round(float(np.abs(seg - p).mean()), 3)
    return st


def nearest_unlike_neighbour(x, X_train, train_pred, c_other):
    cand = np.where(train_pred == c_other)[0]
    if len(cand) == 0:
        return None
    d = np.sqrt(((X_train[cand] - x) ** 2).sum(1))
    j = cand[d.argmin()]
    diff = np.abs(X_train[j] - x)
    w = max(3, int(round(C.OCCLUSION_WINDOW_FRAC * len(x))))
    sm = np.convolve(diff, np.ones(w) / w, mode="same")
    t = int(sm.argmax())
    s, e = max(0, t - w // 2), min(len(x) - 1, t + w // 2)
    return {"train_index": int(j), "distance": round(float(d.min()), 3),
            "largest_difference_region": [int(s), int(e)],
            "mean_value_there_query": round(float(x[s:e + 1].mean()), 3),
            "mean_value_there_unlike_neighbour": round(float(X_train[j][s:e + 1].mean()), 3),
            "_series": X_train[j]}


def build_evidence(x, proba, attr, protos, names, X_train, train_pred,
                   shapelet_info=None, n_shapelets=C.N_TOP_SHAPELETS):
    """Everything the LLM may use, as a JSON-serialisable dict (+ private arrays)."""
    order = np.argsort(-proba)
    c_pred, c_other = int(order[0]), int(order[1])
    regs = regions_from_attr(attr)
    ev = {
        "prediction": {
            "predicted_class": names[c_pred],
            "runner_up_class": names[c_other],
            "score_predicted": round(float(proba[c_pred]), 3),
            "score_runner_up": round(float(proba[c_other]), 3),
        },
        "series_length": int(len(x)),
        "regions": [region_stats(x, s, e, protos, c_pred, c_other, names) for s, e in regs],
    }
    nun = nearest_unlike_neighbour(x, X_train, train_pred, c_other)
    if nun is not None:
        ev["nearest_unlike_neighbour"] = {k: v for k, v in nun.items() if not k.startswith("_")}
    if shapelet_info:
        top = []
        for d in shapelet_info[:n_shapelets]:
            top.append({
                "effect": "supports predicted class" if d["contribution"] > 0 else "supports runner-up class",
                "contribution": round(d["contribution"], 3),
                "matched_span": [d["match_start"], d["match_end"]],
                "length": d["length"], "dilation": d["dilation"],
                "match_distance": round(d["match_distance"], 3),
                "occurrences": d["occurrences"],
                "extracted_from_class": (names[d["extracted_from_class"]]
                                         if d["extracted_from_class"] is not None
                                         and 0 <= d["extracted_from_class"] < len(names) else None),
            })
        ev["top_shapelets"] = top
    private = {"c_pred": c_pred, "c_other": c_other, "regions": regs,
               "nun_series": None if nun is None else nun["_series"]}
    return ev, private
