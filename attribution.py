"""
attribution.py  --  attribution methods + perturbation utilities
===============================================================
Attribution maps are (L,) arrays for ONE instance and ONE target class
(the model's predicted class). Positive = supports the prediction.

    shapelet_attribution   glass-box, exact for RDST (margin vs runner-up)
    occlusion_attribution  model-agnostic sliding-window occlusion
    integrated_gradients   Keras models
    random_attribution     smoothed noise, the control every method must beat

Perturbation ("deletion") for time series: replacing points with zeros creates
out-of-distribution spikes, so the default fill is LINEAR INTERPOLATION across
the removed stretch; "mean" and "noise" are kept as robustness checks
(Schlegel & Keim 2023 show conclusions can depend on the fill).
"""

import numpy as np
import xai_config as C


# ---------------------------------------------------------------------
# perturbation
# ---------------------------------------------------------------------
def fill_masked(x, mask, mode="interp", rng=None):
    """Return a copy of x with x[mask] replaced according to mode."""
    x2 = x.copy()
    if not mask.any():
        return x2
    if mode == "interp":
        keep = np.where(~mask)[0]
        if len(keep) == 0:
            x2[:] = 0.0
        else:
            x2[mask] = np.interp(np.where(mask)[0], keep, x[keep])
    elif mode == "mean":
        x2[mask] = x.mean()
    elif mode == "noise":
        rng = rng or np.random.default_rng(0)
        x2[mask] = rng.normal(x.mean(), x.std() + 1e-8, size=int(mask.sum()))
    else:
        raise ValueError(mode)
    return x2


def segment_bounds(L, n_segments):
    edges = np.linspace(0, L, n_segments + 1).round().astype(int)
    return [(edges[i], edges[i + 1]) for i in range(n_segments) if edges[i + 1] > edges[i]]


# ---------------------------------------------------------------------
# attribution methods
# ---------------------------------------------------------------------
def occlusion_attribution(model, X, targets, fill="interp",
                          window_frac=C.OCCLUSION_WINDOW_FRAC,
                          stride_frac=C.OCCLUSION_STRIDE_FRAC):
    """
    Sliding-window occlusion. attr[t] = mean drop of p(target) over all
    windows covering t. X: (n, L), targets: (n,) -> (n, L)
    """
    n, L = X.shape
    w = max(3, int(round(window_frac * L)))
    s = max(1, int(round(stride_frac * w)))
    starts = list(range(0, max(1, L - w + 1), s))
    if starts[-1] != L - w:
        starts.append(max(0, L - w))

    copies = []
    for i in range(n):
        for st in starts:
            m = np.zeros(L, bool)
            m[st:st + w] = True
            copies.append(fill_masked(X[i], m, fill))
    P = model.proba(np.asarray(copies, np.float32))
    p0 = model.proba(X)

    A = np.zeros((n, L))
    for i in range(n):
        acc = np.zeros(L)
        cnt = np.zeros(L)
        for j, st in enumerate(starts):
            drop = p0[i, targets[i]] - P[i * len(starts) + j, targets[i]]
            acc[st:st + w] += drop
            cnt[st:st + w] += 1
        A[i] = acc / np.maximum(cnt, 1)
    return A


def integrated_gradients(keras_model, X, targets, steps=C.IG_STEPS, baseline=None):
    """Integrated Gradients for a Keras model with softmax output. X: (n, L)."""
    import tensorflow as tf
    n, L = X.shape
    base = np.zeros((L,), np.float32) if baseline is None else baseline.astype(np.float32)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[1:]
    A = np.zeros((n, L))
    for i in range(n):
        path = base[None, :] + alphas[:, None] * (X[i][None, :] - base[None, :])
        inp = tf.convert_to_tensor(path[..., None])
        with tf.GradientTape() as tape:
            tape.watch(inp)
            out = keras_model(inp, training=False)[:, int(targets[i])]
        g = tape.gradient(out, inp).numpy()[..., 0]           # (steps, L)
        A[i] = (X[i] - base) * g.mean(axis=0)
    return A


def random_attribution(L, rng, smooth_frac=C.OCCLUSION_WINDOW_FRAC):
    """Smoothed random map (same smoothness scale as occlusion)."""
    w = max(3, int(round(smooth_frac * L)))
    r = rng.normal(size=L + w)
    r = np.convolve(r, np.ones(w) / w, mode="same")[:L]
    return r


def shapelet_attribution(rdst_model, x, c_pred, c_other):
    info, attr, _ = rdst_model.shapelet_contributions(x, c_pred, c_other)
    return attr, info


# ---------------------------------------------------------------------
# deletion curves (stage 3)
# ---------------------------------------------------------------------
def deletion_curves(model, X, targets, attrs, fill="interp",
                    n_segments=C.N_SEGMENTS, max_frac=C.DELETION_MAX_FRAC,
                    n_random=C.N_RANDOM_RANKINGS, seed=0):
    """
    Segment-level MoRF / LeRF deletion curves.

    Returns dict of arrays (n, K+1): p_morf, p_lerf, p_rand (mean over random
    rankings), plus flip indicators for MoRF. K = ceil(max_frac * n_segments).
    """
    rng = np.random.default_rng(seed)
    n, L = X.shape
    segs = segment_bounds(L, n_segments)
    S = len(segs)
    K = int(np.ceil(max_frac * S))

    def seg_scores(a):
        return np.array([a[s:e].sum() for s, e in segs])

    def masked_series(x, order, k):
        m = np.zeros(L, bool)
        for j in order[:k]:
            s, e = segs[j]
            m[s:e] = True
        return fill_masked(x, m, fill, rng)

    batch, index = [], []
    for i in range(n):
        sc = seg_scores(attrs[i])
        morf = np.argsort(-sc)
        lerf = np.argsort(sc)
        rands = [rng.permutation(S) for _ in range(n_random)]
        for k in range(K + 1):
            batch.append(masked_series(X[i], morf, k)); index.append((i, "morf", k, 0))
            batch.append(masked_series(X[i], lerf, k)); index.append((i, "lerf", k, 0))
            for r, ordr in enumerate(rands):
                batch.append(masked_series(X[i], ordr, k)); index.append((i, "rand", k, r))

    P = model.proba(np.asarray(batch, np.float32))
    out = {"p_morf": np.zeros((n, K + 1)), "p_lerf": np.zeros((n, K + 1)),
           "p_rand": np.zeros((n, K + 1)), "flip_morf": np.zeros((n, K + 1)),
           "flip_rand": np.zeros((n, K + 1))}
    for (i, kind, k, r), p in zip(index, P):
        t = targets[i]
        if kind == "rand":
            out["p_rand"][i, k] += p[t] / n_random
            out["flip_rand"][i, k] += float(p.argmax() != t) / n_random
        else:
            out[f"p_{kind}"][i, k] = p[t]
            if kind == "morf":
                out["flip_morf"][i, k] = float(p.argmax() != t)
    return out


def curve_metrics(curves):
    """AOPC (MoRF), AOPC of random ranking, and ABPC = area between LeRF and MoRF."""
    p0 = curves["p_morf"][:, :1]
    aopc_morf = (p0 - curves["p_morf"][:, 1:]).mean(axis=1)
    aopc_rand = (p0 - curves["p_rand"][:, 1:]).mean(axis=1)
    aopc_lerf = (p0 - curves["p_lerf"][:, 1:]).mean(axis=1)
    abpc = (curves["p_lerf"][:, 1:] - curves["p_morf"][:, 1:]).mean(axis=1)
    return {
        "aopc_morf": aopc_morf, "aopc_rand": aopc_rand, "aopc_lerf": aopc_lerf,
        "aopc_gain": aopc_morf - aopc_rand, "abpc": abpc,
        "flip_morf": curves["flip_morf"][:, 1:].mean(axis=1),
        "flip_rand": curves["flip_rand"][:, 1:].mean(axis=1),
    }
