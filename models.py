"""
models.py  --  classifier wrappers with ONE interface for every stage
===================================================================
All wrappers work on z-normalised 2-D input X: (N, L) and expose

    fit(X, y_enc)
    decision(X)   -> (N, C) raw class scores
    proba(X)      -> (N, C) softmax(decision)      (used for perturbation tests)
    predict(X)    -> (N,)   argmax

Models
------
RDSTModel        Random Dilated Shapelet Transform + StandardScaler + RidgeCV.
                 Accuracy close to the ROCKET family, but GLASS-BOX: every
                 prediction decomposes exactly into per-shapelet contributions
                 that are located in time (see shapelet_contributions()).
MiniRocketModel  Your sktime MiniRocket pipeline if importable, else aeon's.
KerasModel       Your TCN / Mamba builders if importable, else a small FCN.
                 Differentiable -> Integrated Gradients.

Note on proba(): Ridge classifiers have no probabilities. softmax(decision) is a
monotone score, NOT a calibrated probability; the faithfulness metrics use it
only for relative drops, and label flips are reported alongside.
"""

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifierCV

import xai_config as C


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _ridge_scores(ridge, Z):
    d = ridge.decision_function(Z)
    if d.ndim == 1:                                   # binary: class 1 score = d, class 0 = 0
        d = np.stack([np.zeros_like(d), d], axis=1)
    return d


def _ridge_coef_matrix(ridge):
    W = np.atleast_2d(ridge.coef_)                    # sklearn may store binary coef_ as 1-D
    if W.shape[0] == 1:                               # binary -> consistent with _ridge_scores
        W = np.vstack([np.zeros_like(W), W])
    return W


class BaseModel:
    name = "base"

    def proba(self, X, batch=512):
        out = [softmax(self.decision(X[i:i + batch])) for i in range(0, len(X), batch)]
        return np.vstack(out)

    def predict(self, X):
        return self.proba(X).argmax(axis=1)


# =====================================================================
# RDST (glass-box main model)
# =====================================================================
class RDSTModel(BaseModel):
    name = "rdst"

    def __init__(self, max_shapelets=C.RDST_MAX_SHAPELETS, random_state=0, n_jobs=C.RDST_N_JOBS):
        self.max_shapelets = max_shapelets
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        from aeon.transformations.collection.shapelet_based import RandomDilatedShapeletTransform
        self.transformer = RandomDilatedShapeletTransform(
            max_shapelets=self.max_shapelets, random_state=self.random_state, n_jobs=self.n_jobs)
        F = self.transformer.fit_transform(X[:, None, :], y)
        self.scaler = StandardScaler(with_mean=True)
        Z = self.scaler.fit_transform(F)
        self.ridge = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
        self.ridge.fit(Z, y)
        self.n_classes = len(np.unique(y))
        return self

    def _z(self, X):
        return self.scaler.transform(self.transformer.transform(X[:, None, :]))

    def decision(self, X):
        return _ridge_scores(self.ridge, self._z(X))

    def n_params(self):
        vals, _, lengths = self.transformer.shapelets_[:3]
        return int(lengths.sum() + self.ridge.coef_.size + self.ridge.intercept_.size)

    # ---------------- glass-box explanation ----------------
    def shapelet_contributions(self, x, c_pred, c_other):
        """
        Exact decomposition of the margin  score(c_pred) - score(c_other)
        into per-shapelet terms (each shapelet has 3 features: min-distance,
        match location, occurrence count).

        Returns list of dicts sorted by |contribution|, and a time-domain
        attribution map where each shapelet's contribution is spread over the
        time points it matched (start + k*dilation).
        """
        vals, _, lengths, dilations, thresholds, normalises, _, _, sh_classes = self.transformer.shapelets_
        F = self.transformer.transform(x[None, None, :])[0]
        z = self.scaler.transform(F[None])[0]
        W = _ridge_coef_matrix(self.ridge)
        w_margin = W[c_pred] - W[c_other]
        contrib_feat = w_margin * z                              # (3*n_shp,)
        n_shp = len(lengths)
        contrib = contrib_feat.reshape(n_shp, 3).sum(axis=1)

        L = len(x)
        attr = np.zeros(L, dtype=np.float64)
        cover = np.zeros(L, dtype=np.float64)
        info = []
        for i in range(n_shp):
            start = int(F[3 * i + 1])
            idx = start + np.arange(int(lengths[i])) * int(dilations[i])
            idx = idx[idx < L]
            if len(idx) == 0:
                continue
            attr[idx] += contrib[i] / len(idx)
            cover[idx] += 1
            info.append({
                "shapelet_id": i,
                "contribution": float(contrib[i]),
                "length": int(lengths[i]),
                "dilation": int(dilations[i]),
                "match_start": int(idx[0]),
                "match_end": int(idx[-1]),
                "match_distance": float(F[3 * i]),
                "occurrences": int(F[3 * i + 2]),
                "normalised": bool(normalises[i]),
                "extracted_from_class": int(sh_classes[i]) if np.ndim(sh_classes) else None,
                "values": vals[i, 0, :int(lengths[i])].astype(float).round(3).tolist(),
            })
        info.sort(key=lambda d: -abs(d["contribution"]))
        intercept_margin = float(np.atleast_1d(self._intercepts())[c_pred] - np.atleast_1d(self._intercepts())[c_other])
        return info, attr, float(contrib.sum() + intercept_margin)

    def _intercepts(self):
        b = np.atleast_1d(self.ridge.intercept_)
        if b.shape[0] == 1:
            b = np.array([0.0, b[0]])
        return b


# =====================================================================
# MiniROCKET (strong black-box reference)
# =====================================================================
class MiniRocketModel(BaseModel):
    name = "minirocket"

    def __init__(self, random_state=0):
        self.random_state = random_state

    def fit(self, X, y):
        try:                                    # your project pipeline (sktime)
            from baseline_models import build_minirocket_pipeline, to_minirocket_input
            self._to_input = to_minirocket_input
            self.pipe = build_minirocket_pipeline(random_state=self.random_state)
        except Exception:                       # aeon fallback
            from aeon.transformations.collection.convolution_based import MiniRocket
            from sklearn.pipeline import make_pipeline
            self._to_input = lambda A: A[:, None, :]
            self.pipe = make_pipeline(MiniRocket(random_state=self.random_state),
                                      StandardScaler(with_mean=True),
                                      RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
        self.pipe.fit(self._to_input(X), y)
        self.n_classes = len(np.unique(y))
        return self

    def decision(self, X):
        d = self.pipe.decision_function(self._to_input(X))
        if d.ndim == 1:
            d = np.stack([np.zeros_like(d), d], axis=1)
        return d

    def n_params(self):
        try:
            from baseline_models import minirocket_effective_params
            return int(minirocket_effective_params(self.pipe))
        except Exception:
            return int(self.pipe[-1].coef_.size)

    def __getstate__(self):                     # lambdas are not picklable
        d = self.__dict__.copy()
        d.pop("_to_input", None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        try:
            from baseline_models import to_minirocket_input
            first = self.pipe.steps[0][1].__class__.__module__
            self._to_input = to_minirocket_input if first.startswith("sktime") else (lambda A: A[:, None, :])
        except Exception:
            self._to_input = lambda A: A[:, None, :]


# =====================================================================
# Keras (differentiable -> Integrated Gradients)
# =====================================================================
def _fallback_fcn(input_shape, num_classes):
    from tensorflow import keras
    inp = keras.Input(shape=input_shape)
    h = inp
    for f, k in [(64, 8), (128, 5), (64, 3)]:
        h = keras.layers.Conv1D(f, k, padding="same")(h)
        h = keras.layers.BatchNormalization()(h)
        h = keras.layers.Activation("relu")(h)
    h = keras.layers.GlobalAveragePooling1D()(h)
    out = keras.layers.Dense(num_classes, activation="softmax")(h)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(C.LR),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class KerasModel(BaseModel):
    """kind: 'tcn' | 'mamba_tiny' | 'mamba_light' | 'mamba_large' | 'fcn'"""

    def __init__(self, kind="tcn"):
        self.kind = kind
        self.name = kind

    def build(self, L, num_classes):
        from tensorflow import keras
        keras.backend.clear_session()
        input_shape = (L, 1)
        self.L, self.num_classes = L, num_classes
        try:
            if self.kind == "tcn":
                from baseline_models import build_compiled_tcn
                self.model = build_compiled_tcn(input_shape, num_classes, learning_rate=C.LR,
                                                weight_decay=C.WEIGHT_DECAY,
                                                label_smoothing=C.LABEL_SMOOTHING)
            elif self.kind.startswith("mamba"):
                from mamba_kd_model import build_mamba_classifier, compile_classifier
                self.model = build_mamba_classifier(input_shape, num_classes,
                                                    preset=self.kind.split("_", 1)[1])
                compile_classifier(self.model, learning_rate=C.LR, weight_decay=C.WEIGHT_DECAY,
                                   label_smoothing=C.LABEL_SMOOTHING)
            else:
                raise ImportError
            self.backbone = self.kind
        except ImportError:
            print(f"   (project builder for '{self.kind}' not importable -> fallback FCN)")
            self.model = _fallback_fcn(input_shape, num_classes)
            self.backbone = "fcn_fallback"
        return self

    def fit(self, X, y, X_val=None, y_val=None):
        from tensorflow import keras
        if not hasattr(self, "model"):
            self.build(X.shape[1], len(np.unique(y)))
        try:
            from common import fit_eval                      # your training loop
            Xv = X if X_val is None else X_val
            yv = y if y_val is None else y_val
            fit_eval(self.model, X[..., None], y, Xv[..., None], yv,
                     epochs=C.EPOCHS, batch_size=C.BATCH_SIZE, patience=C.PATIENCE)
        except ImportError:
            cb = [keras.callbacks.EarlyStopping(monitor="loss", patience=C.PATIENCE,
                                                restore_best_weights=True)]
            self.model.fit(X[..., None], y, epochs=C.EPOCHS, batch_size=C.BATCH_SIZE,
                           verbose=0, callbacks=cb)
        return self

    def decision(self, X):
        p = self.model.predict(X[..., None], verbose=0, batch_size=256)
        return np.log(np.clip(p, 1e-12, 1.0))   # log-probs -> softmax gives p back

    def n_params(self):
        return int(self.model.count_params())

    def save(self, path):
        self.model.save_weights(path + ".weights.h5")

    def load(self, path, L, num_classes):
        self.build(L, num_classes)
        self.model(np.zeros((1, L, 1), np.float32))
        self.model.load_weights(path + ".weights.h5")
        return self


# =====================================================================
def make_model(label, fold=0):
    if label == "rdst":
        return RDSTModel(random_state=fold)
    if label == "minirocket":
        return MiniRocketModel(random_state=fold)
    return KerasModel(kind=label)


def is_neural(label):
    return label not in ("rdst", "minirocket")


def model_path(dset_name, label, fold):
    return os.path.join(C.DIRS["models"], f"{dset_name}__{label}__fold{fold}")


def save_model(m, dset_name, label, fold, meta):
    from data_io import save_pickle
    p = model_path(dset_name, label, fold)
    if is_neural(label):
        m.save(p)
        save_pickle({"meta": meta, "backbone": m.backbone}, p + ".meta.pkl")
    else:
        save_pickle({"meta": meta, "model": m}, p + ".pkl")


def load_model(dset_name, label, fold):
    from data_io import load_pickle
    p = model_path(dset_name, label, fold)
    if is_neural(label):
        d = load_pickle(p + ".meta.pkl")
        meta = d["meta"]
        m = KerasModel(kind=label).load(p, meta["L"], meta["n_classes"])
        return m, meta
    d = load_pickle(p + ".pkl")
    return d["model"], d["meta"]
