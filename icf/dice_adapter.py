"""Unmodified ``dice-ml`` wrapper for River models via a head's sklearn-like API.

Uses model-agnostic methods ``genetic`` (primary) and ``random``. The head encodes
target class and confidence margin ``τ`` as a logit shift; DiCE always optimizes
class 1 at threshold 0.5 (genetic loss only pushes past 0.5; ``stopping_threshold``
alone would reject deeper CFs rather than produce them).
"""
from __future__ import annotations

import logging
import os
import random
import warnings

import numpy as np
import pandas as pd

from .models import sigmoid

os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")
logging.getLogger("dice_ml").setLevel(logging.ERROR)

import dice_ml  # noqa: E402


class HeadAdapter:
    """sklearn-style adapter: DiCE class 1 ⇔ ``r_c(x) >= 0``."""

    BIG = 200          # cache threshold for DiCE background KD-tree probes

    def __init__(self, head, target: int, feature_names):
        self.head, self.target, self.names = head, target, list(feature_names)
        self._cache = {}

    def _r(self, X) -> np.ndarray:
        A = X[self.names].to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else \
            np.atleast_2d(np.asarray(X, dtype=float))
        if len(A) < self.BIG:
            return self.head.r(A, self.target)
        key = (A.shape, A.tobytes())
        if key not in self._cache:
            self._cache[key] = self.head.r(A, self.target)
        return self._cache[key]

    def predict_proba(self, X) -> np.ndarray:
        p = sigmoid(self._r(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self._r(X) >= 0).astype(np.int64)


class DiceGenerator:
    """Generate DiCE CFs for a head; background data = warm-start set."""

    def __init__(self, X_bg: np.ndarray, y_bg: np.ndarray, feature_names, method: str = "genetic",
                 seed: int = 0, precision: int = 4, proximity_weight: float = 0.2,
                 sparsity_weight: float = 0.2, maxiterations: int = 500, sample_size: int = 1000):
        assert method in ("genetic", "random")
        self.names, self.method, self.seed, self.precision = list(feature_names), method, seed, precision
        df = pd.DataFrame(np.round(X_bg, precision), columns=self.names)
        df["y"] = np.asarray(y_bg, dtype=np.int64)
        self.X_bg = df[self.names].to_numpy()
        self.data = dice_ml.Data(dataframe=df, continuous_features=self.names, outcome_name="y",
                                 continuous_features_precision={f: precision for f in self.names})
        self.permitted = {f: [0.0, 1.0] for f in self.names}
        if method == "genetic":
            self.kw = dict(proximity_weight=proximity_weight, sparsity_weight=sparsity_weight,
                           maxiterations=maxiterations)
        else:
            self.kw = dict(sample_size=sample_size, posthoc_sparsity_algorithm="binary")

    def generate(self, head, X_query: np.ndarray, target: int, total_cfs: int = 1) -> list:
        """Per-query list of CF arrays ``(k, d)``; empty array if none found."""
        adapter = HeadAdapter(head, target, self.names)
        out = [np.empty((0, len(self.names))) for _ in range(len(X_query))]
        # genetic seeds from background target-class points; too few → infinite resample loop
        if (adapter.predict(self.X_bg) == 1).sum() < 10 * total_cfs:
            return out
        model = dice_ml.Model(model=adapter, backend="sklearn", model_type="classifier")
        explainer = dice_ml.Dice(self.data, model, method=self.method)
        for i, x in enumerate(X_query):
            s = self.seed * 7919 + i
            random.seed(s)
            np.random.seed(s % 2**32)
            kw = dict(self.kw, random_seed=s) if self.method == "random" else self.kw
            query = pd.DataFrame([np.round(x, self.precision)], columns=self.names)
            try:
                res = explainer.generate_counterfactuals(
                    query, total_CFs=total_cfs, desired_class=1, stopping_threshold=0.5,
                    permitted_range=self.permitted, verbose=False, **kw)
                cf = res.cf_examples_list[0].final_cfs_df
                if cf is not None and len(cf):
                    out[i] = cf[self.names].to_numpy(dtype=float)
            except Exception:
                pass
        return out
