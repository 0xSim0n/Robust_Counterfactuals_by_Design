"""Incremental River classifiers with a shared numpy batch interface.

Base: ``lr``, ``hat``, ``arf``. Slower ablation twins: ``lr_slow``, ``ht``, ``arf_nodrift``.
"""
from __future__ import annotations

import copy

import numpy as np
from river import forest, linear_model, optim, tree
from river.drift import NoDrift

EPS = 1e-3                      # clip probs so logit stays finite

BASE_KINDS = ("lr", "hat", "arf")
SLOW_OF = {"lr": "lr_slow", "hat": "ht", "arf": "arf_nodrift"}
KINDS = BASE_KINDS + tuple(SLOW_OF.values())
LR_STEP = {"lr": 0.05, "lr_slow": 0.01}


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def logit(p):
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _river_model(kind: str, seed: int):
    if kind in LR_STEP:
        step = LR_STEP[kind]
        return linear_model.LogisticRegression(optimizer=optim.SGD(step), intercept_lr=step)
    if kind == "hat":
        return tree.HoeffdingAdaptiveTreeClassifier(grace_period=50, seed=seed)
    if kind == "ht":
        return tree.HoeffdingTreeClassifier(grace_period=50)
    if kind == "arf":
        return forest.ARFClassifier(n_models=10, seed=seed)
    if kind == "arf_nodrift":
        return forest.ARFClassifier(n_models=10, seed=seed, drift_detector=NoDrift(), warning_detector=NoDrift())
    raise ValueError(kind)


def _p1(proba: dict) -> float:
    """P(y=1) from a River proba dict; empty dict → 0.5."""
    total = sum(proba.values()) if proba else 0.0
    return proba.get(1, 0.0) / total if total > 0 else 0.5


class IncrementalClassifier:
    def __init__(self, kind: str, feature_names, seed: int = 0):
        self.kind, self.names, self.seed = kind, list(feature_names), seed
        self.model = _river_model(kind, seed)
        self.is_linear = kind in LR_STEP
        self.is_forest = kind.startswith("arf")
        # Center [0,1] features for LR so SGD weights/intercept are less coupled.
        self.center = 0.5 if self.is_linear else 0.0

    def _x(self, row) -> dict:
        return dict(zip(self.names, (float(v) - self.center for v in row)))

    def learn_one(self, x, y: int):
        self.model.learn_one(self._x(x), int(y))

    def proba(self, X) -> np.ndarray:
        """P(y=1 | x) for rows of ``X``."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.is_linear:
            w = np.array([self.model.weights.get(f, 0.0) for f in self.names])
            return sigmoid((X - self.center) @ w + self.model.intercept)
        return np.array([_p1(self.model.predict_proba_one(self._x(r))) for r in X])

    def logit(self, X) -> np.ndarray:
        return logit(self.proba(X))

    def predict(self, X) -> np.ndarray:
        return (self.proba(X) >= 0.5).astype(np.int64)

    def snapshot(self) -> "IncrementalClassifier":
        return copy.deepcopy(self)

    def member_probas(self, X):
        """ARF only: per-tree P(y=1) shape ``(n, K)`` and vote weights ``(K,)``.

        Weights match ``ARFClassifier.predict_proba_one`` (current tree accuracy, or 1).
        """
        if not self.is_forest:
            raise ValueError("member_probas requires an ARF model")
        m = self.model
        w = np.array([mt.get() if (not m.disable_weighted_vote and mt.get() > 0) else 1.0 for mt in m._metrics])
        X = np.atleast_2d(np.asarray(X, dtype=float))
        P = np.full((len(X), len(m)), np.nan)
        for i, r in enumerate(X):
            x = self._x(r)
            for j, member in enumerate(m):
                proba = member.predict_proba_one(x)
                if proba:
                    P[i, j] = _p1(proba)
        return P, w
