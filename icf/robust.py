"""Classifier heads exposed to DiCE. Decision accuracy is unchanged; only the CF objective moves.

Each head returns logit ``r_c(x)`` for target class ``c``; DiCE seeks ``r_c(x) >= 0``.
Let ``z(x) = logit P(y=1|x)``, ``s_1 = +1``, ``s_0 = -1``.

* **standard:** ``r_c = s_c z - logit(τ)``
* **idb:** linear forecast of ``z`` from past model snapshots → trend ``v``, residual ``σ``;
  ``dir``: ``min(s_c z, s_c(z + H v)) - k σ - logit(τ)``;
  ``sym``: ``s_c z - H|v| - k σ - logit(τ)``
* **consensus** (ARF): ``logit(μ - κ·sd) - logit(τ)`` over tree probabilities
"""
from __future__ import annotations

import numpy as np

from .models import IncrementalClassifier, logit


def _sign(target: int) -> float:
    return 1.0 if target == 1 else -1.0


class StandardHead:
    def __init__(self, clf: IncrementalClassifier, tau: float = 0.5):
        self.clf, self.tau = clf, tau

    def r(self, X, target: int) -> np.ndarray:
        return _sign(target) * self.clf.logit(X) - logit(self.tau)


class IDBHead:
    def __init__(self, clf: IncrementalClassifier, snapshots, t_now: int, horizon: float,
                 mode: str = "dir", noise_k: float = 2.0, tau: float = 0.5):
        if len(snapshots) < 2:
            raise ValueError("IDB requires at least two past model snapshots")
        assert mode in ("dir", "sym")
        self.clf, self.horizon, self.mode, self.noise_k, self.tau = clf, float(horizon), mode, noise_k, tau
        self.models = [m for _, m in snapshots] + [clf]
        t = np.array([tk for tk, _ in snapshots] + [t_now], dtype=float)
        self.tc = t - t.mean()

    def forecast(self, X):
        """Return ``(z_t, v, σ)``: current logit, OLS slope per step, residual std."""
        Z = np.stack([m.logit(X) for m in self.models], axis=1)
        Zc = Z - Z.mean(1, keepdims=True)
        v = Zc @ self.tc / (self.tc @ self.tc)
        resid = Zc - v[:, None] * self.tc[None, :]
        sigma = np.sqrt((resid ** 2).sum(1) / (Z.shape[1] - 2))
        return Z[:, -1], v, sigma

    def r(self, X, target: int) -> np.ndarray:
        z, v, sigma = self.forecast(X)
        s = _sign(target)
        if self.mode == "dir":
            r = np.minimum(s * z, s * (z + self.horizon * v))
        else:
            r = s * z - self.horizon * np.abs(v)
        return r - self.noise_k * sigma - logit(self.tau)


class ConsensusHead:
    def __init__(self, clf: IncrementalClassifier, kappa: float = 1.0, tau: float = 0.5):
        self.clf, self.kappa, self.tau = clf, kappa, tau

    def r(self, X, target: int) -> np.ndarray:
        P, w = self.clf.member_probas(X)
        Pc = P if target == 1 else 1.0 - P
        W = np.where(np.isnan(Pc), 0.0, w[None, :])
        Pc = np.nan_to_num(Pc, nan=0.5)
        sw = np.maximum(W.sum(1), 1e-12)
        mu = (W * Pc).sum(1) / sw
        sd = np.sqrt((W * (Pc - mu[:, None]) ** 2).sum(1) / sw)
        return logit(mu - self.kappa * sd) - logit(self.tau)


def build_head(variant, clf: IncrementalClassifier, snapshots, t_now: int):
    if variant.head == "standard":
        return StandardHead(clf, variant.tau)
    if variant.head == "idb":
        return IDBHead(clf, snapshots, t_now, variant.horizon, variant.mode, variant.noise_k, variant.tau)
    if variant.head == "consensus":
        return ConsensusHead(clf, variant.kappa, variant.tau)
    raise ValueError(variant.head)
