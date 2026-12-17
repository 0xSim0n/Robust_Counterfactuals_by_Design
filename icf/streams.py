"""Synthetic SEA / Hyperplane streams with controlled concept drift.

Time ``t`` is the sample index. Features lie in [0, 1]. ``label(X, t)`` is the oracle
label (evaluation only; the classifier never sees it).

Drift kinds: ``none``, ``gradual`` (linear ``delta(t)``), ``abrupt`` (step after ``t0``),
``original`` (River ``synth.SEA`` / ``synth.Hyperplane``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from river.datasets import synth

DRIFTS = ("gradual", "abrupt", "none", "original")
STREAMS = ("sea", "hyperplane")


@dataclass
class DriftSchedule:
    kind: str                    # none | gradual | abrupt | original
    magnitude: float             # gradual: total delta change; abrupt: jump size
    n_total: int
    t_abrupt: int | None = None

    def delta(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if self.kind == "none":
            return np.zeros_like(t)
        if self.kind == "gradual":
            return self.magnitude * t / self.n_total
        if self.kind == "abrupt":
            return np.where(t >= self.t_abrupt, self.magnitude, 0.0)
        raise ValueError(self.kind)


class Stream:
    name: str
    d: int
    noise: float
    feature_names: list
    drifting: np.ndarray         # features affected by drift

    def __init__(self, schedule: DriftSchedule):
        self.schedule = schedule

    @property
    def change_points(self) -> tuple:
        t = self.schedule.t_abrupt
        return () if t is None else (t,)

    def label_delta(self, X: np.ndarray, delta) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def label(self, X: np.ndarray, t) -> np.ndarray:
        """Oracle labels of ``X`` at time ``t`` (no label noise)."""
        return self.label_delta(X, self.schedule.delta(t))

    def generate(self, rng: np.random.Generator):
        """Full stream: ``X``, noisy ``y``, clean ``y_clean``. Sample ``t`` uses concept at ``t``."""
        n = self.schedule.n_total
        X = rng.uniform(0.0, 1.0, size=(n, self.d))
        y_clean = self.label_delta(X, self.schedule.delta(np.arange(n)))
        flip = rng.random(n) < self.noise
        return X, np.where(flip, 1 - y_clean, y_clean).astype(np.int64), y_clean.astype(np.int64)

    def disagreement(self, t_a: int, t_b: int, n: int = 200_000, seed: int = 0) -> float:
        """Fraction of points whose oracle label differs between ``t_a`` and ``t_b``."""
        X = np.random.default_rng(seed).uniform(0.0, 1.0, size=(n, self.d))
        return float(np.mean(self.label(X, t_a) != self.label(X, t_b)))


class SEAStream(Stream):
    """Class 1 iff ``x1 + x2 <= theta0 + delta(t)``; ``x3`` irrelevant. Noise 10%."""
    name, d, noise = "SEA", 3, 0.10
    feature_names = ["x1", "x2", "x3"]
    drifting = np.array([True, True, False])

    def __init__(self, schedule: DriftSchedule, theta0: float = 1.0):
        super().__init__(schedule)
        self.theta0 = theta0

    def theta(self, t) -> np.ndarray:
        return self.theta0 + self.schedule.delta(t)

    def label_delta(self, X, delta):
        return (X[:, 0] + X[:, 1] <= self.theta0 + delta).astype(np.int64)


class HyperplaneStream(Stream):
    """Class 1 iff ``w(t)·x >= 0.5·sum(w(t))`` with ``w(t) = w0 + delta(t)·s``. Noise 5%."""
    name, d, noise = "Hyperplane", 10, 0.05

    def __init__(self, schedule: DriftSchedule, seed: int = 0, n_drift: int = 3):
        super().__init__(schedule)
        self.feature_names = [f"x{i + 1}" for i in range(self.d)]
        self.w0 = np.random.default_rng(1000 + seed).uniform(0.45, 0.75, size=self.d)
        self.s = np.zeros(self.d)
        self.s[:n_drift] = np.where(np.arange(n_drift) % 2 == 0, 1.0, -1.0)
        self.drifting = self.s != 0

    def label_delta(self, X, delta):
        g0 = X @ self.w0 - 0.5 * self.w0.sum()
        h = X @ self.s - 0.5 * self.s.sum()
        return (g0 + np.asarray(delta) * h >= 0).astype(np.int64)


class RiverSEAStream(Stream):
    """River ``synth.SEA`` (Street & Kim 2001): four concepts, thresholds 8/9/7/9.5.

    Features rescaled from [0, 10] to [0, 1]. Class convention matches River/MOA
    (class 1 iff ``x1 + x2 > θ``), opposite to ``SEAStream``.
    """
    name, d = "SEA", 3
    feature_names = ["x1", "x2", "x3"]
    drifting = np.array([True, True, False])
    THETAS = (8.0, 9.0, 7.0, 9.5)

    def __init__(self, n_total: int, seed: int = 0, noise: float = 0.10):
        super().__init__(DriftSchedule("original", 0.0, n_total))
        self.seed, self.noise = seed, noise
        self.block = n_total // len(self.THETAS)

    @property
    def change_points(self) -> tuple:
        return tuple(self.block * k for k in range(1, len(self.THETAS)))

    def theta(self, t) -> np.ndarray:
        k = np.minimum(np.asarray(t) // self.block, len(self.THETAS) - 1)
        return np.asarray(self.THETAS)[k] / 10.0

    def label(self, X, t) -> np.ndarray:
        return (X[:, 0] + X[:, 1] > self.theta(t)).astype(np.int64)

    def generate(self, rng=None):
        n, X, y = self.schedule.n_total, [], []
        for k in range(len(self.THETAS)):
            size = self.block if k < len(self.THETAS) - 1 else n - k * self.block
            for x, c in synth.SEA(variant=k, noise=self.noise, seed=4 * self.seed + k).take(size):
                X.append([x[0], x[1], x[2]])
                y.append(c)
        X = np.array(X) / 10.0
        return X, np.array(y, dtype=np.int64), self.label(X, np.arange(n))


class _RecordingHyperplane(synth.Hyperplane):
    """River Hyperplane that records weights used for each label."""

    def __iter__(self):
        self.history = []
        return super().__iter__()

    def _generate_drift(self):
        self.history.append(list(self._weights))
        super()._generate_drift()


class RiverHyperplaneStream(Stream):
    """River ``synth.Hyperplane`` (Hulten et al. 2001); ``mag_change=0.001`` (Bifet et al. 2009).

    Default River ``mag_change=0`` is no drift. Recorded ``W[t]`` enables oracle labels.
    Effective label noise is ~4% due to River/MOA's ``0.01 + U(0,1) <= p`` check.
    """
    name, d = "Hyperplane", 10
    N_DRIFT, SIGMA, MAG_CHANGE = 2, 0.1, 0.001

    def __init__(self, n_total: int, seed: int = 0, mag_change: float = MAG_CHANGE, noise: float = 0.05):
        super().__init__(DriftSchedule("original", 0.0, n_total))
        self.noise = noise
        self.feature_names = [f"x{i + 1}" for i in range(self.d)]
        self.drifting = np.arange(self.d) < self.N_DRIFT
        gen = _RecordingHyperplane(seed=seed, n_features=self.d, n_drift_features=self.N_DRIFT,
                                   mag_change=mag_change, noise_percentage=noise, sigma=self.SIGMA)
        data = list(gen.take(n_total))
        self._X = np.array([[x[i] for i in range(self.d)] for x, _ in data])
        self._y = np.array([c for _, c in data], dtype=np.int64)
        self.W = np.array(gen.history)              # (n_total, d)

    def label(self, X, t) -> np.ndarray:
        W = self.W[np.minimum(np.asarray(t), len(self.W) - 1)]
        return (np.sum(X * W, axis=-1) >= 0.5 * W.sum(-1)).astype(np.int64)

    def generate(self, rng=None):
        return self._X.copy(), self._y.copy(), self.label(self._X, np.arange(len(self._X)))


MAGNITUDE = {"sea": {"gradual": -0.40, "abrupt": -0.25},
             "hyperplane": {"gradual": 1.00, "abrupt": 0.70}}


def make_stream(name: str, drift: str, seed: int, n0: int, T: int) -> Stream:
    """Stream of length ``n0 + T``. Abrupt jump drawn uniformly from ``[n0+T/8, n0+3T/8]``."""
    name = name.lower()
    if drift == "original":
        if name == "sea":
            return RiverSEAStream(n0 + T, seed)
        if name == "hyperplane":
            return RiverHyperplaneStream(n0 + T, seed)
        raise ValueError(name)
    t_abrupt = None
    if drift == "abrupt":
        t_abrupt = n0 + int(np.random.default_rng(7000 + seed).integers(T // 8, 3 * T // 8))
    mag = MAGNITUDE[name].get(drift, 0.0)
    schedule = DriftSchedule(drift, mag, n0 + T, t_abrupt)
    if name == "sea":
        return SEAStream(schedule)
    if name == "hyperplane":
        return HyperplaneStream(schedule, seed=seed)
    raise ValueError(name)
