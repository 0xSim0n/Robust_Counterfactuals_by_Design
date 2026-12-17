"""Correctness tests: ``python tests/test_icf.py`` or ``pytest``."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
from river.datasets import synth

from icf.dice_adapter import DiceGenerator
from icf.models import IncrementalClassifier
from icf.protocol import RunSpec, Variant, run
from icf.robust import ConsensusHead, IDBHead, StandardHead
from icf.streams import RiverHyperplaneStream, make_stream
from icf.survival import median_survival, survival_curve


def _trained(kind, drift="none", n=2000, seed=0):
    st = make_stream("sea", drift, seed, n0=n, T=1000)
    X, y, _ = st.generate(np.random.default_rng(seed))
    clf = IncrementalClassifier(kind, st.feature_names, seed=seed)
    for x, t in zip(X[:n], y[:n]):
        clf.learn_one(x, t)
    return st, clf, X, y


def test_streams():
    st = make_stream("sea", "gradual", 0, n0=2000, T=8000)
    x = np.array([[0.45, 0.45, 0.3]])
    assert st.label(x, 0)[0] == 1 and st.label(x, 9999)[0] == 0
    ab = make_stream("sea", "abrupt", 0, n0=2000, T=8000)
    assert 3000 <= ab.schedule.t_abrupt < 5000
    assert ab.disagreement(0, ab.schedule.t_abrupt - 1) == 0.0 and ab.disagreement(0, ab.schedule.t_abrupt) > 0.1
    assert make_stream("sea", "none", 0, 2000, 8000).disagreement(0, 9999) == 0.0
    hp = make_stream("hyperplane", "gradual", 0, 2000, 8000)
    assert 0.03 < hp.disagreement(0, 9999) < 0.3


def test_river_streams():
    sea = make_stream("sea", "original", 0, n0=3000, T=7000)
    X, y, y_clean = sea.generate(None)
    ref = [[v / 10 for v in x.values()] for x, _ in synth.SEA(variant=0, noise=0.1, seed=0).take(5)]
    assert X.shape == (10000, 3) and np.allclose(X[:5], ref)
    assert sea.change_points == (2500, 5000, 7500)
    assert np.allclose(sea.theta([0, 2500, 5000, 7500, 9999]), [0.8, 0.9, 0.7, 0.95, 0.95])
    assert 0.08 < np.mean(y != y_clean) < 0.12
    assert sea.disagreement(0, 2499) == 0.0 and sea.disagreement(2499, 2500) > 0.05

    hp = make_stream("hyperplane", "original", 0, n0=3000, T=7000)
    steps = np.diff(hp.W, axis=0)
    assert np.allclose(np.abs(steps[:, :2]), 0.001) and np.all(steps[:, 2:] == 0)
    X, y, y_clean = hp.generate(None)
    assert 0.03 < np.mean(y != y_clean) < 0.05  # River/MOA effective noise ≈ 4%
    assert hp.disagreement(3000, 9999) > 0.02
    X, y, y_clean = RiverHyperplaneStream(10000, seed=0, noise=0.0).generate(None)
    assert np.array_equal(y, y_clean)


def test_models_and_fast_path():
    st, clf, X, _ = _trained("lr")
    Xt = np.random.default_rng(1).uniform(0, 1, (3000, 3))
    assert (clf.predict(Xt) == st.label(Xt, 0)).mean() > 0.93
    slow = [clf.model.predict_proba_one(clf._x(r))[True] for r in Xt[:20]]
    assert np.allclose(clf.proba(Xt[:20]), slow)
    _, hat, _, _ = _trained("hat")
    assert (hat.predict(Xt) == st.label(Xt, 0)).mean() > 0.9


def test_heads():
    st, arf, X, _ = _trained("arf")
    Xt = X[:200]
    for target in (0, 1):
        assert np.allclose(ConsensusHead(arf, kappa=0.0).r(Xt, target), StandardHead(arf).r(Xt, target), atol=1e-6)
        assert np.all(ConsensusHead(arf, kappa=1.0).r(Xt, target) <= StandardHead(arf).r(Xt, target) + 1e-9)
    _, lr, _, _ = _trained("lr")
    snaps = []
    for t in (1000, 1500):
        m = lr.snapshot()
        m.model.intercept += 0.002 * (2000 - t)
        snaps.append((t, m))
    head = IDBHead(lr, snaps, 2000, horizon=500, mode="dir")
    z, v, sigma = head.forecast(Xt)
    inside = np.abs(z) < 6
    assert np.allclose(v[inside], -0.002, atol=1e-6) and np.allclose(sigma[inside], 0.0, atol=1e-6)
    r1 = head.r(Xt, 1)
    assert np.allclose(r1[inside], (z - 1.0)[inside])
    assert np.allclose(head.r(Xt, 0)[inside], -z[inside])
    assert np.all(IDBHead(lr, snaps, 2000, 500, "sym").r(Xt, 0)[inside] <= -z[inside] - 1.0 + 1e-9)
    noisy = snaps + [(1750, lr.snapshot())]
    noisy[-1][1].model.intercept += 0.3
    h0 = IDBHead(lr, noisy, 2000, horizon=0, noise_k=0.0)
    h2 = IDBHead(lr, noisy, 2000, horizon=0, noise_k=2.0)
    _, _, sigma = h2.forecast(Xt)
    assert np.all(sigma[inside] > 0.05)
    assert np.allclose(h2.r(Xt, 1)[inside], h0.r(Xt, 1)[inside] - 2 * sigma[inside])


def test_dice_generates_valid_cf():
    st, lr, X, y = _trained("lr")
    gen = DiceGenerator(X[:2000], y[:2000], st.feature_names, seed=0)
    src = np.flatnonzero(lr.predict(X[:2000]) == 0)[:4]
    for tau in (0.5, 0.9):
        cfs = gen.generate(StandardHead(lr, tau), X[src], target=1)
        found = [c[0] for c in cfs if len(c)]
        assert len(found) >= 3
        assert np.all(lr.proba(np.array(found)) >= tau - 1e-3)


def test_survival_functions():
    T_obs = np.array([100, 200, 300, 1000, 1000])
    event = np.array([True, True, True, False, False])
    assert np.allclose(survival_curve(T_obs, event, [0, 150, 250, 1000]), [1.0, 0.8, 0.6, 0.4])
    assert median_survival(T_obs, event) == 300
    assert np.isnan(median_survival(T_obs, ~event))


def test_protocol_smoke():
    spec = RunSpec("sea", "gradual", "lr", 0, variants=(Variant("std"), Variant("idb", "idb", horizon=300)),
                   n0=600, T=400, n_query=3, snap_every=50, n_snap=4)
    out = run(spec)
    cf = out["cf"]
    assert len(cf) == 2 * 2 * 3
    ok = cf[cf.dice_ok & cf.valid0.fillna(False).astype(bool)]
    assert len(ok) > 0 and ok.T_model.between(0, 400).all()
    assert 0.5 < out["meta"]["acc_clean_after"] <= 1.0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK", k)
