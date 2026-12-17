"""Experiment protocol: one run = (stream, drift, model, seed).

Warm-start ``n0`` samples (test-then-train, optional model snapshots for IDB),
generate CFs at ``t0 = n0``, then continue for ``T`` steps while tracking validity.
Lifetime time is steps until the online model first leaves the target class;
survivors are censored at ``T``.
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dice_adapter import DiceGenerator
from .models import IncrementalClassifier
from .robust import build_head
from .streams import make_stream


@dataclass(frozen=True)
class Variant:
    name: str
    head: str = "standard"       # standard | idb | consensus
    tau: float = 0.5
    horizon: float = 0.0         # IDB horizon H [steps]
    mode: str = "dir"            # IDB: dir | sym
    noise_k: float = 2.0         # IDB: σ multiplier
    kappa: float = 1.0           # consensus: std multiples
    n_cf: int = 1                # >1 → pick highest-confidence CF
    method: str = "genetic"      # DiCE: genetic | random

    def applies_to(self, model_kind: str) -> bool:
        return self.head != "consensus" or model_kind.startswith("arf")


@dataclass(frozen=True)
class RunSpec:
    stream: str
    drift: str
    model: str
    seed: int
    variants: tuple = ()
    n0: int = 3000
    T: int = 7000
    n_query: int = 30
    check_every: int = 20
    snap_every: int = 200
    n_snap: int = 10
    curve_every: int = 100
    curve_window: int = 500
    snapshot_times: tuple = ()   # absolute times for optional kept snapshots


def _drift_detections(clf: IncrementalClassifier) -> int:
    m = clf.model
    if hasattr(m, "n_drifts_detected"):
        return int(m.n_drifts_detected())
    return int(getattr(m, "n_alternate_trees", 0))


def _window_acc(pred, ref, window, every):
    hit = np.concatenate([[0], np.cumsum(pred == ref)])
    ends = np.arange(window, len(pred) + 1, every)
    return ends, (hit[ends] - hit[ends - window]) / window


def run(spec: RunSpec, keep: bool = False) -> dict:
    """Run one experiment. Returns ``cf``, ``meta``, ``curve``; with ``keep=True`` also raw arrays."""
    t_start = time.perf_counter()
    stream = make_stream(spec.stream, spec.drift, spec.seed, spec.n0, spec.T)
    X, y, y_clean = stream.generate(np.random.default_rng(spec.seed))
    n0, n_total = spec.n0, spec.n0 + spec.T
    clf = IncrementalClassifier(spec.model, stream.feature_names, seed=spec.seed)
    pred = np.zeros(n_total, dtype=np.int64)
    snaps = deque(maxlen=spec.n_snap)
    kept = {}

    for t in range(n0):
        pred[t] = clf.predict(X[t])[0]
        clf.learn_one(X[t], y[t])
        if (t + 1) % spec.snap_every == 0 and t + 1 < n0:
            snaps.append((t + 1, clf.snapshot()))
        if t + 1 in spec.snapshot_times:
            kept[t + 1] = clf.snapshot()
    t0 = n0

    rng_q = np.random.default_rng(10_000 + spec.seed)
    p_start = clf.predict(X[:n0])
    queries = {}
    for target in (1, 0):
        cand = np.flatnonzero(p_start == 1 - target)
        queries[target] = np.sort(rng_q.choice(cand, size=min(spec.n_query, len(cand)), replace=False))

    gens, rows, CF, tgt = {}, [], [], []
    for v in spec.variants:
        if not v.applies_to(spec.model):
            continue
        if v.method not in gens:
            gens[v.method] = DiceGenerator(X[:n0], y[:n0], stream.feature_names, method=v.method, seed=spec.seed)
        head = build_head(v, clf, list(snaps), t0)
        for target in (1, 0):
            s = 1.0 if target == 1 else -1.0
            idx = queries[target]
            t_dice = time.perf_counter()
            found = gens[v.method].generate(head, X[idx], target, total_cfs=v.n_cf)
            dice_sec = (time.perf_counter() - t_dice) / max(len(idx), 1)
            for qid, q, c in zip(idx, X[idx], found):
                row = dict(stream=stream.name, drift=spec.drift, model=spec.model, seed=spec.seed,
                           variant=v.name, target=target, qid=int(qid), dice_ok=len(c) > 0,
                           dice_sec=dice_sec, track=-1)
                if len(c):
                    c = np.clip(c, 0.0, 1.0)
                    x_cf = c[int(np.argmax(s * clf.logit(c)))] if len(c) > 1 else c[0]
                    diff = np.abs(x_cf - q)
                    p1 = clf.proba(x_cf[None])[0]
                    row.update(
                        valid0=bool(clf.predict(x_cf[None])[0] == target),
                        p0=float(p1 if target == 1 else 1.0 - p1),
                        head_r0=float(head.r(x_cf[None], target)[0]),
                        oracle0=bool(stream.label(x_cf[None], t0)[0] == target),
                        l1=float(diff.sum()), l2=float(np.sqrt((diff ** 2).sum())),
                        n_changed=int((diff > 1e-3).sum()),
                        drift_share=float(diff[stream.drifting].sum() / max(diff.sum(), 1e-12)),
                        track=len(CF))
                    CF.append(x_cf)
                    tgt.append(target)
                rows.append(row)

    CF = np.array(CF, dtype=float).reshape(-1, stream.d)
    tgt = np.array(tgt, dtype=np.int64)
    m = len(CF)
    first_inv, first_inv_or = np.full(m, -1), np.full(m, -1)
    if m:
        first_inv[clf.predict(CF) != tgt] = 0
        first_inv_or[stream.label(CF, t0) != tgt] = 0
    n_valid, n_checks, valid_end = np.zeros(m), 0, np.ones(m, dtype=bool)
    for t in range(t0, n_total):
        pred[t] = clf.predict(X[t])[0]
        clf.learn_one(X[t], y[t])
        step = t + 1 - t0
        if m and step % spec.check_every == 0:
            valid_end = clf.predict(CF) == tgt
            first_inv[(~valid_end) & (first_inv < 0)] = step
            n_valid += valid_end
            n_checks += 1
            oracle_ok = stream.label(CF, t) == tgt
            first_inv_or[(~oracle_ok) & (first_inv_or < 0)] = step
        if t + 1 in spec.snapshot_times:
            kept[t + 1] = clf.snapshot()

    for row in rows:
        k = row["track"]
        if k < 0:
            continue
        row.update(T_model=int(first_inv[k]) if first_inv[k] >= 0 else spec.T, event_model=bool(first_inv[k] >= 0),
                   T_oracle=int(first_inv_or[k]) if first_inv_or[k] >= 0 else spec.T,
                   event_oracle=bool(first_inv_or[k] >= 0),
                   valid_frac=float(n_valid[k] / max(n_checks, 1)), valid_end=bool(valid_end[k]))

    ends, acc_c = _window_acc(pred, y_clean, spec.curve_window, spec.curve_every)
    curve = pd.DataFrame(dict(stream=stream.name, drift=spec.drift, model=spec.model, seed=spec.seed,
                              t=ends, acc_clean=acc_c))
    meta = dict(stream=stream.name, drift=spec.drift, model=spec.model, seed=spec.seed,
                t_abrupt=stream.schedule.t_abrupt, t_changes=stream.change_points, n0=n0, T=spec.T,
                acc_start=float(np.mean(pred[:n0] == y[:n0])),
                acc_after=float(np.mean(pred[n0:] == y[n0:])),
                acc_clean_after=float(np.mean(pred[n0:] == y_clean[n0:])),
                n_drift_detections=_drift_detections(clf), run_sec=time.perf_counter() - t_start)
    out = dict(cf=pd.DataFrame(rows), meta=meta, curve=curve)
    if keep:
        out.update(stream=stream, X=X, CF=CF, targets=tgt, kept=kept, queries=queries)
    return out


def _job(spec: RunSpec):
    import warnings
    warnings.filterwarnings("ignore")
    r = run(spec)
    return r["cf"], r["meta"], r["curve"]


def run_grid(specs, workers: int = 1, verbose: bool = True):
    """Run many specs (optionally in parallel). Returns ``(cf_df, meta_df, curve_df)``."""
    specs = list(specs)
    results = [None] * len(specs)
    t_start = time.perf_counter()

    def _log(i, n_done):
        if verbose:
            s = specs[i]
            print(f"  [{n_done}/{len(specs)}] {s.stream}/{s.drift}/{s.model}/seed{s.seed} "
                  f"({time.perf_counter() - t_start:.0f}s)", flush=True)

    if workers <= 1:
        for i, s in enumerate(specs):
            results[i] = _job(s)
            _log(i, i + 1)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futures = {ex.submit(_job, s): i for i, s in enumerate(specs)}
            for n_done, f in enumerate(as_completed(futures), 1):
                results[futures[f]] = f.result()
                _log(futures[f], n_done)
    cf = pd.concat([r[0] for r in results], ignore_index=True)
    meta = pd.DataFrame([r[1] for r in results])
    curve = pd.concat([r[2] for r in results], ignore_index=True)
    return cf, meta, curve
