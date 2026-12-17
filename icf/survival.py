"""Survival summaries for CFs observed on a common window ``[t0, t0+T]``.

Administrative censoring only at ``T``, so ``S(t)`` is the empirical survivor fraction
and RMST is ``mean(min(lifetime, T)) / T``. Metrics use CFs valid at ``t0`` only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

HORIZONS = (500, 1000, 2000)
KEYS = ["stream", "drift", "model", "variant"]
FLAGS = ("valid0", "oracle0", "event_model", "event_oracle", "valid_end")


def ok_rows(cf: pd.DataFrame) -> pd.DataFrame:
    """CFs found by DiCE and valid at ``t0``; coerce nullable flag columns to bool."""
    ok = cf[cf.dice_ok.astype(bool) & cf.valid0.fillna(False).astype(bool)].copy()
    for col in FLAGS:
        if col in ok:
            ok[col] = ok[col].astype(bool)
    return ok


def survival_curve(T_obs, event, grid) -> np.ndarray:
    T_obs, event = np.asarray(T_obs), np.asarray(event, dtype=bool)
    if len(T_obs) == 0:
        return np.full(len(grid), np.nan)
    return np.array([np.mean(~(event & (T_obs <= g))) for g in grid])


def median_survival(T_obs, event) -> float:
    """Smallest ``t`` with ``S(t) <= 0.5``; NaN if more than half are censored."""
    dead = np.sort(np.asarray(T_obs)[np.asarray(event, dtype=bool)])
    k = int(np.ceil(0.5 * len(T_obs)))
    return float(dead[k - 1]) if 0 < k <= len(dead) else np.nan


def _ci_halfwidth(values) -> float:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def summarize(cf: pd.DataFrame, meta: pd.DataFrame, T: int, by=KEYS) -> pd.DataFrame:
    by = list(by)
    rows = []
    for key, g in cf.groupby(by, sort=False):
        ok = ok_rows(g)
        d = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        d.update(n=len(g), success=len(ok) / max(len(g), 1))
        if len(ok):
            per_seed = ok.groupby("seed").T_model.mean() / T
            d.update(RMST=ok.T_model.mean() / T, RMST_ci=_ci_halfwidth(per_seed),
                     **{f"S@{h}": float(np.mean(~(ok.event_model & (ok.T_model <= h)))) for h in HORIZONS},
                     S_end=float(np.mean(~ok.event_model)),
                     median=median_survival(ok.T_model, ok.event_model),
                     valid_frac=ok.valid_frac.mean(), p0=ok.p0.mean(),
                     L1=ok.l1.mean(), n_changed=ok.n_changed.mean(),
                     oracle0=ok.oracle0.mean(), RMST_oracle=ok.T_oracle.mean() / T)
        rows.append(d)
    out = pd.DataFrame(rows)
    acc_keys = [k for k in by if k in meta.columns]
    acc = meta.groupby(acc_keys, sort=False).acc_clean_after.mean().rename("acc").reset_index()
    return out.merge(acc, on=acc_keys, how="left")


def paired_tests(cf: pd.DataFrame, baseline: str, by=("stream", "drift", "model")) -> pd.DataFrame:
    """Paired Wilcoxon test of censored lifetimes vs ``baseline`` (matched on query)."""
    by = list(by)
    ok = ok_rows(cf)
    pair_key = ["seed", "target", "qid"]
    rows = []
    for key, g in ok.groupby(by, sort=False):
        base = g[g.variant == baseline].set_index(pair_key).T_model
        for v, gv in g[g.variant != baseline].groupby("variant", sort=False):
            joined = pd.concat([gv.set_index(pair_key).T_model.rename("v"), base.rename("b")], axis=1, join="inner")
            diff = (joined.v - joined.b).to_numpy(dtype=float)
            if len(diff) == 0:
                continue
            p = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(diff).pvalue)
            rows.append(dict(zip(by, key), variant=v, baseline=baseline, n_pairs=len(diff),
                             mean_gain=float(diff.mean()), median_gain=float(np.median(diff)),
                             share_better=float(np.mean(diff > 0)), share_worse=float(np.mean(diff < 0)), p_value=p))
    return pd.DataFrame(rows)


def frontier_gain(summary: pd.DataFrame, frontier, by=("stream", "drift", "model")) -> pd.DataFrame:
    """RMST of a variant minus τ-frontier RMST at the same L1 (linear interpolation)."""
    by = list(by)
    rows = []
    for key, g in summary.groupby(by, sort=False):
        f = g[g.variant.isin(frontier)].dropna(subset=["L1", "RMST"]).sort_values("L1")
        if len(f) < 2:
            continue
        for _, r in g[~g.variant.isin(frontier)].dropna(subset=["L1", "RMST"]).iterrows():
            ref = float(np.interp(r.L1, f.L1, f.RMST))
            rows.append(dict(zip(by, key), variant=r.variant, L1=r.L1, RMST=r.RMST, RMST_frontier=ref,
                             gain=r.RMST - ref, in_range=bool(f.L1.min() <= r.L1 <= f.L1.max())))
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, path: str, digits: int = 3):
    with open(path, "w", encoding="utf-8") as f:
        f.write(df.round(digits).to_markdown(index=False))
