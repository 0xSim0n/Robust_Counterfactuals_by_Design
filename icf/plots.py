"""Figure helpers for experiment reports."""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .models import BASE_KINDS, SLOW_OF  # noqa: E402
from .streams import DRIFTS  # noqa: E402
from .survival import ok_rows, survival_curve  # noqa: E402

MODEL_LABEL = {"lr": "Regresja logistyczna", "hat": "Hoeffding Adaptive Tree", "arf": "Adaptive Random Forest",
               "lr_slow": "Regresja log. (wolna)", "ht": "Hoeffding Tree (bez adaptacji)",
               "arf_nodrift": "ARF bez detektorow dryfu"}
DRIFT_LABEL = {"gradual": "dryf ciągły", "abrupt": "dryf nagły", "none": "brak dryfu",
               "original": "oryginalny generator"}
_COLORS = {}
_PALETTE = [plt.cm.tab10(i) for i in (1, 2, 3, 4, 5, 6, 8, 9, 7)]  # blue reserved for τ variants


def color(name: str):
    """τ variants use Blues; other names cycle tab10."""
    if name not in _COLORS:
        m = re.search(r"tau=([0-9.]+)", name)
        if m:
            _COLORS[name] = plt.cm.Blues(0.4 + 0.6 * (float(m.group(1)) - 0.5) / 0.4)
        else:
            n_other = sum(1 for k in _COLORS if not re.search(r"tau=", k))
            _COLORS[name] = _PALETTE[n_other % len(_PALETTE)]
    return _COLORS[name]


def savefig(fig, path: str):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _streams(df):
    return [s for s in ("SEA", "Hyperplane") if s in set(df.stream)]


def plot_accuracy(curve, meta, path: str):
    """Sliding-window accuracy vs oracle concept over time."""
    streams = _streams(curve)
    drifts = [d for d in DRIFTS if d in set(curve.drift)]
    fig, axes = plt.subplots(len(streams), len(drifts), figsize=(5 * len(drifts), 3.6 * len(streams)), squeeze=False)
    for r, s in enumerate(streams):
        for c, d in enumerate(drifts):
            ax = axes[r, c]
            sub = curve[(curve.stream == s) & (curve.drift == d)]
            for base in BASE_KINDS:
                for kind, ls in ((base, "-"), (SLOW_OF[base], "--")):
                    g = sub[sub.model == kind].groupby("t").acc_clean.mean()
                    if len(g):
                        ax.plot(g.index, g.values, ls, color=color(base), lw=1.6, label=MODEL_LABEL[kind])
            m = meta[(meta.stream == s) & (meta.drift == d)]
            ax.axvline(m.n0.iloc[0], color="k", ls=":", lw=1)
            tc = np.array(m.t_changes.tolist())
            for lo, hi in zip(tc.min(0), tc.max(0)):
                if lo == hi:
                    ax.axvline(lo, color="tab:red", ls="--", lw=1)
                else:
                    ax.axvspan(lo, hi + 1, color="tab:red", alpha=0.12)
            ax.set_title(f"{s}: {DRIFT_LABEL[d]}")
            ax.set_xlabel("krok strumienia t")
            ax.set_ylabel("dokładność wzgl. konceptu (okno 500)")
            ax.set_ylim(0.6, 1.0)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    savefig(fig, path)


def plot_survival(cf, T: int, variants, drift: str, path: str, models=BASE_KINDS, title_extra=""):
    """``S(t)``: fraction of CFs still valid under the online model after ``t`` steps."""
    streams = _streams(cf)
    grid = np.linspace(0, T, 161)
    fig, axes = plt.subplots(len(streams), len(models), figsize=(5 * len(models), 3.8 * len(streams)), squeeze=False)
    ok = ok_rows(cf[cf.drift == drift])
    for r, s in enumerate(streams):
        for c, mdl in enumerate(models):
            ax = axes[r, c]
            sub = ok[(ok.stream == s) & (ok.model == mdl)]
            for v in variants:
                g = sub[sub.variant == v]
                if len(g):
                    ax.plot(grid, survival_curve(g.T_model, g.event_model, grid), color=color(v), lw=1.8, label=v)
            ax.set_title(f"{s} / {MODEL_LABEL[mdl]}: {DRIFT_LABEL[drift]}{title_extra}", fontsize=9)
            ax.set_xlabel("kroki od wygenerowania kontrfaktyka")
            ax.set_ylabel("odsetek wciąż ważnych")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=7, loc="upper right")
    savefig(fig, path)


def plot_pareto(summary, variants, drift: str, path: str, models=BASE_KINDS, frontier=()):
    """RMST/T vs mean L1 cost; ``frontier`` variants form the uniform-τ reference curve."""
    streams = _streams(summary)
    fig, axes = plt.subplots(len(streams), len(models), figsize=(5 * len(models), 3.8 * len(streams)), squeeze=False)
    sm = summary[summary.drift == drift]
    for r, s in enumerate(streams):
        for c, mdl in enumerate(models):
            ax = axes[r, c]
            sub = sm[(sm.stream == s) & (sm.model == mdl)]
            f = sub[sub.variant.isin(frontier)].dropna(subset=["L1", "RMST"]).sort_values("L1")
            if len(f) > 1:
                ax.plot(f.L1, f.RMST, "-", color="0.6", lw=1.2, zorder=1, label="jednolity margines (tau)")
            for v in variants:
                g = sub[sub.variant == v]
                if len(g) and not np.isnan(g.RMST.iloc[0]):
                    mk = "s" if v in frontier else "o"
                    ax.errorbar(g.L1, g.RMST, yerr=g.RMST_ci.fillna(0), fmt=mk, color=color(v), ms=6, capsize=3,
                                label=v, zorder=2)
            ax.set_title(f"{s} / {MODEL_LABEL[mdl]}: {DRIFT_LABEL[drift]}", fontsize=9)
            ax.set_xlabel("odległość L1 od zapytania (koszt)")
            ax.set_ylabel("RMST / T (przeżywalność)")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=7, loc="lower right")
    savefig(fig, path)
