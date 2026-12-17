"""Baseline DiCE CF survival on incremental classifiers → ``results/dice/``.

Variants: τ ∈ {0.5, 0.7, 0.9}, best-of-5, random method.
Usage: ``python experiments/run_dice.py [--quick] [--workers N]``
"""
from __future__ import annotations

import os

import common  # noqa: F401
from common import N0, T, parse_run_args, results_dir

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from icf.models import BASE_KINDS
from icf.plots import plot_survival, savefig
from icf.protocol import RunSpec, Variant, run, run_grid
from icf.streams import DRIFTS, STREAMS
from icf.survival import ok_rows, summarize, to_markdown

OUT = results_dir("dice")
VARIANTS = (
    Variant("DiCE tau=0.5"),
    Variant("DiCE tau=0.7", tau=0.7),
    Variant("DiCE tau=0.9", tau=0.9),
    Variant("DiCE best-of-5", n_cf=5),
    Variant("DiCE random", method="random"),
)
NAMES = [v.name for v in VARIANTS]
SHOW = ["stream", "drift", "model", "variant", "success", "L1", "p0", "RMST", "S@1000", "S_end", "median",
        "oracle0", "acc"]


def determinants(cf: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of lifetime with ``p0``, ``l1``, ``drift_share`` at generation."""
    rows = []
    for key, g in ok_rows(cf).groupby(["stream", "drift", "model"], sort=False):
        d = dict(zip(["stream", "drift", "model"], key), n=len(g))
        for col in ("p0", "l1", "drift_share"):
            d[f"rho_{col}"] = g.T_model.corr(g[col], method="spearman")
        rows.append(d)
    return pd.DataFrame(rows)


def sea_example(out_dir: str, seed: int = 0):
    """Illustrative SEA / gradual / LR panel: CFs vs moving decision boundary."""
    times = (N0, N0 + 2000, N0 + 4500, N0 + T)
    spec = RunSpec("sea", "gradual", "lr", seed, variants=(VARIANTS[0],), n0=N0, T=T, n_query=12,
                   snapshot_times=times)
    out = run(spec, keep=True)
    cf, X, CF, st = out["cf"], out["X"], out["CF"], out["stream"]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    g = np.linspace(0, 1, 200)
    G1, G2 = np.meshgrid(g, g)
    grid = np.column_stack([G1.ravel(), G2.ravel(), np.full(G1.size, 0.5)])
    for t, c in zip(times, plt.cm.Greys(np.linspace(0.45, 1.0, len(times)))):
        P = out["kept"][t].proba(grid).reshape(G1.shape)
        ax.contour(G1, G2, P, levels=[0.5], colors=[c], linewidths=1.8)
        ax.plot([], [], color=c, lw=1.8, label=f"granica modelu, t0+{t - N0}")
    for t, ls in ((N0, "--"), (N0 + T, ":")):
        th = st.theta(t)
        ax.plot(g, th - g, color="tab:red", ls=ls, lw=1.2, label=f"prawdziwa granica, t0+{t - N0}")
    ok = cf[cf.track >= 0]
    sc = None
    for _, r in ok.iterrows():
        q, c = X[r.qid], CF[r.track]
        ax.annotate("", xy=c[:2], xytext=q[:2], arrowprops=dict(arrowstyle="->", color="0.6", lw=0.8))
        ax.scatter(*q[:2], s=22, color="tab:orange" if r.target == 1 else "tab:blue", zorder=3)
        sc = ax.scatter(*c[:2], s=90, marker="*", c=[min(r.T_model, T)], cmap="viridis", vmin=0, vmax=T,
                        edgecolor="k", linewidth=0.4, zorder=4)
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="czas życia kontrfaktu [kroki]")
    ax.scatter([], [], s=22, color="tab:orange", label="zapytanie (cel: klasa 1)")
    ax.scatter([], [], s=22, color="tab:blue", label="zapytanie (cel: klasa 0)")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("x1"), ax.set_ylabel("x2 (x3 = 0.5)")
    ax.set_title("SEA, dryf ciągły, regresja logistyczna:\nkontrfakty DiCE (tau=0.5) i przesuwająca się granica")
    ax.legend(fontsize=7, loc="upper right")
    savefig(fig, f"{out_dir}/fig_sea_example.png")


def main(quick: bool, workers: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    seeds, n_query = ([0], 15) if quick else ([0, 1, 2, 3, 4], 30)
    specs = [RunSpec(s, d, m, seed, variants=VARIANTS, n0=N0, T=T, n_query=n_query)
             for s in STREAMS for d in DRIFTS for m in BASE_KINDS for seed in seeds]
    cf, meta, _ = run_grid(specs, workers)
    cf.to_csv(f"{out_dir}/cf.csv", index=False)
    meta.to_csv(f"{out_dir}/meta.csv", index=False)

    table = summarize(cf, meta, T)
    table.to_csv(f"{out_dir}/summary.csv", index=False)
    to_markdown(table[SHOW], f"{out_dir}/summary.md")
    by_target = summarize(cf, meta, T, by=["stream", "drift", "model", "variant", "target"])
    by_target.to_csv(f"{out_dir}/summary_by_target.csv", index=False)
    to_markdown(by_target[SHOW[:4] + ["target"] + SHOW[4:-1]], f"{out_dir}/summary_by_target.md")
    det = determinants(cf)
    det.to_csv(f"{out_dir}/determinants.csv", index=False)
    to_markdown(det, f"{out_dir}/determinants.md")

    for d in DRIFTS:
        plot_survival(cf, T, NAMES, d, f"{out_dir}/fig_dice_survival_{d}.png")
    sea_example(out_dir)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table[SHOW].round(3).to_string(index=False))
    print(det.round(2).to_string(index=False))
    print(f"\nWyniki zapisane w {out_dir}")


if __name__ == "__main__":
    args = parse_run_args()
    out = results_dir("dice_quick" if args.quick else "dice")
    main(args.quick, args.workers, str(out))
