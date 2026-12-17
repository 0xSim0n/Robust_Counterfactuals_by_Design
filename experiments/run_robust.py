"""Classifier-head variants (τ, IDB, consensus) vs baseline DiCE → ``results/robust/``.

Also runs slower ablation models with standard DiCE.
Usage: ``python experiments/run_robust.py [--quick] [--workers N]``
"""
from __future__ import annotations

import os

import common  # noqa: F401
from common import N0, T, parse_run_args, results_dir

import matplotlib.pyplot as plt
import pandas as pd

from icf.models import BASE_KINDS, SLOW_OF
from icf.plots import DRIFT_LABEL, MODEL_LABEL, color, plot_pareto, plot_survival, savefig
from icf.protocol import RunSpec, Variant, run_grid
from icf.streams import DRIFTS, STREAMS
from icf.survival import frontier_gain, paired_tests, summarize, to_markdown

OUT = results_dir("robust")
BASELINE = "Standard tau=0.5"
FRONTIER = [BASELINE] + [f"Standard tau={t}" for t in (0.55, 0.6, 0.7, 0.8, 0.9)]
VARIANTS = tuple(Variant(n, tau=float(n.split("=")[1])) for n in FRONTIER) + (
    Variant("IDB szum (H=0)", head="idb", horizon=0),
    Variant("IDB-dir H=2000", head="idb", horizon=2000),
    Variant("IDB-dir H=5000", head="idb", horizon=5000),
    Variant("IDB-sym H=2000", head="idb", horizon=2000, mode="sym"),
    Variant("Konsensus k=1", head="consensus", kappa=1.0),
    Variant("Konsensus k=2", head="consensus", kappa=2.0),
)
NAMES = [v.name for v in VARIANTS]
SHOW = ["stream", "drift", "model", "variant", "success", "L1", "p0", "RMST", "RMST_ci", "S@1000", "S_end",
        "median", "oracle0", "acc"]


def plot_ablation(summary: pd.DataFrame, path: str):
    """Accuracy vs CF RMST for base models and their slower twins."""
    streams = [s for s in ("SEA", "Hyperplane") if s in set(summary.stream)]
    drifts = [d for d in DRIFTS if d in set(summary.drift)]
    fig, axes = plt.subplots(len(streams), len(drifts), figsize=(5 * len(drifts), 3.8 * len(streams)), squeeze=False)
    base = summary[summary.variant == BASELINE]
    for r, s in enumerate(streams):
        for c, d in enumerate(drifts):
            ax = axes[r, c]
            sub = base[(base.stream == s) & (base.drift == d)].set_index("model")
            for fam in BASE_KINDS:
                slow = SLOW_OF[fam]
                if fam not in sub.index or slow not in sub.index:
                    continue
                a, b = sub.loc[fam], sub.loc[slow]
                ax.annotate("", xy=(b.acc, b.RMST), xytext=(a.acc, a.RMST),
                            arrowprops=dict(arrowstyle="->", color=color(fam), lw=1.5))
                ax.scatter([a.acc], [a.RMST], color=color(fam), s=50, label=MODEL_LABEL[fam])
                ax.scatter([b.acc], [b.RMST], color=color(fam), s=50, marker="x", label=MODEL_LABEL[slow])
            ax.set_title(f"{s}: {DRIFT_LABEL[d]}", fontsize=9)
            ax.set_xlabel("dokładność modelu po t0 (wzgl. konceptu)")
            ax.set_ylabel("RMST / T kontrfaktów DiCE (tau=0.5)")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    savefig(fig, path)


def main(quick: bool, workers: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    seeds, n_query = ([0], 15) if quick else ([0, 1, 2, 3, 4], 30)
    specs = [RunSpec(s, d, m, seed, variants=VARIANTS, n0=N0, T=T, n_query=n_query)
             for s in STREAMS for d in DRIFTS for m in BASE_KINDS for seed in seeds]
    specs += [RunSpec(s, d, SLOW_OF[m], seed, variants=(VARIANTS[0],), n0=N0, T=T, n_query=n_query)
              for s in STREAMS for d in DRIFTS for m in BASE_KINDS for seed in seeds]
    cf, meta, _ = run_grid(specs, workers)
    cf.to_csv(f"{out_dir}/cf.csv", index=False)
    meta.to_csv(f"{out_dir}/meta.csv", index=False)

    summary = summarize(cf, meta, T)
    summary.to_csv(f"{out_dir}/summary.csv", index=False)
    main_sum = summary[summary.model.isin(BASE_KINDS)]
    to_markdown(main_sum[SHOW], f"{out_dir}/summary.md")
    gain = frontier_gain(main_sum, FRONTIER)
    gain.to_csv(f"{out_dir}/frontier_gain.csv", index=False)
    to_markdown(gain, f"{out_dir}/frontier_gain.md")
    tests = paired_tests(cf[cf.model.isin(BASE_KINDS)], BASELINE)
    tests.to_csv(f"{out_dir}/tests_vs_baseline.csv", index=False)
    to_markdown(tests, f"{out_dir}/tests_vs_baseline.md", digits=4)
    ablation = summary[summary.variant == BASELINE][["stream", "drift", "model", "acc", "RMST", "S@1000", "L1"]]
    ablation.to_csv(f"{out_dir}/ablation.csv", index=False)
    to_markdown(ablation, f"{out_dir}/ablation.md")

    for d in DRIFTS:
        plot_survival(cf, T, [BASELINE, "Standard tau=0.7", "IDB szum (H=0)", "IDB-dir H=2000", "IDB-dir H=5000",
                              "IDB-sym H=2000", "Konsensus k=2"], d, f"{out_dir}/fig_robust_survival_{d}.png")
        plot_pareto(main_sum, NAMES, d, f"{out_dir}/fig_pareto_{d}.png", frontier=FRONTIER)
    plot_ablation(summary, f"{out_dir}/fig_ablation.png")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(main_sum[SHOW].round(3).to_string(index=False))
    print(gain.round(3).to_string(index=False))
    print(ablation.round(3).to_string(index=False))
    print(f"\nWyniki zapisane w {out_dir}")


if __name__ == "__main__":
    args = parse_run_args()
    out = results_dir("robust_quick" if args.quick else "robust")
    main(args.quick, args.workers, str(out))
