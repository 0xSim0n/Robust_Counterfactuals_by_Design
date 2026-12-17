"""Online model accuracy on drifting streams → ``results/models/``.

Usage: ``python experiments/run_models.py [--quick] [--workers N]``
"""
from __future__ import annotations

import os

import common  # noqa: F401
from common import N0, T, parse_run_args, results_dir

import numpy as np
import pandas as pd

from icf.models import KINDS
from icf.plots import plot_accuracy
from icf.protocol import RunSpec, run_grid
from icf.streams import DRIFTS, STREAMS, make_stream
from icf.survival import to_markdown

OUT = results_dir("models")


def drift_size_table(step: int = 100) -> pd.DataFrame:
    """Max oracle-label disagreement vs start of warm-up and vs ``t0``."""
    def biggest(st, a, b):
        return max(st.disagreement(a, t) for t in np.unique(np.r_[np.arange(a, b, step), b - 1]))

    rows = []
    for s in STREAMS:
        for d in DRIFTS:
            st = make_stream(s, d, 0, N0, T)
            rows.append(dict(stream=st.name, drift=d, changed_in_start_set=biggest(st, 0, N0),
                             changed_after_t0=biggest(st, N0, N0 + T)))
    return pd.DataFrame(rows)


def main(quick: bool, workers: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    seeds = [0] if quick else [0, 1, 2, 3, 4]
    specs = [RunSpec(s, d, m, seed, n0=N0, T=T) for s in STREAMS for d in DRIFTS for m in KINDS for seed in seeds]
    _, meta, curve = run_grid(specs, workers)
    meta.to_csv(f"{out_dir}/meta.csv", index=False)
    curve.to_csv(f"{out_dir}/accuracy_curves.csv", index=False)

    table = (meta.groupby(["stream", "drift", "model"], sort=False)
             .agg(acc_start=("acc_start", "mean"), acc_after=("acc_after", "mean"),
                  acc_clean_after=("acc_clean_after", "mean"),
                  n_drift_detections=("n_drift_detections", "mean"))
             .reset_index())
    table.to_csv(f"{out_dir}/accuracy_summary.csv", index=False)
    to_markdown(table, f"{out_dir}/accuracy_summary.md")
    sizes = drift_size_table()
    sizes.to_csv(f"{out_dir}/drift_size.csv", index=False)
    to_markdown(sizes, f"{out_dir}/drift_size.md")
    plot_accuracy(curve, meta, f"{out_dir}/fig_accuracy.png")

    pd.set_option("display.width", 200)
    print(sizes.round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))
    print(f"\nWyniki zapisane w {out_dir}")


if __name__ == "__main__":
    args = parse_run_args()
    out = results_dir("models_quick" if args.quick else "models")
    main(args.quick, args.workers, str(out))
