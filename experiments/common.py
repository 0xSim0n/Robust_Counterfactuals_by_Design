"""Shared experiment CLI defaults and result paths.

Adds the repo root to ``sys.path`` so ``python experiments/run_*.py`` works
without an editable install.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

N0 = 3000
T = 7000


def results_dir(*parts: str) -> Path:
    return ROOT.joinpath("results", *parts)


def parse_run_args(description: str | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--quick", action="store_true",
                    help="1 seed, fewer queries; write to results/<name>_quick/")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="parallel worker processes")
    return ap.parse_args()
