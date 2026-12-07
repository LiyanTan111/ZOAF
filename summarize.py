"""Summarize the runs written by run.py (Tables III-V of the paper).

    python summarize.py                # every benchmark found under results/
    python summarize.py --out results

For each benchmark: successful runs (a feasible design was found), mean number of
simulations to the first feasible design, and final objective (mean and std), both
over the successful runs.
"""
import argparse
import glob
import json
import os

import numpy as np

from benchmarks import NAMES

METRIC_SPEC = {
    "lna": (None, "mW"),
    "lna2": (None, "mW"),
    "tcfc_ugbw": ("ugbw_mhz", "MHz"),
    "lna2_area": (None, "mm^2"),
    "dfcfc2_pd_fom": ("fom_s", "MHz*pF/mW"),
}


def _extract_objective(run: dict, bench: str) -> float:
    metric_key, _ = METRIC_SPEC.get(bench, (None, "uW"))
    if metric_key is None:
        return float(run["best_objective"])
    return float(run["best_metrics"][metric_key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    print(f"{'bench':<14} {'runs':>4} {'succ':>4} {'sims':>7}   objective (mean +- std)")
    for b in NAMES:
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, b, "s*.json")))]
        if not runs:
            continue
        ok = [r for r in runs if r["first_feasible"] is not None]
        sims = f"{np.mean([r['first_feasible'] for r in ok]):7.0f}" if ok else f"{'-':>7}"
        vals = np.array([_extract_objective(r, b) for r in ok])
        _, unit = METRIC_SPEC.get(b, (None, "uW"))
        obj_str = f"{vals.mean():.4g} +- {vals.std():.2g} {unit}" if ok else "-"
        print(f"{b:<14} {len(runs):>4} {len(ok):>4} {sims}   {obj_str}")


if __name__ == "__main__":
    main()
