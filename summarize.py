"""Summarize the runs written by run.py (Tables II and III of the paper).

    python summarize.py                # every benchmark found under results/
    python summarize.py --out results

For each benchmark: successful runs (a feasible design was found), mean number of
simulations to the first feasible design, and final power (mean and std), both over
the successful runs.
"""
import argparse
import glob
import json
import os

import numpy as np

from benchmarks import NAMES

UNIT = {"lna": "mW", "lna2": "mW"}          # uW for the other benchmarks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    print(f"{'bench':<10} {'runs':>4} {'succ':>4} {'sims':>7}   power (mean +- std)")
    for b in NAMES:
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, b, "s*.json")))]
        if not runs:
            continue
        ok = [r for r in runs if r["first_feasible"] is not None]
        sims = f"{np.mean([r['first_feasible'] for r in ok]):7.0f}" if ok else f"{'-':>7}"
        p = np.array([r["best_objective"] for r in ok])
        power = f"{p.mean():.4g} +- {p.std():.2g} {UNIT.get(b, 'uW')}" if ok else "-"
        print(f"{b:<10} {len(runs):>4} {len(ok):>4} {sims}   {power}")


if __name__ == "__main__":
    main()
