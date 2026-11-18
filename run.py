"""Run ZOAF on one benchmark.

    python run.py --bench opamp --seed 0
    python run.py --bench dfcfc2_pd --seed 3 --out results

Writes results/<bench>/s<seed>.json: per-simulation objective and feasibility,
first-feasible index, and the best feasible design with all its metrics.
"""
import argparse
import json
import os
import time

import numpy as np

from benchmarks import NAMES, get_problem
from zoaf import minimize

BUDGET = {"opamp": 1000, "cmota": 2000}          # 3000 for the other benchmarks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=NAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    P = get_problem(a.bench)
    budget = a.budget or BUDGET.get(a.bench, 3000)
    t0 = time.time()
    res = minimize(P.evaluate, P.d, budget, seed=a.seed)
    H = res.history
    feas = [e.feasible for e in H]
    first = next((i + 1 for i, f in enumerate(feas) if f), None)
    best = res.best if res.best is not None and res.best.feasible else None
    out = dict(bench=a.bench, d=P.d, seed=a.seed, budget=budget, wall_s=time.time() - t0,
               first_feasible=first,
               best_objective=None if best is None else best.objective,
               best_design=None if best is None else P.to_phys(res.x),
               best_metrics=None if best is None else best.metrics,
               objective=[e.objective if np.isfinite(e.objective) else None for e in H],
               feasible=feas)
    os.makedirs(os.path.join(a.out, a.bench), exist_ok=True)
    path = os.path.join(a.out, a.bench, f"s{a.seed:03d}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    msg = "no feasible design" if best is None else f"best {P.objective_metric} = {best.objective:.4g}"
    print(f"{a.bench} seed {a.seed}: {msg}; first feasible at sim {first}; {len(H)} sims -> {path}")


if __name__ == "__main__":
    main()
