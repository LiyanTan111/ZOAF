#!/usr/bin/env python3
"""
Quickstart: maximise DC gain on the 10-parameter amplifier with ZOAF.
Should finish in well under a minute on a workstation with ngspice installed.

Run from the repo root:
    PYTHONPATH=. python examples/quickstart_10param.py
"""
import numpy as np

from circuits.circuit_10param.multi_stage_amplifier_simulation import (
    simulate_multi_stage_amplifier_gain, default_params,
)
from zoaf.zoaf_10param import ZOAF10ParamOptimizer

# 1. Sanity-check the circuit at default parameters
val = simulate_multi_stage_amplifier_gain(default_params)
print(f"Default-param DC gain: {val:.2f}")
print(f"Default params (kΩ/nF): {default_params}")
print()

# 2. Bounds for the 10 parameters: R1..R8 in kΩ, C1, C2 in nF
bounds = np.array([[0.1, 100.0]] * 10)

# 3. Run ZOAF
opt = ZOAF10ParamOptimizer(
    n_initial_candidates=10,
    sgd_iterations=8,
    cgd_iterations=1,
    sgd_K=2,
    sgd_lr=0.5,
    sgd_mu=0.1,
    cgd_lr=1.0,
    cgd_mu=1.0,
    sampling_method="hybrid",
    mode=0,             # ZO-SGD then ZO-CGD
    seed=1,
)
best_x, best_obj, summary = opt.optimize(
    objective_func=simulate_multi_stage_amplifier_gain,
    objective_name="gain",
    bounds=bounds,
)
print()
print(f"ZOAF best gain: {best_obj:.2f}")
print(f"ZOAF best params: {best_x}")
print(f"Total simulator calls: {summary['total_evaluations']}")
