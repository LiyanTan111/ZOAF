#!/usr/bin/env python3
"""
Quickstart: minimise passband ripple on the 22-parameter amplifier with ZOAF.

Run from the repo root:
    PYTHONPATH=. python examples/quickstart_22param.py
"""
import numpy as np

from circuits.circuit_22param.circuit_simulation import (
    param_bounds, get_optimizable_params, default_params, simulate_circuit, extract_metrics,
)
from zoaf._zo_sgd_22param import objective_ripple_22param
from zoaf.zoaf_22param import ZOAFOptimizer

# 1. Sanity-check: simulate the default circuit and report a few metrics
analysis = simulate_circuit(default_params)
metrics = extract_metrics(analysis)
print(f"Default circuit:  DC gain = {metrics['dc_gain_db']:.2f} dB, "
      f"BW = {metrics['bandwidth_hz']/1e3:.1f} kHz")
print()

# 2. Bounds in SI units, in canonical order (do not sort: optimiser indexes by position)
param_names = get_optimizable_params()
bounds = np.array([param_bounds[k] for k in param_names])
print(f"Optimizing {len(param_names)} parameters")

# 3. Run ZOAF — minimise ripple
opt = ZOAFOptimizer(
    n_initial_candidates=10,
    sgd_iterations=8,
    cgd_iterations=1,
    sgd_K=2,
    sgd_lr=0.1,
    sgd_mu=0.05,
    cgd_lr=0.05,
    cgd_mu=0.3,
    sampling_method="hybrid",
    mode=0,
    seed=42,
)
best_x, best_obj, summary = opt.optimize(
    objective_func=objective_ripple_22param,
    objective_name="ripple",
    param_names=param_names,
    bounds=bounds,
)

# Negate so 'ripple' reads as a positive minimization quantity
print()
print(f"ZOAF best ripple: {-best_obj:.4f} dB")
print(f"Total simulator calls: {summary['total_evaluations']}")
