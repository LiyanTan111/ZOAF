#!/usr/bin/env python3
"""
Advanced objectives for the 10-parameter 3-stage amplifier.

All functions use the same circuit as multi_stage_amplifier_simulation.py
(PySpice VCVS-based op-amp model, NOT the legacy NgSpiceShared raw-netlist approach).

Available objectives
--------------------
flatness_objective      : Minimize passband gain variation (RMS std, dB)
phase_margin_objective  : Maximize phase margin (degrees)
robustness_objective    : Maximize gain stability under ±10% parameter mismatch
multi_criteria_objective: Weighted composite score

All functions return a scalar to MAXIMIZE (penalties are already negated).
"""

import numpy as np
from multi_stage_amplifier_simulation import (
    _run_ac,
    param_bounds,
    default_params,
)

_PENALTY = -1e12


# ============================================================================
# Helpers
# ============================================================================

def _phase_margin_from_ac(freq, gain_db, phase_deg):
    """Extract phase margin from pre-computed AC sweep arrays."""
    mag_lin = 10 ** (gain_db / 20)
    logf = np.log10(freq + 1e-30)

    if mag_lin[0] < 1:
        return 0.0
    if mag_lin[-1] >= 1:
        return float(np.clip(180.0 + phase_deg[-1], 0.0, 180.0))

    idx = np.where(mag_lin < 1)[0][0]
    x1, x2 = logf[idx - 1], logf[idx]
    y1, y2 = mag_lin[idx - 1], mag_lin[idx]
    x_c = x1 + (1 - y1) * (x2 - x1) / (y2 - y1 + 1e-30)
    p1, p2 = phase_deg[idx - 1], phase_deg[idx]
    phi = p1 + (x_c - x1) * (p2 - p1) / (x2 - x1 + 1e-30)
    return float(np.clip(180.0 + phi, 0.0, 180.0))


def _clip_params(params):
    """Clip each parameter value to its defined bounds."""
    return [float(np.clip(v, lo, hi)) for v, (lo, hi) in zip(params, param_bounds)]


# ============================================================================
# Objective functions
# ============================================================================

def flatness_objective(params, f_start=1.0, f_stop=1e5, n_pts=200):
    """
    Frequency-response flatness in the passband.

    Returns: negative RMS gain deviation (dB) — maximise (closer to 0 = flatter).
    """
    freq, gain_db, _ = _run_ac(params, f_start=f_start, f_stop=f_stop, n_pts=n_pts)
    if freq is None:
        return _PENALTY
    return -float(np.std(gain_db))


def phase_margin_objective(params):
    """
    Phase margin at the unity-gain crossover frequency.

    Returns: phase margin in degrees (0-180).
    """
    freq, gain_db, phase_deg = _run_ac(params, f_start=1.0, f_stop=1e6, n_pts=200)
    if freq is None:
        return _PENALTY
    return _phase_margin_from_ac(freq, gain_db, phase_deg)


def robustness_objective(params, tolerance=0.10, n_perturbations=4):
    """
    Robustness: nominal DC gain penalised by sensitivity to +-tolerance mismatch.

    Each parameter is perturbed up/down by [tolerance/n, tolerance] and the
    coefficient of variation across all perturbed gains is computed.

    Returns: nominal_gain x (1 - CV), where CV = std/mean of perturbed gains.
    """
    freq, gain_db, _ = _run_ac(params, f_start=1.0, f_stop=1e4, n_pts=50)
    if freq is None:
        return _PENALTY

    nominal_gain = float(10 ** (gain_db[0] / 20))
    if nominal_gain < 1.0:
        return _PENALTY

    steps = np.linspace(tolerance / n_perturbations, tolerance, n_perturbations)
    perturbed_gains = []

    for i in range(len(params)):
        for delta in steps:
            for sign in (+1, -1):
                p_var = list(params)
                p_var[i] *= (1 + sign * delta)
                p_clipped = _clip_params(p_var)
                f2, g2, _ = _run_ac(p_clipped, f_start=1.0, f_stop=1e4, n_pts=50)
                if f2 is not None:
                    perturbed_gains.append(float(10 ** (g2[0] / 20)))

    if len(perturbed_gains) < 5:
        return _PENALTY

    arr = np.array(perturbed_gains)
    cv = arr.std() / (arr.mean() + 1e-12)
    return float(nominal_gain * (1.0 - cv))


def multi_criteria_objective(params, weights=None):
    """
    Composite score from a single AC sweep.

    Sub-objectives (normalised):
      - DC gain (log10)
      - Bandwidth (log10 Hz)
      - Flatness (1 / (1 + RMS_std))
      - Phase margin (/ 180)

    Returns: weighted sum.
    """
    freq, gain_db, phase_deg = _run_ac(params, f_start=1.0, f_stop=1e6, n_pts=200)
    if freq is None:
        return _PENALTY

    if weights is None:
        weights = {'gain': 0.35, 'bandwidth': 0.30, 'flatness': 0.20, 'stability': 0.15}

    dc_gain_lin = float(10 ** (gain_db[0] / 20))

    # Bandwidth (-3 dB)
    target = gain_db[0] - 3.0
    logf = np.log10(freq + 1e-30)
    bw = float(freq[-1])
    for i in range(1, len(gain_db)):
        if gain_db[i] < target:
            x1, x2 = logf[i - 1], logf[i]
            g1, g2 = gain_db[i - 1], gain_db[i]
            bw = float(10 ** (x1 + (target - g1) * (x2 - x1) / (g2 - g1 + 1e-30)))
            break

    norm = {
        'gain':      np.log10(max(dc_gain_lin, 1e-12)),
        'bandwidth': np.log10(max(bw, 1e-12)),
        'flatness':  1.0 / (1.0 + float(np.std(gain_db))),
        'stability': _phase_margin_from_ac(freq, gain_db, phase_deg) / 180.0,
    }

    return float(sum(weights.get(k, 0.0) * norm[k] for k in norm))


# ============================================================================
# Quick test
# ============================================================================

if __name__ == "__main__":
    p = default_params
    print(f"Flatness:      {flatness_objective(p):.4f} dB (neg RMS)")
    print(f"Phase margin:  {phase_margin_objective(p):.2f} deg")
    print(f"Robustness:    {robustness_objective(p):.4f}")
    print(f"Multi-crit:    {multi_criteria_objective(p):.4f}")
