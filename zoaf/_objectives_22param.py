"""
Objective functions and ZO gradient helpers for the 22-parameter amplifier.

Provides:
- Per-objective wrappers (gain, bandwidth, gbp, flatness, ripple, peaking,
  overshoot, load_sensitivity, composite) operating on plain SI-unit arrays.
- apply_bounds_22param: clip to physical limits.
- coordinate_wise_zo_gradient_22param: ZO-CGD per-coordinate finite differences.
"""

import numpy as np
from typing import List, Tuple, Dict, Any


from circuits.circuit_22param.circuit_simulation import (
    simulate_circuit,
    extract_metrics,
    params_to_pyspice,
    get_optimizable_params,
    param_bounds,
    build_circuit
)

from circuits.circuit_22param.advanced_objectives import (
    ripple_and_peaking,
    overshoot_pct,
    load_sensitivity_dB,
    compute_four_metrics
)


# ============================================================================
# Parameter Bounds for 22-parameter Circuit
# ============================================================================

def apply_bounds_22param(params: np.ndarray) -> np.ndarray:
    """
    Apply bounds to 22 circuit parameters.
    
    Parameters are in SI units (Ohms, Farads).
    """
    param_names = get_optimizable_params()
    bounds_array = np.array([param_bounds[name] for name in param_names])
    
    return np.clip(params, bounds_array[:, 0], bounds_array[:, 1])


# ============================================================================
# Objective Function Wrappers
# ============================================================================

def objective_gain_22param(params: List[float]) -> float:
    """
    Objective: Maximize DC gain (dB)
    
    Returns positive value for maximization.
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0  # Large penalty
        
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            return -1000.0
        
        return metrics['dc_gain_db']
    
    except Exception as e:
        print(f"Error in gain objective: {e}")
        return -1000.0


def objective_bandwidth_22param(params: List[float]) -> float:
    """
    Objective: Maximize -3dB bandwidth (MHz)
    
    Returns positive value for maximization.
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            return -1000.0
        
        # Return in MHz for better scaling
        return metrics['bandwidth_hz'] / 1e6
    
    except Exception as e:
        print(f"Error in bandwidth objective: {e}")
        return -1000.0


def objective_gbp_22param(params: List[float]) -> float:
    """
    Objective: Maximize Gain-Bandwidth Product (MHz)
    
    Returns positive value for maximization.
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            return -1000.0
        
        # Return in MHz for better scaling
        return metrics['gbp_hz'] / 1e6
    
    except Exception as e:
        print(f"Error in GBP objective: {e}")
        return -1000.0


def objective_flatness_22param(params: List[float]) -> float:
    """
    Objective: Minimize gain flatness (maximize uniformity)
    
    Returns negative flatness for maximization framework.
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            return -1000.0
        
        # Return negative flatness (lower is better, so we maximize the negative)
        return -metrics['flatness_db']
    
    except Exception as e:
        print(f"Error in flatness objective: {e}")
        return -1000.0


def objective_composite_22param(params: List[float], 
                               w_gain: float = 0.3,
                               w_bw: float = 0.3, 
                               w_gbp: float = 0.3,
                               w_flat: float = 0.1) -> float:
    """
    Objective: Composite weighted objective
    
    Combines multiple objectives with weights.
    
    Parameters:
    -----------
    params : List[float]
        22 circuit parameters
    w_gain : float
        Weight for gain objective
    w_bw : float
        Weight for bandwidth objective
    w_gbp : float
        Weight for GBP objective
    w_flat : float
        Weight for flatness objective (negative)
    
    Returns:
    --------
    float : Composite score for maximization
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            return -1000.0
        
        # Normalize each objective to similar scales
        gain_normalized = metrics['dc_gain_db'] / 50.0  # Target ~50 dB
        bw_normalized = (metrics['bandwidth_hz'] / 1e6) / 1.0  # Target ~1 MHz
        gbp_normalized = (metrics['gbp_hz'] / 1e6) / 10.0  # Target ~10 MHz
        flat_normalized = -metrics['flatness_db'] / 5.0  # Target <5 dB
        
        # Weighted sum
        composite = (w_gain * gain_normalized + 
                    w_bw * bw_normalized + 
                    w_gbp * gbp_normalized + 
                    w_flat * flat_normalized)
        
        return composite
    
    except Exception as e:
        print(f"Error in composite objective: {e}")
        return -1000.0


def objective_ripple_22param(params: List[float]) -> float:
    """
    Objective: Minimize passband ripple (dB)
    
    Ripple is the gain variation within the passband.
    Returns negative ripple for maximization framework (lower is better).
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        # Compute ripple using advanced_objectives
        ripple, _, _ = ripple_and_peaking(
            build_circuit, params_dict,
            f_start=10, f_stop=10e6, n_pts=400,
            passband=(1e3, 1e5), f0=1e4
        )
        
        # Return negative ripple (lower ripple is better)
        return -ripple
    
    except Exception as e:
        print(f"Error in ripple objective: {e}")
        return -1000.0


def objective_peaking_22param(params: List[float]) -> float:
    """
    Objective: Minimize high-frequency peaking (dB)
    
    Peaking is the gain overshoot at high frequencies relative to mid-band.
    Returns negative peaking for maximization framework (lower is better).
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        # Compute peaking using advanced_objectives
        _, peaking, _ = ripple_and_peaking(
            build_circuit, params_dict,
            f_start=10, f_stop=10e6, n_pts=400,
            passband=(1e3, 1e5), f0=1e4
        )
        
        # Return negative peaking (lower peaking is better)
        return -peaking
    
    except Exception as e:
        print(f"Error in peaking objective: {e}")
        return -1000.0


def objective_overshoot_22param(params: List[float]) -> float:
    """
    Objective: Minimize transient overshoot (%)
    
    Overshoot is the percentage overshoot in step response.
    Returns negative overshoot for maximization framework (lower is better).
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        # Compute overshoot using advanced_objectives (AC-based estimation)
        os_pct = overshoot_pct(build_circuit, params_dict)
        
        # Return negative overshoot (lower overshoot is better)
        return -os_pct
    
    except Exception as e:
        print(f"Error in overshoot objective: {e}")
        return -1000.0


def objective_load_sensitivity_22param(params: List[float]) -> float:
    """
    Objective: Minimize load sensitivity (dB)
    
    Load sensitivity is the gain variation when load changes by ±20%.
    Returns negative sensitivity for maximization framework (lower is better).
    """
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        
        # Compute load sensitivity using advanced_objectives
        ls_db = load_sensitivity_dB(
            build_circuit, params_dict,
            f0=1e4, load_key='R_load', alpha=0.2
        )
        
        # Return negative sensitivity (lower sensitivity is better)
        return -ls_db
    
    except Exception as e:
        print(f"Error in load sensitivity objective: {e}")
        return -1000.0


# ============================================================================
# Gradient Estimation (adapted for 22 parameters)
# ============================================================================

def coordinate_wise_zo_gradient_22param(
    params: np.ndarray,
    mu: float,
    objective_func,
) -> np.ndarray:
    """
    Coordinate-wise finite-difference gradient estimate for 22 parameters.
    
    Adapted from the 10-parameter version in advanced_intelligent_optimizer.py
    """
    n_params = len(params)
    gradient_estimate = np.zeros(n_params, dtype=float)

    for i in range(n_params):
        params_plus = params.copy()
        params_minus = params.copy()

        # Adaptive perturbation size - use smaller relative perturbation
        # OLD: adaptive_mu = mu * param_scale (could be ±30%)
        # NEW: Use fixed small relative perturbation (±1-5%)
        param_scale = max(abs(params[i]), 1e-6)
        adaptive_mu = mu * param_scale * 0.1  # Reduce by 10x for finer gradient

        params_plus[i] += adaptive_mu
        params_minus[i] -= adaptive_mu

        # Apply bounds
        params_plus = apply_bounds_22param(params_plus)
        params_minus = apply_bounds_22param(params_minus)

        f_plus = objective_func(params_plus.tolist())
        f_minus = objective_func(params_minus.tolist())

        actual_delta = params_plus[i] - params_minus[i]
        if abs(actual_delta) > 1e-12:
            gradient_estimate[i] = (f_plus - f_minus) / actual_delta
        else:
            gradient_estimate[i] = 0.0

    # Adaptive gradient clipping - increased threshold to avoid distorting gradient direction
    # OLD: max_grad_norm = 1000.0 (too restrictive, causes direction distortion)
    # NEW: Use larger threshold or adaptive clipping based on percentile
    max_grad_norm = 5000.0  # Increased from 1000 to 5000
    gradient_estimate = np.clip(gradient_estimate, -max_grad_norm, max_grad_norm)
    
    return gradient_estimate
