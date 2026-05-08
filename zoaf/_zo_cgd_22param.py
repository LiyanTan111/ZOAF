#!/usr/bin/env python3
"""
True Coordinate Descent Zero-Order (ZO-CGD) Optimizer for 22-parameter amplifier.

This implementation updates ONE coordinate at a time using central difference,
significantly reducing the number of circuit simulations per iteration:
  - Full gradient: 2*d evaluations per step (44 evals for 22 params)
  - ZO-CGD: 2 evaluations per step (pattern mode, reuses f_plus/f_minus)

KEY ROBUSTNESS FEATURES:
  - Uses ACTUAL displacement after bounds projection for gradient calculation
    (prevents systematic bias near boundaries)
  - Safety lower bound on perturbation size (prevents complete stalling)
  - Per-coordinate adaptive hyperparameters (lr_i, mu_i)
  - Consecutive non-improvement tracking with automatic shrinkage
  - Three coordinate selection modes: random, cyclic, adaptive

Usage:
  python zo_cgd_22param.py --objective gain --restarts 3 --iterations 100 --mode pattern

Author: Zero-Order Optimization for Analog Circuits
Date: 2025-10-29
"""

import argparse
import numpy as np
import time
from datetime import datetime
from typing import List, Tuple, Dict, Any, Callable

from circuits.circuit_22param.circuit_simulation import (
    simulate_circuit, 
    extract_metrics, 
    default_params, 
    get_optimizable_params, 
    params_to_pyspice,
    param_bounds
)

from zoaf._objectives_22param import (
    apply_bounds_22param,
    objective_gain_22param,
    objective_bandwidth_22param,
    objective_gbp_22param,
    objective_flatness_22param,
    objective_composite_22param,
    objective_ripple_22param,
    objective_peaking_22param,
    objective_overshoot_22param,
    objective_load_sensitivity_22param
)


# ============================================================================
# Coordinate Picking Strategies
# ============================================================================

def pick_coordinate(t: int, d: int, mode: str = "random", 
                   last_gain: np.ndarray = None, eps: float = 1e-12) -> int:
    """
    Select which coordinate to update at iteration t.
    
    Parameters:
    -----------
    t : int
        Current iteration number
    d : int
        Total number of dimensions
    mode : str
        Selection strategy:
        - "random": uniform random selection from [0..d-1]
        - "cyclic": round-robin cycling through coordinates (t % d)
        - "adaptive": sample by probability ~ last_gain / sum(last_gain)
                     (favors coordinates with recent improvement)
    last_gain : np.ndarray
        Array of recent gains/importance for each coordinate (for adaptive mode)
    eps : float
        Small constant to avoid division by zero
    
    Returns:
    --------
    i : int
        Index of selected coordinate
    """
    if mode == "random" or last_gain is None:
        return np.random.randint(0, d)
    
    if mode == "cyclic":
        return t % d
    
    if mode == "adaptive":
        g = np.array(last_gain, dtype=float)
        g = np.maximum(g, 0.0)  # Ensure non-negative
        prob = g / (g.sum() + eps)
        return np.random.choice(np.arange(d), p=prob)
    
    # Default to random
    return np.random.randint(0, d)


# ============================================================================
# Single-Coordinate Gradient Estimation
# ============================================================================

def single_coordinate_diff(x: np.ndarray, i: int, mu_scalar: float, 
                          objective_func: Callable, q: int = 1,
                          clip_boundary: bool = True) -> Tuple[float, float, float, float]:
    """
    Central difference gradient estimate for a SINGLE coordinate.
    
    This replaces the full-gradient estimation that requires 2*d evaluations.
    Here we only need 2*q evaluations (typically q=1, so just 2 evals).
    
    ROBUSTNESS IMPROVEMENT:
    - Uses ACTUAL displacement after bounds projection (not nominal 2*μ)
    - This prevents systematic gradient bias near boundaries
    - Safety lower bound on μ prevents complete stalling at boundaries
    
    Parameters:
    -----------
    x : np.ndarray
        Current parameter vector (22-dim)
    i : int
        Index of coordinate to perturb
    mu_scalar : float
        Base perturbation size (will be scaled adaptively)
    objective_func : Callable
        Objective function that takes a list and returns a scalar
    q : int
        Number of antithetic samples to average (reduce noise)
        q=1: single pair of ±μ evaluations (2 evals)
        q>1: average over q pairs (2*q evals)
    clip_boundary : bool
        Whether to apply bounds to perturbed points
    
    Returns:
    --------
    gi : float
        Central difference gradient estimate for coordinate i
    f_plus_mean : float
        Mean objective value at x + μ*e_i (after projection)
    f_minus_mean : float
        Mean objective value at x - μ*e_i (after projection)
    mu_i : float
        Actual perturbation size used (adaptive, before projection)
    """
    xi = float(x[i])
    
    # Adaptive perturbation: scale by parameter magnitude
    # This handles parameters with very different scales
    scale = max(abs(xi), 1e-6)
    mu_i = mu_scalar * scale
    
    # If near boundary, reduce perturbation to stay in bounds
    if clip_boundary:
        param_names = get_optimizable_params()
        lb, ub = param_bounds[param_names[i]]
        
        # Ensure we don't step outside bounds
        max_plus = ub - xi
        max_minus = xi - lb
        mu_i = min(mu_i, 0.9 * max_plus, 0.9 * max_minus)
    
    # Safety lower bound: avoid completely zero step (especially at boundaries)
    mu_i = max(mu_i, 1e-12)
    
    # Collect antithetic samples
    f_plus_vals, f_minus_vals = [], []
    
    # Pre-create the perturbed points (for actual_delta calculation after projection)
    x_plus = x.copy()
    x_plus[i] = xi + mu_i
    
    x_minus = x.copy()
    x_minus[i] = xi - mu_i
    
    # Apply bounds projection if needed
    if clip_boundary:
        x_plus = apply_bounds_22param(x_plus)
        x_minus = apply_bounds_22param(x_minus)
    
    # Evaluate q antithetic samples using the same projected points
    for _ in range(q):
        f_plus_vals.append(objective_func(x_plus.tolist()))
        f_minus_vals.append(objective_func(x_minus.tolist()))
    
    # Average over q samples
    f_plus_mean = float(np.mean(f_plus_vals))
    f_minus_mean = float(np.mean(f_minus_vals))
    
    # Central difference using ACTUAL displacement after projection
    # This prevents systematic bias when near boundaries
    actual_delta = float(x_plus[i] - x_minus[i])
    if abs(actual_delta) > 1e-12:
        gi = (f_plus_mean - f_minus_mean) / actual_delta
    else:
        # At boundary with zero step: let noimp counter trigger mu shrinkage
        gi = 0.0
    
    return gi, f_plus_mean, f_minus_mean, mu_i


# ============================================================================
# Single ZO-CGD Step
# ============================================================================

def zo_cgd_step(x: np.ndarray, f_curr: float, i: int, 
               lr_i: float, mu_scalar: float, 
               objective_func: Callable,
               mode: str = "pattern", q: int = 1, 
               clip_g: float = 1000.0) -> Tuple[np.ndarray, float, float, float, bool]:
    """
    One step of ZO Coordinate Gradient Descent.
    
    Updates ONLY coordinate i, keeping all other coordinates fixed.
    
    Parameters:
    -----------
    x : np.ndarray
        Current parameter vector
    f_curr : float
        Current objective value f(x)
    i : int
        Coordinate index to update
    lr_i : float
        Learning rate for coordinate i
    mu_scalar : float
        Perturbation scale for coordinate i
    objective_func : Callable
        Objective function
    mode : str
        Update mode:
        - "pattern" (recommended): Compare f_plus and f_minus, move to better one
                                   Only 2 evaluations, reuse f_±
        - "grad": Use gradient g_i to step, then re-evaluate (3 evaluations)
    q : int
        Number of antithetic samples for gradient estimation
    clip_g : float
        Maximum gradient magnitude (for stability)
    
    Returns:
    --------
    x_new : np.ndarray
        Updated parameter vector
    f_new : float
        New objective value
    gi : float
        Gradient estimate for coordinate i
    mu_i : float
        Perturbation size used
    accepted : bool
        Whether the step improved the objective
    """
    # Estimate gradient and get f_plus, f_minus
    gi, f_plus, f_minus, mu_i = single_coordinate_diff(
        x, i, mu_scalar, objective_func, q=q
    )
    
    # Clip gradient for numerical stability
    gi = float(np.clip(gi, -clip_g, clip_g))
    
    if mode == "pattern":
        # Pattern search mode: move to the better of {x+μe_i, x-μe_i}
        # KEY ADVANTAGE: Reuse f_plus and f_minus without extra evaluation
        
        x_cand = x.copy()
        
        # Check if moving in +μ direction is best
        if f_plus >= f_minus and f_plus > f_curr:
            x_cand[i] = x[i] + mu_i
            x_cand = apply_bounds_22param(x_cand)
            return x_cand, f_plus, gi, mu_i, True  # accepted
        
        # Check if moving in -μ direction is better
        elif f_minus > f_curr:
            x_cand[i] = x[i] - mu_i
            x_cand = apply_bounds_22param(x_cand)
            return x_cand, f_minus, gi, mu_i, True  # accepted
        
        # No improvement: stay at current point
        else:
            return x, f_curr, gi, mu_i, False  # rejected
    
    elif mode == "grad":
        # Gradient-based mode: step by lr_i * gi, then re-evaluate
        # Requires 3 evaluations: f_plus, f_minus (for gi), then f_new
        
        x_new = x.copy()
        x_new[i] = x[i] + lr_i * gi
        x_new = apply_bounds_22param(x_new)
        
        # Extra evaluation (this is why pattern mode is preferred)
        f_new = objective_func(x_new.tolist())
        
        if f_new > f_curr:
            return x_new, f_new, gi, mu_i, True  # accepted
        else:
            return x, f_curr, gi, mu_i, False  # rejected
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose 'pattern' or 'grad'")


# ============================================================================
# Single Restart ZO-CGD
# ============================================================================

def single_restart_zo_cgd(x0: np.ndarray, 
                         objective_func: Callable,
                         restart_id: int,
                         obj_name: str,
                         T: int = 2000,
                         mu_init: float = 1e-2,
                         lr_init: float = 1e-2,
                         mode: str = "pattern",
                         coord_mode: str = "random",
                         q: int = 1,
                         decay: float = 0.95,
                         K_noimp_shrink: int = 10,
                         verbose: bool = True) -> Tuple[np.ndarray, float, Dict]:
    """
    Single restart of ZO Coordinate Gradient Descent.
    
    Key difference from full-gradient ZO:
    - Updates ONE coordinate per iteration (not all d coordinates)
    - Only 2 evaluations per step (pattern mode) vs 2*d for full gradient
    
    Parameters:
    -----------
    x0 : np.ndarray
        Starting point (22-dim)
    objective_func : Callable
        Objective function to maximize
    restart_id : int
        Restart number (for logging)
    obj_name : str
        Objective name (for logging)
    T : int
        Maximum number of iterations (coordinate updates)
    mu_init : float
        Initial perturbation scale
    lr_init : float
        Initial learning rate (for grad mode)
    mode : str
        "pattern" (2 evals/step) or "grad" (3 evals/step)
    coord_mode : str
        Coordinate selection: "random", "cyclic", or "adaptive"
    q : int
        Antithetic samples per gradient estimate
    decay : float
        Global decay factor applied every d iterations
    K_noimp_shrink : int
        Shrink lr/mu for coordinate i after K consecutive non-improvements
    verbose : bool
        Print iteration details
    
    Returns:
    --------
    x_best : np.ndarray
        Best parameter vector found
    f_best : float
        Best objective value
    metrics : dict
        Optimization metrics and history
    """
    d = len(x0)
    
    # Initialize current state
    x = apply_bounds_22param(np.array(x0, dtype=float))
    f_curr = objective_func(x.tolist())
    
    # Per-coordinate hyperparameters (adaptive tuning)
    lr = np.full(d, lr_init, dtype=float)
    mu = np.full(d, mu_init, dtype=float)
    noimp = np.zeros(d, dtype=int)  # Consecutive non-improvement counter
    last_gain = np.ones(d, dtype=float)  # Importance signal for adaptive sampling
    
    # Best so far
    x_best, f_best = x.copy(), f_curr
    
    # History tracking
    history = {
        'epochs': [0],
        'current_obj': [f_curr],
        'best_obj': [f_best],
        'improvement': [0.0],
        'grad_norm': [0.0],
        'lr_mean': [lr_init],
        'mu_mean': [mu_init],
        'coord_updated': [-1]  # Which coordinate was updated
    }
    
    if verbose:
        print(f"\n--- RESTART #{restart_id} ---")
        print(f"Starting {obj_name.upper()}: {f_curr:.4f}")
        print(f"Mode: {mode.upper()}, Coord selection: {coord_mode.upper()}")
    
    # Main optimization loop
    for t in range(1, T + 1):
        # Select coordinate to update
        i = pick_coordinate(t, d, mode=coord_mode, last_gain=last_gain)
        
        # Perform single-coordinate step
        x_new, f_new, gi, mu_i, accepted = zo_cgd_step(
            x, f_curr, i, lr[i], mu[i], objective_func,
            mode=mode, q=q
        )
        
        improvement = f_new - f_curr
        
        if accepted:
            # Success on coordinate i
            gain = max(0.0, improvement)
            
            # Update importance signal (exponential moving average)
            # Combines recent improvement and gradient magnitude
            last_gain[i] = 0.7 * last_gain[i] + 0.3 * (gain + abs(gi))
            
            # Reset non-improvement counter
            noimp[i] = 0
            
            # Cautious growth of hyperparameters on success
            mu[i] = min(mu[i] * 1.05, 1.0)  # Cap at 1.0
            lr[i] = min(lr[i] * 1.02, 1.0)  # Cap at 1.0
            
            # Accept new point
            x, f_curr = x_new, f_new
            
            # Update global best
            if f_curr > f_best:
                x_best, f_best = x.copy(), f_curr
                status_symbol = "↑↑"
            else:
                status_symbol = "↑"
        
        else:
            # No improvement on coordinate i
            noimp[i] += 1
            
            # Decay importance signal
            last_gain[i] *= 0.9
            
            # Aggressive shrinkage after K consecutive failures
            if noimp[i] % K_noimp_shrink == 0:
                mu[i] *= 0.5
                lr[i] *= 0.7
            
            status_symbol = "="
        
        # Record history
        history['epochs'].append(t)
        history['current_obj'].append(f_curr)
        history['best_obj'].append(f_best)
        history['improvement'].append(improvement)
        history['grad_norm'].append(abs(gi))  # Single coordinate gradient
        history['lr_mean'].append(np.mean(lr))
        history['mu_mean'].append(np.mean(mu))
        history['coord_updated'].append(i)
        
        # Print progress
        if verbose and (t % 10 == 0 or accepted):
            print(f"  Iter {t:4d}: coord[{i:2d}] | {obj_name.upper()} = {f_curr:8.4f} "
                  f"(best: {f_best:8.4f}) | Δ = {improvement:+.2e} | "
                  f"g[{i}] = {gi:+.2e} | μ[{i}] = {mu[i]:.2e} | {status_symbol}")
        
        # Global mild decay every d iterations (one full cycle)
        if (t + 1) % d == 0:
            lr *= decay
            mu *= decay
        
        # Early stopping: check convergence
        if t >= 50 and t % 20 == 0:
            recent_improvements = history['improvement'][-20:]
            recent_grad_norms = history['grad_norm'][-20:]
            
            avg_improvement = np.mean(recent_improvements)
            avg_grad = np.mean(recent_grad_norms)
            
            # Convergence criteria
            if avg_improvement < 1e-5 and avg_grad < 1e-4:
                if verbose:
                    print(f"  >>> Restart {restart_id} converged at iteration {t}")
                    print(f"      avg_improvement={avg_improvement:.2e}, avg_grad={avg_grad:.2e}")
                break
    
    if verbose:
        print(f"Restart #{restart_id}: Final {obj_name.upper()} = {f_best:.4f}")
    
    metrics = {
        'iterations': t,
        'history': history,
        'final_grad_norm': abs(gi),
        'mode': mode,
        'coord_mode': coord_mode
    }
    
    return x_best, f_best, metrics


# ============================================================================
# Multi-Restart ZO-CGD
# ============================================================================

def optimize_zo_cgd(objective_func: Callable,
                   obj_name: str,
                   n_candidates: int = 10,
                   max_restarts: int = 5,
                   max_iterations: int = 2000,
                   mu_init: float = 1e-2,
                   lr_init: float = 1e-2,
                   mode: str = "pattern",
                   coord_mode: str = "random",
                   q: int = 1,
                   seed: int = 42,
                   sampling_method: str = 'lhs') -> Tuple[np.ndarray, float, Dict]:
    """
    Multi-restart ZO Coordinate Gradient Descent optimization.
    
    Parameters:
    -----------
    objective_func : Callable
        Objective function to maximize
    obj_name : str
        Objective name for logging
    n_candidates : int
        Number of initial candidate points
    max_restarts : int
        Number of restarts
    max_iterations : int
        Maximum iterations per restart
    mu_init : float
        Initial perturbation scale
    lr_init : float
        Initial learning rate
    mode : str
        "pattern" or "grad"
    coord_mode : str
        Coordinate selection strategy
    q : int
        Antithetic samples
    seed : int
        Random seed
    sampling_method : str
        Initial sampling: 'sobol', 'halton', 'lhs', 'hybrid'
    
    Returns:
    --------
    best_params : np.ndarray
        Best parameters found
    best_obj : float
        Best objective value
    summary : dict
        Optimization summary with all restart results
    """
    from scipy.stats import qmc
    
    start_time = time.time()
    n_evaluations = 0
    
    param_names = get_optimizable_params()
    d = len(param_names)
    
    print("="*80)
    print("ZERO-ORDER COORDINATE GRADIENT DESCENT (ZO-CGD)")
    print("="*80)
    print(f"Objective: {obj_name.upper()}")
    print(f"Parameters: {d}")
    print(f"Mode: {mode.upper()} ({2 if mode=='pattern' else 3} evals/step)")
    print(f"Coordinate selection: {coord_mode.upper()}")
    print(f"Initial candidates: {n_candidates}")
    print(f"Max restarts: {max_restarts}")
    print(f"Max iterations/restart: {max_iterations}")
    print(f"Sampling method: {sampling_method.upper()}")
    print("="*80)
    
    # Generate initial candidates
    print(f"\nGenerating {n_candidates} initial candidates using {sampling_method.upper()}...")
    
    bounds_array = np.array([param_bounds[name] for name in param_names])
    
    # Sample unit hypercube
    if sampling_method == 'sobol':
        sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
        samples = sampler.random(n_candidates)
    elif sampling_method == 'halton':
        sampler = qmc.Halton(d=d, scramble=True, seed=seed)
        samples = sampler.random(n_candidates)
    elif sampling_method == 'lhs':
        sampler = qmc.LatinHypercube(d=d, scramble=True, seed=seed)
        samples = sampler.random(n_candidates)
    elif sampling_method == 'hybrid':
        n_lhs = int(0.7 * n_candidates)
        n_gaussian = n_candidates - n_lhs
        
        sampler_lhs = qmc.LatinHypercube(d=d, seed=seed)
        samples_lhs = sampler_lhs.random(n_lhs)
        
        # Gaussian around default
        np.random.seed(seed)
        default_start = []
        for name in param_names:
            val = default_params[name]
            default_start.append(val.value if hasattr(val, 'value') else float(val))
        default_start = np.array(default_start)
        
        default_normalized = np.zeros(d)
        for j in range(d):
            lb, ub = bounds_array[j]
            if ub / lb > 100:
                log_lb, log_ub = np.log(lb), np.log(ub)
                log_def = np.log(default_start[j])
                default_normalized[j] = (log_def - log_lb) / (log_ub - log_lb)
            else:
                default_normalized[j] = (default_start[j] - lb) / (ub - lb)
        
        samples_gaussian = np.random.normal(
            loc=default_normalized,
            scale=0.15,
            size=(n_gaussian, d)
        )
        samples_gaussian = np.clip(samples_gaussian, 0, 1)
        samples = np.vstack([samples_lhs, samples_gaussian])
    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")
    
    # Transform to parameter space
    candidates = np.zeros((n_candidates, d))
    for i in range(n_candidates):
        for j in range(d):
            lb, ub = bounds_array[j]
            if ub / lb > 100:  # Log-uniform
                log_lb, log_ub = np.log(lb), np.log(ub)
                candidates[i, j] = np.exp(log_lb + samples[i, j] * (log_ub - log_lb))
            else:  # Uniform
                candidates[i, j] = lb + samples[i, j] * (ub - lb)
    
    # Evaluate candidates
    candidate_scores = []
    for i, cand in enumerate(candidates):
        cand_bounded = apply_bounds_22param(cand)
        score = objective_func(cand_bounded.tolist())
        candidate_scores.append(score)
        n_evaluations += 1
    
    # Sort by score
    sorted_idx = np.argsort(candidate_scores)[::-1]
    candidates = candidates[sorted_idx]
    candidate_scores = [candidate_scores[i] for i in sorted_idx]
    
    print("\n" + "="*80)
    print("SAMPLING SUMMARY")
    print("="*80)
    print(f"Total samples: {n_candidates}")
    print(f"Best:  {candidate_scores[0]:.4f}")
    print(f"Worst: {candidate_scores[-1]:.4f}")
    print(f"Mean:  {np.mean(candidate_scores):.4f}")
    print(f"Std:   {np.std(candidate_scores):.4f}")
    print("="*80)
    
    # Multi-restart optimization
    global_best_params = None
    global_best_obj = -np.inf
    all_restart_results = []
    
    used_indices = set()
    
    for restart_num in range(max_restarts):
        # Select starting point
        if restart_num < len(candidates):
            if restart_num not in used_indices:
                start_idx = restart_num
            else:
                # Find first unused
                for idx in range(len(candidates)):
                    if idx not in used_indices:
                        start_idx = idx
                        break
            used_indices.add(start_idx)
            start_point = candidates[start_idx].copy()
        else:
            # Random restart if we run out of candidates
            start_point = candidates[np.random.randint(len(candidates))].copy()
        
        # Single restart
        best_params, best_obj, metrics = single_restart_zo_cgd(
            start_point, objective_func,
            restart_id=restart_num + 1,
            obj_name=obj_name,
            T=max_iterations,
            mu_init=mu_init,
            lr_init=lr_init,
            mode=mode,
            coord_mode=coord_mode,
            q=q,
            verbose=True
        )
        
        # Count evaluations
        iters = metrics['iterations']
        if mode == 'pattern':
            n_evaluations += iters * 2 * q  # 2*q evals per iteration
        else:  # grad mode
            n_evaluations += iters * (2 * q + 1)  # 2*q + 1 evals per iteration
        
        # Update global best
        if best_obj > global_best_obj:
            global_best_obj = best_obj
            global_best_params = best_params.copy()
            print(f">>> NEW GLOBAL BEST: {global_best_obj:.4f}")
        
        all_restart_results.append({
            'restart_id': restart_num + 1,
            'final_score': best_obj,
            'metrics': metrics
        })
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("OPTIMIZATION COMPLETE")
    print("="*80)
    print(f"Best {obj_name.upper()}: {global_best_obj:.4f}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Total evaluations: {n_evaluations}")
    print(f"  - Initial sampling: {n_candidates}")
    print(f"  - ZO-CGD iterations: {n_evaluations - n_candidates}")
    print(f"  - Evals per step: {2*q if mode=='pattern' else 2*q+1}")
    print("="*80)
    
    summary = {
        'global_best_obj': global_best_obj,
        'global_best_params': global_best_params,
        'all_restarts': all_restart_results,
        'total_time': total_time,
        'total_evaluations': n_evaluations,
        'initial_evals': n_candidates,
        'mode': mode,
        'coord_mode': coord_mode
    }
    
    return global_best_params, global_best_obj, summary


# ============================================================================
# Visualization
# ============================================================================

def plot_cgd_convergence_history(summary: dict, objective_name: str, filename: str = None):
    """
    Plot convergence history for all restarts (ZO-CGD).
    
    Parameters:
    -----------
    summary : dict
        Optimization summary containing all_restarts with history
    objective_name : str
        Name of the objective for labeling
    filename : str
        Save plot to this file (if None, auto-generate)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available, skipping plot")
        return
    
    all_restarts = summary.get('all_restarts', [])
    if not all_restarts:
        print("No restart history available")
        return
    
    n_restarts = len(all_restarts)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'ZO-CGD Convergence History - {objective_name.upper()}', fontsize=16)
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_restarts))
    
    for idx, restart_info in enumerate(all_restarts):
        restart_id = restart_info['restart_id']
        history = restart_info.get('metrics', {}).get('history', {})
        
        if not history or 'epochs' not in history:
            continue
        
        epochs = history['epochs']
        current_obj = history['current_obj']
        best_obj = history['best_obj']
        improvement = history['improvement']
        grad_norm = history['grad_norm']
        
        color = colors[idx]
        label = f'Restart {restart_id}'
        
        # Plot 1: Objective value vs epoch
        axes[0, 0].plot(epochs, current_obj, '-o', color=color, alpha=0.6, 
                       markersize=2, label=f'{label} (current)')
        axes[0, 0].plot(epochs, best_obj, '-', color=color, linewidth=2, 
                       label=f'{label} (best)')
        
        # Plot 2: Improvement vs epoch
        axes[0, 1].plot(epochs, improvement, '-o', color=color, alpha=0.6, 
                       markersize=2, label=label)
        
        # Plot 3: Gradient norm vs epoch (log scale)
        axes[1, 0].semilogy(epochs, np.maximum(grad_norm, 1e-10), '-o', 
                           color=color, alpha=0.6, markersize=2, label=label)
        
        # Plot 4: Learning rate & mu vs epoch
        if 'lr_mean' in history and 'mu_mean' in history:
            lr = history['lr_mean']
            mu = history['mu_mean']
            axes[1, 1].semilogy(epochs, lr, '-', color=color, alpha=0.7, 
                               linewidth=2, label=f'{label} (lr)')
            axes[1, 1].semilogy(epochs, mu, '--', color=color, alpha=0.7, 
                               linewidth=2, label=f'{label} (μ)')
    
    # Configure subplots
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel(f'{objective_name.upper()}')
    axes[0, 0].set_title('Objective Value')
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Improvement')
    axes[0, 1].set_title('Per-Iteration Improvement')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('|Gradient|')
    axes[1, 0].set_title('Single-Coordinate Gradient Magnitude (log scale)')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Parameter Value')
    axes[1, 1].set_title('Learning Rate & Perturbation (log scale)')
    axes[1, 1].legend(fontsize=8, ncol=2)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    if filename is None:
        mode = summary.get('mode', 'pattern')
        coord_mode = summary.get('coord_mode', 'random')
        filename = f'zo_cgd_{objective_name}_{mode}_{coord_mode}_convergence.png'
    
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Convergence plot saved to: {filename}')
    
    plt.show()


# ============================================================================
# Main CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ZO Coordinate Gradient Descent for 22-parameter amplifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Pattern mode (2 evals/step, recommended)
  python zo_cgd_22param.py --objective gain --mode pattern --coord_mode random
  
  # Gradient mode (3 evals/step)
  python zo_cgd_22param.py --objective gbp --mode grad --coord_mode cyclic
  
  # Adaptive coordinate selection
  python zo_cgd_22param.py --objective ripple --coord_mode adaptive
  
  # Reduce noise with multiple samples
  python zo_cgd_22param.py --objective bandwidth --q 3
        """
    )
    
    parser.add_argument('--objective', 
                       choices=['gain', 'bandwidth', 'gbp', 'flatness', 'composite', 
                               'ripple', 'peaking', 'overshoot', 'load_sensitivity'], 
                       default='gain',
                       help='Optimization objective')
    
    parser.add_argument('--candidates', type=int, default=10,
                       help='Number of initial candidate points')
    
    parser.add_argument('--restarts', type=int, default=3,
                       help='Number of optimization restarts')
    
    parser.add_argument('--iterations', type=int, default=2000,
                       help='Maximum iterations per restart')
    
    parser.add_argument('--mode', choices=['pattern', 'grad'], default='pattern',
                       help='Update mode: pattern (2 evals) or grad (3 evals)')
    
    parser.add_argument('--coord_mode', choices=['random', 'cyclic', 'adaptive'], 
                       default='random',
                       help='Coordinate selection strategy')
    
    parser.add_argument('--q', type=int, default=1,
                       help='Antithetic samples for gradient estimation (1=fastest)')
    
    parser.add_argument('--mu', type=float, default=1e-2,
                       help='Initial perturbation scale')
    
    parser.add_argument('--lr', type=float, default=1e-2,
                       help='Initial learning rate (for grad mode)')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    parser.add_argument('--sampling', choices=['sobol', 'halton', 'lhs', 'hybrid'], 
                       default='lhs',
                       help='Initial sampling method')
    
    parser.add_argument('--save', action='store_true',
                       help='Save results to JSON file')
    
    parser.add_argument('--plot', action='store_true',
                       help='Plot convergence history')
    
    args = parser.parse_args()
    
    print('='*80)
    print('ZO-CGD: Coordinate Gradient Descent for 22-Parameter Amplifier')
    print('='*80)
    print(f'Time: {datetime.now().isoformat()}')
    print(f'Objective: {args.objective.upper()}')
    print(f'Mode: {args.mode.upper()} ({2*args.q if args.mode=="pattern" else 2*args.q+1} evals/step)')
    print(f'Coordinate selection: {args.coord_mode.upper()}')
    print(f'Sampling: {args.sampling.upper()}')
    print('='*80)
    
    # Map objective to function
    objective_funcs = {
        'gain': objective_gain_22param,
        'bandwidth': objective_bandwidth_22param,
        'gbp': objective_gbp_22param,
        'flatness': objective_flatness_22param,
        'composite': objective_composite_22param,
        'ripple': objective_ripple_22param,
        'peaking': objective_peaking_22param,
        'overshoot': objective_overshoot_22param,
        'load_sensitivity': objective_load_sensitivity_22param
    }
    
    obj_func = objective_funcs[args.objective]
    
    # Run optimization
    best_params, best_obj, summary = optimize_zo_cgd(
        objective_func=obj_func,
        obj_name=args.objective,
        n_candidates=args.candidates,
        max_restarts=args.restarts,
        max_iterations=args.iterations,
        mu_init=args.mu,
        lr_init=args.lr,
        mode=args.mode,
        coord_mode=args.coord_mode,
        q=args.q,
        seed=args.seed,
        sampling_method=args.sampling
    )
    
    # Plot convergence
    if args.plot:
        plot_cgd_convergence_history(summary, args.objective)
    
    # Save results
    if args.save:
        import json
        
        param_names = get_optimizable_params()
        
        out = {
            'objective': args.objective,
            'best_value': float(best_obj),
            'best_params': best_params.tolist() if hasattr(best_params, 'tolist') else best_params,
            'param_names': param_names,
            'total_time': summary['total_time'],
            'total_evaluations': summary['total_evaluations'],
            'algorithm': 'ZO-CGD',
            'config': {
                'mode': args.mode,
                'coord_mode': args.coord_mode,
                'candidates': args.candidates,
                'restarts': args.restarts,
                'iterations': args.iterations,
                'q': args.q,
                'mu_init': args.mu,
                'lr_init': args.lr,
                'sampling': args.sampling,
                'seed': args.seed
            },
            'convergence_history': []
        }
        
        # Add detailed history
        for restart_info in summary['all_restarts']:
            restart_id = restart_info['restart_id']
            history = restart_info.get('metrics', {}).get('history', {})
            out['convergence_history'].append({
                'restart_id': restart_id,
                'epochs': history.get('epochs', []),
                'current_obj': history.get('current_obj', []),
                'best_obj': history.get('best_obj', []),
                'improvement': history.get('improvement', []),
                'grad_norm': history.get('grad_norm', []),
                'lr_mean': history.get('lr_mean', []),
                'mu_mean': history.get('mu_mean', []),
                'coord_updated': history.get('coord_updated', [])
            })
        
        filename = f'zo_cgd_{args.objective}_{args.mode}_{args.coord_mode}_result.json'
        with open(filename, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'\nResults saved to: {filename}')


if __name__ == '__main__':
    main()
