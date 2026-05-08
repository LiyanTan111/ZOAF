#!/usr/bin/env python3
"""
ZOAF for 10-parameter Multi-Stage Amplifier
混合零阶优化：先用 ZO-SGD 快速探索，再用 ZO-CGD 精细优化

Strategy:
Mode 0 (default): SGD → CGD
1. Phase 1 (ZO-SGD): Fast exploration with stochastic gradient descent
   - Uses K random directions per iteration
   - Good for rough optimization and escaping local minima
   
2. Phase 2 (ZO-CGD): Fine-tuning with coordinate gradient descent
   - Uses all 10 coordinate directions per iteration
   - Better for precise optimization near optimum

Mode 1: CGD → SGD (reverse order)
1. Phase 1 (ZO-CGD): Coordinate-wise gradient descent
   - Systematic exploration of each dimension
   
2. Phase 2 (ZO-SGD): Stochastic gradient descent
   - Broader exploration with random directions

Usage:
  python zoaf_10param.py --objective gain --sgd_iterations 10 --cgd_iterations 10 --mode 0
  python zoaf_10param.py --objective power_efficiency --sgd_iterations 15 --cgd_iterations 5 --save
"""

import argparse
import numpy as np
import time
import json
import os
from datetime import datetime
from typing import Tuple, List, Dict, Any
from scipy.stats import qmc

from circuits.circuit_10param.multi_stage_amplifier_simulation import (
    simulate_multi_stage_amplifier_gain,
    simulate_multi_stage_bandwidth,
    simulate_multi_stage_gbp,
    simulate_multi_stage_power_efficiency,
    simulate_multi_stage_flatness,
    simulate_multi_stage_stability_margin,
)


# ============================================================================
# Utility Functions
# ============================================================================

def apply_bounds_10param(params: np.ndarray, bounds: np.ndarray = None) -> np.ndarray:
    """Apply bounds to 10 circuit parameters"""
    if bounds is None:
        # Default bounds: R1-R8: [0.1, 100] kOhm, C1-C2: [0.1, 100] nF
        r_min, r_max = 0.1, 100.0
        c_min, c_max = 0.1, 100.0
        bounds_min = np.array([r_min]*8 + [c_min]*2)
        bounds_max = np.array([r_max]*8 + [c_max]*2)
    else:
        bounds_min = bounds[:, 0]
        bounds_max = bounds[:, 1]
    
    return np.clip(params, bounds_min, bounds_max)


def coordinate_wise_zo_gradient_10param(
    params: np.ndarray,
    mu: float,
    objective_func,
    bounds: np.ndarray = None
) -> np.ndarray:
    """
    Coordinate-wise finite-difference gradient estimate for 10 parameters.
    
    Each iteration evaluates 2 * 10 = 20 function calls.
    """
    n_params = len(params)
    gradient_estimate = np.zeros(n_params, dtype=float)

    for i in range(n_params):
        params_plus = params.copy()
        params_minus = params.copy()

        # Adaptive perturbation size
        param_scale = max(abs(params[i]), 0.1)
        adaptive_mu = mu * param_scale

        params_plus[i] += adaptive_mu
        params_minus[i] -= adaptive_mu

        # Apply bounds
        params_plus = apply_bounds_10param(params_plus, bounds)
        params_minus = apply_bounds_10param(params_minus, bounds)

        f_plus = objective_func(params_plus.tolist())
        f_minus = objective_func(params_minus.tolist())

        actual_delta = params_plus[i] - params_minus[i]
        if abs(actual_delta) > 1e-12:
            gradient_estimate[i] = (f_plus - f_minus) / actual_delta
        else:
            gradient_estimate[i] = 0.0

    # Adaptive gradient clipping
    max_grad_norm = 1000.0
    gradient_estimate = np.clip(gradient_estimate, -max_grad_norm, max_grad_norm)
    return gradient_estimate


def zo_sgd_gradient_estimate(
    params: np.ndarray,
    objective_func,
    K: int = 8,
    mu: float = 0.05,
    bounds: np.ndarray = None,
    dist: str = 'gaussian',
    mode: str = 'two_point',
    qmc_sampler = None
) -> Tuple[np.ndarray, int]:
    """
    ZO-SGD gradient estimation using K random directions.
    
    Returns:
        gradient: Estimated gradient
        n_evals: Number of function evaluations used
    """
    d = len(params)
    gradient = np.zeros(d)
    
    # Generate K random directions
    if dist == 'gaussian':
        directions = np.random.randn(K, d)
    elif dist == 'sphere':
        directions = np.random.randn(K, d)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    elif dist == 'qmc_sphere':
        if qmc_sampler is None:
            # Use Sobol for low-discrepancy directions
            sampler = qmc.Sobol(d=d, scramble=True)
            samples = sampler.random(K)
            # Map to sphere
            directions = samples - 0.5
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        else:
            directions = qmc_sampler.sample(K)
    else:
        raise ValueError(f"Unknown distribution: {dist}")
    
    n_evals = 0
    
    for k in range(K):
        u = directions[k]
        
        if mode == 'two_point':
            # Two-point estimation: (f(x+μu) - f(x-μu)) / (2μ)
            params_plus = params + mu * u
            params_minus = params - mu * u
            
            params_plus = apply_bounds_10param(params_plus, bounds)
            params_minus = apply_bounds_10param(params_minus, bounds)
            
            f_plus = objective_func(params_plus.tolist())
            f_minus = objective_func(params_minus.tolist())
            
            gradient += (f_plus - f_minus) / (2 * mu) * u
            n_evals += 2
        elif mode == 'one_point':
            # One-point estimation: (f(x+μu) - f(x)) / μ
            params_plus = params + mu * u
            params_plus = apply_bounds_10param(params_plus, bounds)
            
            f_current = objective_func(params.tolist())
            f_plus = objective_func(params_plus.tolist())
            
            gradient += (f_plus - f_current) / mu * u
            n_evals += 2  # Still need current point
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    # Average over K directions
    gradient /= K
    
    return gradient, n_evals


class QMCDirectionSampler:
    """Quasi-Monte Carlo direction sampler for low-discrepancy sequences"""
    
    def __init__(self, d: int, dist: str = 'qmc_sphere', seed: int = 42):
        self.d = d
        self.dist = dist
        self.sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
        
    def sample(self, n: int) -> np.ndarray:
        """Generate n directions on the unit sphere"""
        samples = self.sampler.random(n)
        # Map [0,1]^d to sphere
        directions = samples - 0.5
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / (norms + 1e-12)
        return directions


# ============================================================================
# ZOAF Optimizer
# ============================================================================

class ZOAF10ParamOptimizer:
    """
    Hybrid optimizer: ZO-SGD followed by ZO-CGD (mode 0) or ZO-CGD followed by ZO-SGD (mode 1)
    
    Mode 0 (default): SGD → CGD
    1. Initial sampling: Generate candidates using quasi-random sequences
    2. Phase 1 (ZO-SGD): Stochastic gradient descent with K random directions
    3. Phase 2 (ZO-CGD): Coordinate gradient descent with all dimensions
    4. Return best result from entire optimization
    
    Mode 1: CGD → SGD (reverse order)
    """
    
    def __init__(self,
                 n_initial_candidates: int = 10,
                 sgd_iterations: int = 10,
                 cgd_iterations: int = 10,
                 sgd_K: int = 5,
                 sgd_lr: float = 0.1,
                 sgd_mu: float = 0.1,
                 cgd_lr: float = 0.05,
                 cgd_mu: float = 0.3,
                 sampling_method: str = 'hybrid',
                 mode: int = 0,
                 seed: int = 42):
        """
        Initialize hybrid optimizer for 10-parameter circuit
        
        Parameters:
        -----------
        n_initial_candidates : int
            Number of initial sampling points
        sgd_iterations : int
            Number of ZO-SGD iterations
        cgd_iterations : int
            Number of ZO-CGD iterations
        sgd_K : int
            Number of random directions for ZO-SGD
        sgd_lr : float
            Initial learning rate for ZO-SGD
        sgd_mu : float
            Initial perturbation scale for ZO-SGD
        cgd_lr : float
            Initial learning rate for ZO-CGD
        cgd_mu : float
            Initial perturbation scale for ZO-CGD
        sampling_method : str
            Initial sampling method ('lhs', 'sobol', 'halton', 'hybrid')
        mode : int
            Optimization mode: 0 = SGD→CGD (default), 1 = CGD→SGD
        seed : int
            Random seed
        """
        self.n_initial_candidates = n_initial_candidates
        self.sgd_iterations = sgd_iterations
        self.cgd_iterations = cgd_iterations
        self.sgd_K = sgd_K
        self.sgd_lr = sgd_lr
        self.sgd_mu = sgd_mu
        self.cgd_lr = cgd_lr
        self.cgd_mu = cgd_mu
        self.sampling_method = sampling_method
        self.mode = mode
        self.seed = seed
        
        # Tracking
        self.total_evaluations = 0
        self.phase_history = {
            'sampling': {'evaluations': [], 'objectives': []},
            'sgd': {'evaluations': [], 'objectives': [], 'epochs': []},
            'cgd': {'evaluations': [], 'objectives': [], 'epochs': []}
        }
    
    def optimize(self,
                objective_func,
                objective_name: str,
                bounds: np.ndarray) -> Tuple[np.ndarray, float, Dict]:
        """
        Run hybrid optimization: Mode 0 (SGD→CGD) or Mode 1 (CGD→SGD)
        
        Returns:
        --------
        best_params : np.ndarray
            Best parameters found (10 parameters)
        best_obj : float
            Best objective value
        summary : dict
            Optimization summary with phase-by-phase history
        """
        start_time = time.time()
        d = 10
        
        mode_desc = "ZO-SGD → ZO-CGD" if self.mode == 0 else "ZO-CGD → ZO-SGD"
        
        print("\n" + "=" * 80)
        print(f"ZO-HYBRID OPTIMIZATION (10-Parameter Circuit): {mode_desc} (Mode {self.mode})")
        print("=" * 80)
        print(f"Objective: {objective_name}")
        print(f"Parameters: {d} (R1-R8, C1-C2)")
        if self.mode == 0:
            print(f"Phase 1 (ZO-SGD): {self.sgd_iterations} iterations, K={self.sgd_K}")
            print(f"Phase 2 (ZO-CGD): {self.cgd_iterations} iterations")
        else:
            print(f"Phase 1 (ZO-CGD): {self.cgd_iterations} iterations")
            print(f"Phase 2 (ZO-SGD): {self.sgd_iterations} iterations, K={self.sgd_K}")
        print("=" * 80)
        
        # ====================================================================
        # Stage 0: Initial Sampling
        # ====================================================================
        print("\n[Stage 0] Initial Sampling")
        print("-" * 80)
        
        candidates = self._generate_candidates(bounds)
        candidate_objs = []
        
        for i, candidate in enumerate(candidates):
            obj = objective_func(candidate.tolist())
            candidate_objs.append(obj)
            self.total_evaluations += 1
            self.phase_history['sampling']['evaluations'].append(self.total_evaluations)
            self.phase_history['sampling']['objectives'].append(obj)
        
        best_idx = np.argmax(candidate_objs)
        best_candidate = candidates[best_idx]
        best_candidate_obj = candidate_objs[best_idx]
        
        print(f"Sampled {len(candidates)} candidates")
        print(f"Best from sampling: {best_candidate_obj:.4f}")
        print(f"Evaluations used: {self.total_evaluations}")
        
        # ====================================================================
        # Choose optimization order based on mode
        # ====================================================================
        if self.mode == 0:
            # Mode 0: SGD → CGD (original)
            phase1_name, phase2_name = "ZO-SGD", "ZO-CGD"
        else:
            # Mode 1: CGD → SGD (reverse)
            phase1_name, phase2_name = "ZO-CGD", "ZO-SGD"
        
        # ====================================================================
        # Stage 1: First Optimization Phase
        # ====================================================================
        print(f"\n[Stage 1] {phase1_name} Phase")
        print("-" * 80)
        
        phase1_start_params = best_candidate.copy()
        if phase1_name == "ZO-SGD":
            phase1_result_params, phase1_result_obj, phase1_evals = self._run_sgd_phase(
                phase1_start_params, objective_func, bounds
            )
        else:  # ZO-CGD
            phase1_result_params, phase1_result_obj, phase1_evals = self._run_cgd_phase(
                phase1_start_params, objective_func, bounds
            )
        
        print(f"{phase1_name} completed: best={phase1_result_obj:.4f}")
        print(f"Evaluations used: {phase1_evals}")
        print(f"Total evaluations so far: {self.total_evaluations}")
        
        # ====================================================================
        # Stage 2: Second Optimization Phase
        # ====================================================================
        print(f"\n[Stage 2] {phase2_name} Phase")
        print("-" * 80)
        print(f"Starting from {phase1_name}'s best point: {phase1_result_obj:.4f}")
        
        phase2_start_params = phase1_result_params.copy()
        if phase2_name == "ZO-SGD":
            phase2_result_params, phase2_result_obj, phase2_evals = self._run_sgd_phase(
                phase2_start_params, objective_func, bounds
            )
        else:  # ZO-CGD
            phase2_result_params, phase2_result_obj, phase2_evals = self._run_cgd_phase(
                phase2_start_params, objective_func, bounds
            )
        
        print(f"{phase2_name} completed: {phase2_result_obj:.4f}")
        print(f"Evaluations used: {phase2_evals}")
        print(f"Total evaluations so far: {self.total_evaluations}")
        
        # ====================================================================
        # Final Summary
        # ====================================================================
        elapsed_time = time.time() - start_time
        
        # Best overall result
        all_results = [
            (best_candidate, best_candidate_obj, 'sampling'),
            (phase1_result_params, phase1_result_obj, phase1_name.lower().replace('zo-', '')),
            (phase2_result_params, phase2_result_obj, phase2_name.lower().replace('zo-', ''))
        ]
        best_params, best_obj, best_phase = max(all_results, key=lambda x: x[1])
        
        print("\n" + "=" * 80)
        print("OPTIMIZATION COMPLETE")
        print("=" * 80)
        print(f"Best objective: {best_obj:.4f} (from {best_phase} phase)")
        print(f"Initial → {phase1_name}: {best_candidate_obj:.4f} → {phase1_result_obj:.4f} (Δ = {phase1_result_obj - best_candidate_obj:+.4f})")
        print(f"{phase1_name} → {phase2_name}: {phase1_result_obj:.4f} → {phase2_result_obj:.4f} (Δ = {phase2_result_obj - phase1_result_obj:+.4f})")
        print(f"Overall improvement: {best_obj - best_candidate_obj:+.4f}")
        print(f"Total evaluations: {self.total_evaluations}")
        print(f"Time: {elapsed_time:.2f}s")
        print("=" * 80)
        
        summary = {
            'best_value': float(best_obj),
            'best_phase': best_phase,
            'best_params': best_params.tolist(),
            'total_evaluations': self.total_evaluations,
            'time_sec': elapsed_time,
            'phase_results': {
                'sampling': {'obj': best_candidate_obj, 'evals': len(candidates)},
                'sgd': {'obj': phase1_result_obj if phase1_name == "ZO-SGD" else phase2_result_obj, 
                        'evals': phase1_evals if phase1_name == "ZO-SGD" else phase2_evals},
                'cgd': {'obj': phase1_result_obj if phase1_name == "ZO-CGD" else phase2_result_obj,
                        'evals': phase1_evals if phase1_name == "ZO-CGD" else phase2_evals}
            },
            'phase_history': self.phase_history,
            'config': {
                'candidates': self.n_initial_candidates,
                'sgd_iterations': self.sgd_iterations,
                'cgd_iterations': self.cgd_iterations,
                'sgd_K': self.sgd_K,
                'sgd_lr': self.sgd_lr,
                'sgd_mu': self.sgd_mu,
                'cgd_lr': self.cgd_lr,
                'cgd_mu': self.cgd_mu,
                'sampling': self.sampling_method,
                'mode': self.mode,
                'seed': self.seed
            }
        }
        
        return best_params, best_obj, summary
    
    def _generate_candidates(self, bounds: np.ndarray) -> np.ndarray:
        """Generate initial candidates using specified sampling method"""
        n = self.n_initial_candidates
        d = 10
        
        if self.sampling_method == 'lhs':
            sampler = qmc.LatinHypercube(d=d, seed=self.seed)
            unit_samples = sampler.random(n)
        elif self.sampling_method == 'sobol':
            sampler = qmc.Sobol(d=d, scramble=True, seed=self.seed)
            unit_samples = sampler.random(n)
        elif self.sampling_method == 'halton':
            sampler = qmc.Halton(d=d, scramble=True, seed=self.seed)
            unit_samples = sampler.random(n)
        elif self.sampling_method == 'hybrid':
            # 70% LHS + 30% Gaussian around known good point
            n_lhs = int(0.7 * n)
            n_gaussian = n - n_lhs
            
            sampler_lhs = qmc.LatinHypercube(d=d, seed=self.seed)
            unit_samples_lhs = sampler_lhs.random(n_lhs)
            
            # Known good starting point in unit space
            known_good = np.array([1.0, 5.0, 1.0, 10.0, 2.0, 4.0, 5.0, 10.0, 10.0, 5.0])
            known_good_unit = (known_good - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
            
            rng = np.random.RandomState(self.seed + 1)
            unit_samples_gaussian = rng.normal(loc=known_good_unit, scale=0.1, size=(n_gaussian, d))
            unit_samples_gaussian = np.clip(unit_samples_gaussian, 0, 1)
            
            unit_samples = np.vstack([unit_samples_lhs, unit_samples_gaussian])
        else:
            raise ValueError(f"Unknown sampling method: {self.sampling_method}")
        
        # Scale to parameter bounds
        candidates = qmc.scale(unit_samples, bounds[:, 0], bounds[:, 1])
        
        return candidates
    
    def _run_sgd_phase(self,
                      start_params: np.ndarray,
                      objective_func,
                      bounds: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Run ZO-SGD phase
        
        Returns:
        --------
        best_params : np.ndarray
            Best parameters found during SGD
        best_obj : float
            Best objective value found during SGD
        evals : int
            Number of evaluations used
        """
        d = len(start_params)
        current_params = start_params.copy()
        current_obj = objective_func(current_params.tolist())
        
        # Track best value and best parameters
        best_obj = current_obj
        best_params = current_params.copy()
        
        lr = self.sgd_lr
        mu = self.sgd_mu
        phase_evals = 1  # Count initial evaluation
        self.total_evaluations += 1
        
        # QMC sampler for low-discrepancy directions
        qmc_sampler = QMCDirectionSampler(d, dist='qmc_sphere', seed=self.seed)
        
        for epoch in range(self.sgd_iterations):
            # Estimate gradient
            grad, n_evals = zo_sgd_gradient_estimate(
                current_params,
                objective_func,
                K=self.sgd_K,
                mu=mu,
                bounds=bounds,
                dist='qmc_sphere',
                mode='two_point',
                qmc_sampler=qmc_sampler
            )
            
            phase_evals += n_evals
            self.total_evaluations += n_evals
            
            # Update parameters
            next_params = current_params + lr * grad
            next_params = apply_bounds_10param(next_params, bounds)
            
            # Evaluate new point
            next_obj = objective_func(next_params.tolist())
            phase_evals += 1
            self.total_evaluations += 1
            
            # Accept step
            improvement = next_obj - current_obj
            current_params = next_params
            current_obj = next_obj
            
            # Update best value and parameters
            if current_obj > best_obj:
                best_obj = current_obj
                best_params = current_params.copy()
            
            # Track history - record BEST objective value
            self.phase_history['sgd']['epochs'].append(epoch)
            self.phase_history['sgd']['evaluations'].append(self.total_evaluations)
            self.phase_history['sgd']['objectives'].append(best_obj)
            
            # Decay lr and mu
            lr *= 0.95
            mu *= 0.95
            
            # Print all epochs with current and best value
            print(f"  Epoch {epoch+1:3d}/{self.sgd_iterations}: current={current_obj:8.4f}, "
                  f"best={best_obj:8.4f}, Δ={improvement:+.4f}, lr={lr:.4f}, μ={mu:.4f}")
        
        # Return best parameters and best objective
        return best_params, best_obj, phase_evals
    
    def _run_cgd_phase(self,
                      start_params: np.ndarray,
                      objective_func,
                      bounds: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Run ZO-CGD phase using coordinate gradient descent
        
        Returns:
        --------
        best_params : np.ndarray
            Best parameters after CGD
        best_obj : float
            Best objective value
        evals : int
            Number of evaluations used
        """
        current_params = start_params.copy()
        current_obj = objective_func(current_params.tolist())
        
        # Track best value and best parameters
        best_obj = current_obj
        best_params = current_params.copy()
        
        lr = self.cgd_lr
        mu = self.cgd_mu
        phase_evals = 1  # Count initial evaluation
        self.total_evaluations += 1
        
        for epoch in range(self.cgd_iterations):
            # Compute coordinate-wise gradient (2*10 = 20 evaluations)
            grad = coordinate_wise_zo_gradient_10param(
                current_params,
                mu,
                objective_func,
                bounds
            )
            
            phase_evals += 20  # CGD uses 20 evals per epoch (2*10 params)
            self.total_evaluations += 20
            
            # Update parameters
            next_params = current_params + lr * grad
            next_params = apply_bounds_10param(next_params, bounds)
            
            # Evaluate new point
            next_obj = objective_func(next_params.tolist())
            phase_evals += 1
            self.total_evaluations += 1
            
            # Accept step
            improvement = next_obj - current_obj
            current_params = next_params
            current_obj = next_obj
            
            # Update best value and parameters
            if current_obj > best_obj:
                best_obj = current_obj
                best_params = current_params.copy()
            
            # Track history - record BEST objective value
            self.phase_history['cgd']['epochs'].append(epoch)
            self.phase_history['cgd']['evaluations'].append(self.total_evaluations)
            self.phase_history['cgd']['objectives'].append(best_obj)
            
            # Decay lr and mu
            lr *= 0.95
            mu *= 0.95
            
            # Print all epochs with current and best value
            print(f"  Epoch {epoch+1:3d}/{self.cgd_iterations}: current={current_obj:8.4f}, "
                  f"best={best_obj:8.4f}, Δ={improvement:+.4f}, lr={lr:.4f}, μ={mu:.4f}")
        
        # Return best parameters and best objective
        return best_params, best_obj, phase_evals


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ZOAF: ZO-SGD followed by ZO-CGD for 10-parameter amplifier',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--objective',
                        choices=['gain', 'bandwidth', 'gbp', 'power_efficiency', 'flatness', 'stability'],
                        default='gain',
                        help='Optimization objective')
    parser.add_argument('--candidates', type=int, default=10,
                        help='Number of initial sampling points')
    parser.add_argument('--sgd_iterations', type=int, default=10,
                        help='Number of ZO-SGD iterations (Phase 1 in mode 0)')
    parser.add_argument('--cgd_iterations', type=int, default=10,
                        help='Number of ZO-CGD iterations (Phase 2 in mode 0)')
    parser.add_argument('--sgd_K', type=int, default=5,
                        help='Number of random directions for ZO-SGD')
    parser.add_argument('--sgd_lr', type=float, default=0.1,
                        help='Initial learning rate for ZO-SGD')
    parser.add_argument('--sgd_mu', type=float, default=0.1,
                        help='Initial perturbation scale for ZO-SGD')
    parser.add_argument('--cgd_lr', type=float, default=0.05,
                        help='Initial learning rate for ZO-CGD')
    parser.add_argument('--cgd_mu', type=float, default=0.3,
                        help='Initial perturbation scale for ZO-CGD')
    parser.add_argument('--sampling',
                        choices=['lhs', 'sobol', 'halton', 'hybrid'],
                        default='hybrid',
                        help='Initial sampling method')
    parser.add_argument('--mode', type=int, default=0, choices=[0, 1],
                        help='Optimization mode: 0=SGD→CGD (default), 1=CGD→SGD')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--save', action='store_true',
                        help='Save results to JSON')
    
    args = parser.parse_args()
    
    print('=' * 80)
    print('ZO-HYBRID: Sequential ZO-SGD → ZO-CGD or ZO-CGD → ZO-SGD')
    print('10-Parameter Multi-Stage Amplifier Optimization')
    print('=' * 80)
    print(f'Time: {datetime.now().isoformat()}')
    print(f'Objective: {args.objective}')
    print(f'Mode: {args.mode} ({"SGD→CGD" if args.mode == 0 else "CGD→SGD"})')
    print(f'Strategy: {args.sgd_iterations} SGD iters, {args.cgd_iterations} CGD iters')
    print('=' * 80)
    
    # Define bounds for 10 parameters
    # R1-R8: [0.1, 100] kOhm
    # C1-C2: [0.1, 100] nF
    bounds = np.array([
        [0.1, 100.0],  # R1
        [0.1, 100.0],  # R2
        [0.1, 100.0],  # R3
        [0.1, 100.0],  # R4
        [0.1, 100.0],  # R5
        [0.1, 100.0],  # R6
        [0.1, 100.0],  # R7
        [0.1, 100.0],  # R8
        [0.1, 100.0],  # C1
        [0.1, 100.0],  # C2
    ])
    
    # Select objective
    objectives = {
        'gain': simulate_multi_stage_amplifier_gain,
        'bandwidth': simulate_multi_stage_bandwidth,
        'gbp': simulate_multi_stage_gbp,
        'power_efficiency': simulate_multi_stage_power_efficiency,
        'flatness': simulate_multi_stage_flatness,
        'stability': simulate_multi_stage_stability_margin,
    }
    objective_func = objectives[args.objective]
    
    # Create hybrid optimizer
    optimizer = ZOAF10ParamOptimizer(
        n_initial_candidates=args.candidates,
        sgd_iterations=args.sgd_iterations,
        cgd_iterations=args.cgd_iterations,
        sgd_K=args.sgd_K,
        sgd_lr=args.sgd_lr,
        sgd_mu=args.sgd_mu,
        cgd_lr=args.cgd_lr,
        cgd_mu=args.cgd_mu,
        sampling_method=args.sampling,
        mode=args.mode,
        seed=args.seed
    )
    
    # Run optimization
    best_params, best_obj, summary = optimizer.optimize(
        objective_func=objective_func,
        objective_name=args.objective,
        bounds=bounds
    )
    
    # Print best parameters
    print("\nBest Parameters:")
    param_names = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'C1', 'C2']
    units = ['kΩ']*8 + ['nF']*2
    for name, val, unit in zip(param_names, best_params, units):
        print(f"  {name}: {val:.4f} {unit}")
    
    # Save results
    if args.save:
        summary['objective'] = args.objective
        summary['algorithm'] = f'ZOAF (Mode {args.mode})'
        summary['param_names'] = param_names
        
        filename = f'zo_hybrid_10param_{args.objective}_mode{args.mode}_result.json'
        with open(filename, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f'\nResults saved to: {filename}')
    
    print('\n' + '=' * 80)


if __name__ == '__main__':
    main()
