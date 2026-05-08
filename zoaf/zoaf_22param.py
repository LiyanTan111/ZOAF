#!/usr/bin/env python3
"""
ZOAF: Sequential combination of ZO-SGD and ZO-CGD for 22-parameter amplifier
混合零阶优化：先用 ZO-SGD 快速探索，再用 ZO-CGD 精细优化

Strategy:
Mode 0 (default): SGD → CGD
1. Phase 1 (ZO-SGD): Fast exploration with stochastic gradient descent
   - Uses K random directions per iteration
   - Good for rough optimization and escaping local minima
   
2. Phase 2 (ZO-CGD): Fine-tuning with coordinate gradient descent
   - Uses all 22 coordinate directions per iteration
   - Better for precise optimization near optimum

Mode 1: CGD → SGD (reverse order)
1. Phase 1 (ZO-CGD): Coordinate-wise gradient descent
   - Systematic exploration of each dimension
   
2. Phase 2 (ZO-SGD): Stochastic gradient descent
   - Broader exploration with random directions

Usage:
  python zoaf_22param.py --objective ripple --sgd_iterations 10 --cgd_iterations 10 --mode 0
  python zoaf_22param.py --objective peaking --sgd_iterations 15 --cgd_iterations 5 --mode 1 --save
"""

import argparse
import numpy as np
import time
from datetime import datetime
from typing import Tuple, List, Dict, Any

from circuits.circuit_22param.circuit_simulation import (
    simulate_circuit,
    extract_metrics,
    default_params,
    get_optimizable_params,
    params_to_pyspice,
    param_bounds
)

# Import ZO-SGD components
from zoaf._zo_sgd_22param import (
    apply_bounds_22param,
    zo_sgd_gradient_estimate,
    QMCDirectionSampler,
    CosineAnnealingScheduler,
    ZOSGD22ParamOptimizer,
    objective_gain_22param,
    objective_bandwidth_22param,
    objective_gbp_22param,
    objective_flatness_22param,
    objective_ripple_22param,
    objective_peaking_22param,
    objective_overshoot_22param,
    objective_load_sensitivity_22param
)


class ZOAFOptimizer:
    """
    Hybrid optimizer: ZO-SGD followed by ZO-CGD (mode 0) or ZO-CGD followed by ZO-SGD (mode 1)
    
    Mode 0 (default): SGD → CGD
    1. Initial sampling: Generate candidates using quasi-random sequences
    2. Phase 1 (ZO-SGD): Stochastic gradient descent with K random directions
    3. Phase 2 (ZO-CGD): Coordinate gradient descent with all dimensions
    4. Return best result from entire optimization
    
    Mode 1: CGD → SGD (reverse order)
    1. Initial sampling: Generate candidates using quasi-random sequences
    2. Phase 1 (ZO-CGD): Coordinate gradient descent with all dimensions
    3. Phase 2 (ZO-SGD): Stochastic gradient descent with K random directions
    4. Return best result from entire optimization
    """
    
    def __init__(self,
                 n_initial_candidates: int = 10,
                 sgd_iterations: int = 10,
                 cgd_iterations: int = 10,
                 sgd_K: int = 8,
                 sgd_lr: float = 0.1,
                 sgd_mu: float = 0.05,
                 cgd_lr: float = 0.05,
                 cgd_mu: float = 0.3,
                 sampling_method: str = 'hybrid',
                 mode: int = 0,
                 seed: int = 42):
        """
        Initialize hybrid optimizer
        
        Parameters:
        -----------
        n_initial_candidates : int
            Number of initial sampling points
        sgd_iterations : int
            Number of ZO-SGD iterations (Phase 1)
        cgd_iterations : int
            Number of ZO-CGD iterations (Phase 2)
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
                param_names: List[str],
                bounds: np.ndarray) -> Tuple[np.ndarray, float, Dict]:
        """
        Run hybrid optimization: Mode 0 (SGD→CGD) or Mode 1 (CGD→SGD)
        
        Returns:
        --------
        best_params : np.ndarray
            Best parameters found
        best_obj : float
            Best objective value
        summary : dict
            Optimization summary with phase-by-phase history
        """
        start_time = time.time()
        d = len(param_names)
        
        mode_desc = "ZO-SGD → ZO-CGD" if self.mode == 0 else "ZO-CGD → ZO-SGD"
        
        print("\n" + "=" * 80)
        print(f"ZO-HYBRID OPTIMIZATION: {mode_desc} (Mode {self.mode})")
        print("=" * 80)
        print(f"Objective: {objective_name}")
        print(f"Parameters: {d}")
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
        
        candidates = self._generate_candidates(param_names, bounds)
        candidate_objs = []
        
        for i, candidate in enumerate(candidates):
            obj = objective_func(candidate)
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
            phase1_func = self._run_sgd_phase
            phase2_func = self._run_cgd_phase
        else:
            # Mode 1: CGD → SGD (reverse)
            phase1_name, phase2_name = "ZO-CGD", "ZO-SGD"
            phase1_func = self._run_cgd_phase
            phase2_func = self._run_sgd_phase
        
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
                phase1_start_params, objective_func, objective_name, param_names, bounds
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
                phase2_start_params, objective_func, objective_name, param_names, bounds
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
            'best_phase': best_phase,
            'total_evaluations': self.total_evaluations,
            'total_time': elapsed_time,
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
    
    def _generate_candidates(self, param_names: List[str], bounds: np.ndarray) -> np.ndarray:
        """Generate initial candidates using specified sampling method"""
        from scipy.stats import qmc
        
        n = self.n_initial_candidates
        d = len(param_names)
        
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
            # 70% LHS + 30% Gaussian around default
            n_lhs = int(0.7 * n)
            n_gaussian = n - n_lhs
            
            sampler_lhs = qmc.LatinHypercube(d=d, seed=self.seed)
            unit_samples_lhs = sampler_lhs.random(n_lhs)
            
            # Use midpoint of bounds as reference (default_params uses PySpice units)
            midpoint = (bounds[:, 0] + bounds[:, 1]) / 2.0
            midpoint_unit = np.full(d, 0.5)  # Midpoint in unit space
            
            rng = np.random.RandomState(self.seed + 1)
            unit_samples_gaussian = rng.normal(loc=midpoint_unit, scale=0.1, size=(n_gaussian, d))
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
        params : np.ndarray
            Best parameters found during SGD (not necessarily the last point)
        obj : float
            Best objective value found during SGD
        evals : int
            Number of evaluations used
        """
        d = len(start_params)
        current_params = start_params.copy()
        current_obj = objective_func(current_params)
        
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
            next_params = apply_bounds_22param(next_params, bounds)
            
            # Evaluate new point
            next_obj = objective_func(next_params)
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
            
            # Track history - record BEST objective value at this evaluation
            self.phase_history['sgd']['epochs'].append(epoch)
            self.phase_history['sgd']['evaluations'].append(self.total_evaluations)
            self.phase_history['sgd']['objectives'].append(best_obj)  # Changed: record best instead of current
            
            # Decay lr and mu
            lr *= 0.95
            mu *= 0.95
            
            # Print all epochs with current and best value
            print(f"  Epoch {epoch+1:3d}/{self.sgd_iterations}: current={current_obj:8.4f}, "
                  f"best={best_obj:8.4f}, Δ={improvement:+.4f}, lr={lr:.4f}, μ={mu:.4f}")
        
        # Return best parameters and best objective (not current)
        return best_params, best_obj, phase_evals
    
    def _run_cgd_phase(self,
                      start_params: np.ndarray,
                      objective_func,
                      objective_name: str,
                      param_names: List[str],
                      bounds: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Run ZO-CGD phase using coordinate gradient descent
        
        This manually implements CGD iterations from the SGD endpoint.
        
        Returns:
        --------
        params : np.ndarray
            Best parameters after CGD
        obj : float
            Best objective value
        evals : int
            Number of evaluations used
        """
        from zoaf._objectives_22param import coordinate_wise_zo_gradient_22param, apply_bounds_22param
        
        current_params = start_params.copy()
        current_obj = objective_func(current_params)
        
        # Track best value and best parameters
        best_obj = current_obj
        best_params = current_params.copy()
        
        lr = self.cgd_lr
        mu = self.cgd_mu
        phase_evals = 1  # Count initial evaluation
        self.total_evaluations += 1
        
        for epoch in range(self.cgd_iterations):
            # Compute coordinate-wise gradient (2*22 = 44 evaluations)
            grad = coordinate_wise_zo_gradient_22param(
                current_params,
                mu,
                objective_func
            )
            
            phase_evals += 44  # CGD uses 44 evals per epoch (2*22 params)
            self.total_evaluations += 44
            
            # Update parameters
            next_params = current_params + lr * grad
            next_params = apply_bounds_22param(next_params)
            
            # Evaluate new point
            next_obj = objective_func(next_params)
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
            
            # Track history - record BEST objective value at this evaluation
            self.phase_history['cgd']['epochs'].append(epoch)
            self.phase_history['cgd']['evaluations'].append(self.total_evaluations)
            self.phase_history['cgd']['objectives'].append(best_obj)  # Changed: record best instead of current
            
            # Decay lr and mu
            lr *= 0.95
            mu *= 0.95
            
            # Print all epochs with current and best value
            print(f"  Epoch {epoch+1:3d}/{self.cgd_iterations}: current={current_obj:8.4f}, "
                  f"best={best_obj:8.4f}, Δ={improvement:+.4f}, lr={lr:.4f}, μ={mu:.4f}")
        
        # Return best parameters and best objective (not current)
        return best_params, best_obj, phase_evals


def plot_hybrid_convergence(summary: Dict, objective_name: str):
    """
    Plot convergence history showing all three phases with BEST values
    
    Parameters:
    -----------
    summary : dict
        Optimization summary with phase_history
    objective_name : str
        Name of objective for labeling
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available, skipping plot")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'ZOAF Convergence: {objective_name.upper()} (Best Values)', 
                 fontsize=14, fontweight='bold')
    
    history = summary['phase_history']
    
    # Plot 1: Best Objective vs Evaluations
    # Sampling phase - compute best-so-far
    if history['sampling']['evaluations']:
        sampling_objs = history['sampling']['objectives']
        sampling_evals = history['sampling']['evaluations']
        sampling_best = []
        current_best = -np.inf
        for obj in sampling_objs:
            current_best = max(current_best, obj)
            sampling_best.append(current_best)
        
        ax1.scatter(sampling_evals, sampling_best,
                   color='gray', alpha=0.5, s=30, label='Sampling', marker='o')
    
    # SGD phase - already contains best values after our changes
    if history['sgd']['evaluations']:
        ax1.plot(history['sgd']['evaluations'], 
                history['sgd']['objectives'],  # Now contains best values
                'o-', color='#1f77b4', linewidth=2, markersize=5,
                label='ZO-SGD', markeredgecolor='white', markeredgewidth=0.5)
    
    # CGD phase - already contains best values after our changes
    if history['cgd']['evaluations']:
        ax1.plot(history['cgd']['evaluations'], 
                history['cgd']['objectives'],  # Now contains best values
                's-', color='#ff7f0e', linewidth=2, markersize=5,
                label='ZO-CGD', markeredgecolor='white', markeredgewidth=0.5)
    
    ax1.set_xlabel('Function Evaluations', fontsize=11, fontweight='bold')
    ax1.set_ylabel(f'{objective_name.upper()} (Best)', fontsize=11, fontweight='bold')
    ax1.set_title('Best Objective vs Evaluations', fontsize=12)
    ax1.legend(fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Phase comparison (bar chart)
    phases = ['Sampling', 'ZO-SGD', 'ZO-CGD']
    phase_keys = ['sampling', 'sgd', 'cgd']
    colors = ['gray', '#1f77b4', '#ff7f0e']
    
    objs = [summary['phase_results'][key]['obj'] for key in phase_keys]
    evals = [summary['phase_results'][key]['evals'] for key in phase_keys]
    
    x = np.arange(len(phases))
    width = 0.35
    
    ax2_twin = ax2.twinx()
    
    bars1 = ax2.bar(x - width/2, objs, width, label='Best Objective', color=colors, alpha=0.7)
    bars2 = ax2_twin.bar(x + width/2, evals, width, label='Evaluations', color='lightblue', alpha=0.7)
    
    ax2.set_xlabel('Optimization Phase', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Objective Value', fontsize=11, fontweight='bold', color='black')
    ax2_twin.set_ylabel('Evaluations Used', fontsize=11, fontweight='bold', color='blue')
    ax2.set_title('Phase Performance Summary', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phases)
    ax2.tick_params(axis='y', labelcolor='black')
    ax2_twin.tick_params(axis='y', labelcolor='blue')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}',
                     ha='center', va='bottom', fontsize=9, color='blue')
    
    # Combined legend
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    filename = f'zo_hybrid_{objective_name}_convergence.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'\nConvergence plot saved to: {filename}')
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='ZOAF: ZO-SGD followed by ZO-CGD for 22-parameter amplifier',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--objective',
                        choices=['gain', 'bandwidth', 'gbp', 'flatness', 
                                'ripple', 'peaking', 'overshoot', 'load_sensitivity'],
                        default='gain',
                        help='Optimization objective')
    parser.add_argument('--candidates', type=int, default=10,
                        help='Number of initial sampling points')
    parser.add_argument('--sgd_iterations', type=int, default=10,
                        help='Number of ZO-SGD iterations (Phase 1)')
    parser.add_argument('--cgd_iterations', type=int, default=10,
                        help='Number of ZO-CGD iterations (Phase 2)')
    parser.add_argument('--sgd_K', type=int, default=8,
                        help='Number of random directions for ZO-SGD')
    parser.add_argument('--sgd_lr', type=float, default=0.1,
                        help='Initial learning rate for ZO-SGD')
    parser.add_argument('--sgd_mu', type=float, default=0.05,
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
    parser.add_argument('--plot', action='store_true',
                        help='Plot convergence history')
    
    args = parser.parse_args()
    
    print('=' * 80)
    print('ZO-HYBRID: Sequential ZO-SGD → ZO-CGD or ZO-CGD → ZO-SGD')
    print('22-Parameter Amplifier Optimization')
    print('=' * 80)
    print(f'Time: {datetime.now().isoformat()}')
    print(f'Objective: {args.objective}')
    print(f'Mode: {args.mode} ({"SGD→CGD" if args.mode == 0 else "CGD→SGD"})')
    print(f'Strategy: {args.sgd_iterations} SGD iters, {args.cgd_iterations} CGD iters')
    print('=' * 80)
    
    # Get parameter info
    param_names = get_optimizable_params()
    bounds = np.array([param_bounds[name] for name in param_names])
    
    # Select objective
    objectives = {
        'gain': objective_gain_22param,
        'bandwidth': objective_bandwidth_22param,
        'gbp': objective_gbp_22param,
        'flatness': objective_flatness_22param,
        'ripple': objective_ripple_22param,
        'peaking': objective_peaking_22param,
        'overshoot': objective_overshoot_22param,
        'load_sensitivity': objective_load_sensitivity_22param
    }
    objective_func = objectives[args.objective]
    
    # Create hybrid optimizer
    optimizer = ZOAFOptimizer(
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
        param_names=param_names,
        bounds=bounds
    )
    
    # Plot convergence
    if args.plot:
        plot_hybrid_convergence(summary, args.objective)
    
    # Save results
    if args.save:
        import json
        import os
        
        # Determine the comparison_results directory based on objective
        if args.objective in ['ripple', 'flatness']:
            results_dir = 'comparison_results_ripple'
        elif args.objective in ['peaking', 'overshoot']:
            results_dir = 'comparison_results_peaking'
        else:
            # For other objectives (gain, bandwidth, gbp, load_sensitivity), save to current dir
            results_dir = '.'
        
        # Create directory if it doesn't exist
        if results_dir != '.':
            os.makedirs(results_dir, exist_ok=True)
        
        out = {
            'objective': args.objective,
            'best_value': float(best_obj),
            'best_phase': summary['best_phase'],
            'best_params': best_params.tolist() if hasattr(best_params, 'tolist') else best_params,
            'param_names': param_names,
            'time_sec': summary['total_time'],  # Changed key name for consistency
            'total_evaluations': summary['total_evaluations'],
            'algorithm': 'ZOAF (SGD→CGD)',
            'phase_results': summary['phase_results'],
            'phase_history': summary['phase_history'],  # Add full phase_history for notebook plotting
            'config': summary['config']
        }
        
        # Construct filename
        if results_dir != '.':
            filename = os.path.join(results_dir, f'zo_hybrid_{args.objective}_result.json')
        else:
            filename = f'zo_hybrid_{args.objective}_result.json'
        
        with open(filename, 'w') as f:
            json.dump(out, f, indent=2)
        
        print(f'\nResults saved to: {filename}')
        if results_dir != '.':
            print(f'  → Saved in {results_dir}/ folder for algorithm comparison')
    
    print('\n' + '=' * 80)


if __name__ == '__main__':
    main()
