#!/usr/bin/env python3
"""
CMA-ES (Covariance Matrix Adaptation Evolution Strategy) for Multi-Stage Amplifier

Algorithm:
    Evolutionary strategy with covariance matrix adaptation that approximates 
    the inverse Hessian matrix with a covariance matrix. Adopts a Gaussian 
    distribution to generate a population around the current center.

Features:
    - Adaptive step-size control (σ adaptation)
    - Covariance matrix adaptation (C update)
    - Rank-μ update with weighted recombination
    - Support for multiple objectives from multi_stage_amplifier_simulation
    - Fair comparison setup with GP-BO and ZO (same evaluation budget: 300)

Usage:
    python CMAES.py --objective gain
    python CMAES.py --objective gbp --popsize 20
    python CMAES.py --objective stability --sigma0 0.3
    python CMAES.py --objective bandwidth --max_iter 50
"""

import numpy as np
import argparse
import time
import sys
import os
import matplotlib.pyplot as plt
import warnings
from multiprocessing import Pool
from functools import partial
warnings.filterwarnings('ignore')

# (10-param objective imports stripped — CMAES algorithm only)

def evaluate_helper(x_norm, bounds, objective_fn):
    """Helper function for parallel evaluation"""
    # Denormalize
    bounds_min = bounds[:, 0]
    bounds_max = bounds[:, 1]
    x = x_norm * (bounds_max - bounds_min) + bounds_min
    
    # Evaluate
    f_max = objective_fn(x.tolist())
    return -f_max  # Negate for minimization

class CMAES:
    """CMA-ES optimizer with covariance matrix adaptation"""
    
    def __init__(self, objective_fn, bounds, popsize=None, sigma0=0.3, verbose=True):
        """
        Initialize CMA-ES optimizer
        
        Args:
            objective_fn: Objective function to MAXIMIZE (will be converted to minimize)
            bounds: List of (min, max) tuples for each dimension
            popsize: Population size λ (default: 4 + floor(3*ln(d)))
            sigma0: Initial step-size (default: 0.3, relative to bounds)
            verbose: Print progress information
        """
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.verbose = verbose
        
        # We'll work in normalized [0, 1] space internally
        self.bounds_min = self.bounds[:, 0]
        self.bounds_max = self.bounds[:, 1]
        self.bounds_range = self.bounds_max - self.bounds_min
        
        # Population size
        if popsize is None:
            self.popsize = int(4 + np.floor(3 * np.log(self.dim)))  # λ
        else:
            self.popsize = popsize
        
        # Selection
        self.mu = int(self.popsize / 2)  # Number of parents
        
        # Recombination weights (logarithmic)
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights /= np.sum(self.weights)  # Normalize to sum to 1
        self.mu_eff = 1.0 / np.sum(self.weights**2)  # Variance-effective size
        
        # Step-size control parameters
        self.sigma = sigma0  # Initial step-size
        self.cs = (self.mu_eff + 2) / (self.dim + self.mu_eff + 5)
        self.ds = 1 + 2 * max(0, np.sqrt((self.mu_eff - 1) / (self.dim + 1)) - 1) + self.cs
        self.ENN = np.sqrt(self.dim) * (1 - 1/(4*self.dim) + 1/(21*self.dim**2))  # E||N(0,I)||
        
        # Covariance matrix adaptation parameters
        self.cc = (4 + self.mu_eff/self.dim) / (self.dim + 4 + 2*self.mu_eff/self.dim)
        self.c1 = 2 / ((self.dim + 1.3)**2 + self.mu_eff)  # Rank-one update
        self.cmu = min(1 - self.c1, 2 * (self.mu_eff - 2 + 1/self.mu_eff) / ((self.dim + 2)**2 + self.mu_eff))
        
        # Initialize distribution
        # Start at center of search space in normalized coordinates
        self.mean = 0.5 * np.ones(self.dim)
        self.C = np.eye(self.dim)  # Covariance matrix

        # Initialize evolution paths and state (also reset by set_initial_mean)
        self.ps = np.zeros(self.dim)   # Evolution path for σ
        self.pc = np.zeros(self.dim)   # Evolution path for C

        # Eigendecomposition
        self.B = np.eye(self.dim)      # Eigenvectors
        self.D = np.ones(self.dim)     # Sqrt of eigenvalues
        self.BD = self.B * self.D      # B * D for sampling
        self.C_inv_sqrt = np.eye(self.dim)  # C^{-1/2} for path update

        # History tracking
        self.history = {
            'iterations': [],
            'best_values': [],
            'mean_values': [],
            'sigma_values': [],
            'eval_times': [],
            'best_params': []
        }

        # Best solution tracking
        self.best_x = None
        self.best_f = np.inf  # We minimize internally

        # Evaluation counter
        self.n_evals = 0

    def set_initial_mean(self, initial_params):
        """
        Set the initial mean from a parameter vector (in real bounds).
        Useful for warm-starting CMA-ES from a good initial guess.
        """
        # Normalize to [0, 1]
        normalized_mean = (initial_params - self.bounds_min) / self.bounds_range
        # Clip to ensure it's valid
        self.mean = np.clip(normalized_mean, 0.0, 1.0)
        if self.verbose:
            print(f"CMA-ES Initial Mean set from provided parameters.")
        self.ps = np.zeros(self.dim)  # Evolution path for σ
        self.pc = np.zeros(self.dim)  # Evolution path for C
        
        # Eigendecomposition (will be updated)
        self.B = np.eye(self.dim)  # Eigenvectors
        self.D = np.ones(self.dim)  # Sqrt of eigenvalues
        self.BD = self.B * self.D  # B * D for sampling
        self.C_inv_sqrt = np.eye(self.dim)  # C^{-1/2} for path update
        
        # History tracking
        self.history = {
            'iterations': [],
            'best_values': [],
            'mean_values': [],
            'sigma_values': [],
            'eval_times': [],
            'best_params': []
        }
        
        # Best solution tracking
        self.best_x = None
        self.best_f = np.inf  # We minimize internally
        
        # Evaluation counter
        self.n_evals = 0
    
    def _normalize(self, x):
        """Normalize x from original bounds to [0, 1]"""
        return (x - self.bounds_min) / self.bounds_range
    
    def _denormalize(self, x_norm):
        """Denormalize x from [0, 1] to original bounds"""
        return self.bounds_min + x_norm * self.bounds_range
    
    def _clip_to_bounds(self, x_norm):
        """Clip normalized x to [0, 1]"""
        return np.clip(x_norm, 0, 1)
    
    def _evaluate(self, x_norm):
        """Evaluate objective function (convert maximization to minimization)"""
        x = self._denormalize(x_norm)
        f_max = self.objective_fn(x.tolist())
        f_min = -f_max  # Negate for minimization
        self.n_evals += 1
        
        # Track best
        if f_min < self.best_f:
            self.best_f = f_min
            self.best_x = x.copy()
        
        return f_min
    
    def _update_eigensystem(self):
        """Update eigendecomposition of C: C = B D^2 B^T"""
        # Symmetrize C (numerical stability)
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        
        # Sort by eigenvalues (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Ensure positive eigenvalues (numerical stability)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        
        self.D = np.sqrt(eigenvalues)
        self.B = eigenvectors
        self.BD = self.B * self.D
        
        # Compute C^{-1/2} = B D^{-1} B^T
        D_inv = 1.0 / self.D
        self.C_inv_sqrt = self.B @ np.diag(D_inv) @ self.B.T
    
    def optimize(self, max_iter=None, max_evals=300):
        """
        Run CMA-ES optimization
        
        Args:
            max_iter: Maximum number of iterations (default: auto-calculated from max_evals)
            max_evals: Maximum number of function evaluations (default: 300)
        
        Returns:
            best_x: Best parameters found
            best_f: Best objective value (converted back to maximization)
        """
        # Calculate max iterations if not provided
        if max_iter is None:
            max_iter = int(np.ceil(max_evals / self.popsize))
        
        if self.verbose:
            print(f"Starting CMA-ES Optimization")
            obj_name = getattr(self.objective_fn, '__name__', 'Custom Function')
            if hasattr(self.objective_fn, 'func'): # Handle partials
                obj_name = getattr(self.objective_fn.func, '__name__', 'Custom Function')
            print(f"Objective: {obj_name}")
            print(f"Dimensions: {self.dim}")
            print(f"Population size (λ): {self.popsize}")
            print(f"Parents (μ): {self.mu}")
            print(f"Max iterations: {max_iter}")
            print(f"Max evaluations: {max_evals}")
            print(f"Initial σ: {self.sigma:.4f}")
            print("="*60)
            print(f"  {'Iter':>5s} {'BestSoFar':>12s} {'CurrentBest':>12s} {'Sigma':>10s} {'Evals':>8s}")
            print(f"  {'-'*5} {'-'*12} {'-'*12} {'-'*10} {'-'*8}")
        
        for iteration in range(max_iter):
            iter_start = time.time()
            
            # Check evaluation budget
            if self.n_evals >= max_evals:
                if self.verbose:
                    print(f"\nReached evaluation budget ({max_evals})")
                break
            
            # 1) Sample population
            population = []  # Normalized coordinates
            y_samples = []   # Mutation vectors
            
            for k in range(self.popsize):
                # Sample z ~ N(0, I)
                z = np.random.randn(self.dim)
                
                # Transform: y = B D z
                y = self.BD @ z
                
                # Generate candidate: x = m + σ * y
                x_norm = self.mean + self.sigma * y
                
                # Clip to bounds
                x_norm = self._clip_to_bounds(x_norm)
                
                population.append(x_norm)
                y_samples.append(y)
            
            population = np.array(population)
            y_samples = np.array(y_samples)
            
            # 2) Evaluate population (serial — objective_fn may be a closure)
            eval_start = time.time()
            fitness = np.array([
                evaluate_helper(x_norm, bounds=self.bounds, objective_fn=self.objective_fn)
                for x_norm in population
            ])
            self.n_evals += self.popsize
            
            # Update best found
            min_idx = np.argmin(fitness)
            if fitness[min_idx] < self.best_f:
                self.best_f = fitness[min_idx]
                # Denormalize to get best_x
                self.best_x = self._denormalize(population[min_idx])
            
            eval_time = time.time() - eval_start
            
            # 3) Selection and recombination
            # Sort by fitness (ascending, since we minimize)
            idx_sorted = np.argsort(fitness)
            
            # Select top μ
            y_selected = y_samples[idx_sorted[:self.mu]]
            
            # Weighted mean of mutation vectors
            y_mean = np.sum(self.weights[:, np.newaxis] * y_selected, axis=0)
            
            # Update mean
            m_old = self.mean.copy()
            self.mean = self.mean + self.sigma * y_mean
            self.mean = self._clip_to_bounds(self.mean)
            
            # 4) Step-size control (σ adaptation)
            # Update evolution path for σ (whitened)
            self.ps = (1 - self.cs) * self.ps + \
                      np.sqrt(self.cs * (2 - self.cs) * self.mu_eff) * (self.C_inv_sqrt @ y_mean)
            
            # Update σ
            norm_ps = np.linalg.norm(self.ps)
            self.sigma *= np.exp((self.cs / self.ds) * (norm_ps / self.ENN - 1))
            
            # Clip σ to reasonable range
            self.sigma = np.clip(self.sigma, 1e-10, 1.0)
            
            # 5) Covariance matrix adaptation
            # Heaviside function (check if ps is not too large)
            hs = 1 if norm_ps / np.sqrt(1 - (1-self.cs)**(2*(iteration+1))) < \
                      (1.4 + 2/(self.dim+1)) * self.ENN else 0
            
            # Update evolution path for C
            self.pc = (1 - self.cc) * self.pc + \
                      hs * np.sqrt(self.cc * (2 - self.cc) * self.mu_eff) * y_mean
            
            # Rank-one update
            rank_one = self.pc[:, np.newaxis] @ self.pc[np.newaxis, :]
            
            # Rank-μ update
            rank_mu = np.sum([self.weights[i] * y_selected[i][:, np.newaxis] @ y_selected[i][np.newaxis, :] 
                             for i in range(self.mu)], axis=0)
            
            # Update C
            self.C = (1 - self.c1 - self.cmu * np.sum(self.weights)) * self.C + \
                     self.c1 * rank_one + \
                     self.cmu * rank_mu
            
            # Update eigendecomposition (every iteration for stability)
            self._update_eigensystem()
            
            # Record history
            self.history['iterations'].append(iteration + 1)
            self.history['best_values'].append(-self.best_f)  # Convert back to maximization
            self.history['mean_values'].append(-fitness[idx_sorted[0]])  # Best in current gen
            self.history['sigma_values'].append(self.sigma)
            self.history['eval_times'].append(eval_time)
            self.history['best_params'].append(self.best_x.copy())
            
            # Print every iteration
            if self.verbose:
                current_best = -fitness[idx_sorted[0]]
                print(f"  {iteration+1:5d} {-self.best_f:12.4f} {current_best:12.4f} {self.sigma:10.4f} {self.n_evals:8d}")
        
        if self.verbose:
            print("\n" + "="*60)
            print(f"Optimization completed!")
            print(f"Total evaluations: {self.n_evals}")
            print(f"Best value: {-self.best_f:.6f}")
            print(f"\nBest parameters:")
            param_names = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'C1', 'C2']
            units = ['kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'nF', 'nF']
            for name, val, unit in zip(param_names, self.best_x, units):
                print(f"  {name}: {val:.4f} {unit}")
        
        return self.best_x, -self.best_f
    
    def plot_convergence(self, save_path=None):
        """Plot optimization convergence"""
        if len(self.history['iterations']) == 0:
            print("No optimization history to plot")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot 1: Objective value over iterations
        ax1 = axes[0]
        iterations = self.history['iterations']
        best_values = self.history['best_values']
        mean_values = self.history['mean_values']
        
        ax1.plot(iterations, best_values, 'b-', linewidth=2, label='Best-so-far')
        ax1.plot(iterations, mean_values, 'g--', linewidth=1.5, label='Current best')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Objective Value')
        ax1.set_title('CMA-ES Convergence')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot 2: Step-size σ
        ax2 = axes[1]
        sigma_values = self.history['sigma_values']
        
        ax2.plot(iterations, sigma_values, 'r-', linewidth=2)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Step-size σ')
        ax2.set_title('Step-size Adaptation')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Convergence plot saved to {save_path}")
        else:
            plt.savefig('cmaes_convergence.png', dpi=300, bbox_inches='tight')
            print("Convergence plot saved to cmaes_convergence.png")
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='CMA-ES for Multi-Stage Amplifier Optimization')
    
    # Objective selection
    parser.add_argument('--objective', type=str, default='gain',
                       choices=['gain', 'bandwidth', 'gbp', 'power_efficiency', 'flatness', 'stability', 'multi_objective'],
                       help='Optimization objective')
    
    # CMA-ES parameters
    parser.add_argument('--popsize', type=int, default=None,
                       help='Population size λ (default: 4 + floor(3*ln(d)) ≈ 11 for d=10)')
    parser.add_argument('--sigma0', type=float, default=0.3,
                       help='Initial step-size (default: 0.3)')
    parser.add_argument('--max_iter', type=int, default=None,
                       help='Maximum iterations (default: auto from max_evals)')
    parser.add_argument('--max_evals', type=int, default=300,
                       help='Maximum function evaluations (default: 300)')
    
    # Output
    parser.add_argument('--save_plot', type=str, default=None,
                       help='Path to save convergence plot')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress verbose output')
    
    args = parser.parse_args()
    
    # Select objective function
    objective_map = {
        'gain': simulate_multi_stage_amplifier_gain,
        'bandwidth': simulate_multi_stage_bandwidth,
        'gbp': simulate_multi_stage_gbp,
        'power_efficiency': simulate_multi_stage_power_efficiency,
        'flatness': simulate_multi_stage_flatness,
        'stability': simulate_multi_stage_stability_margin,
        'multi_objective': lambda x: simulate_multi_objective_weighted(x, method='weighted_sum')
    }
    
    objective_fn = objective_map[args.objective]
    
    # Parameter bounds (SAME as GP-BO and ZO)
    bounds = [
        (0.1, 100.0),   # R1 (kΩ)
        (0.1, 100.0),   # R2 (kΩ)
        (0.1, 100.0),   # R3 (kΩ)
        (0.1, 100.0),   # R4 (kΩ)
        (0.1, 100.0),   # R5 (kΩ)
        (0.1, 100.0),   # R6 (kΩ)
        (0.1, 100.0),   # R7 (kΩ)
        (0.1, 100.0),   # R8 (kΩ)
        (0.1, 100.0),   # C1 (nF)
        (0.1, 100.0),   # C2 (nF)
    ]
    
    # Create optimizer
    optimizer = CMAES(
        objective_fn=objective_fn,
        bounds=bounds,
        popsize=args.popsize,
        sigma0=args.sigma0,
        verbose=not args.quiet
    )
    
    # Run optimization
    print(f"\n{'='*60}")
    print(f"CMA-ES Optimization Configuration")
    print(f"{'='*60}")
    print(f"Objective: {args.objective}")
    print(f"Population size: {optimizer.popsize}")
    print(f"Parents (μ): {optimizer.mu}")
    print(f"Initial σ: {args.sigma0}")
    print(f"Max evaluations: {args.max_evals}")
    if args.max_iter:
        print(f"Max iterations: {args.max_iter}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    best_x, best_f = optimizer.optimize(
        max_iter=args.max_iter,
        max_evals=args.max_evals
    )
    total_time = time.time() - start_time
    
    # Statistics
    print(f"\n{'='*60}")
    print(f"Time Statistics")
    print(f"{'='*60}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Total evaluations: {optimizer.n_evals}")
    print(f"Avg time per evaluation: {total_time/optimizer.n_evals:.3f}s")
    print(f"Avg time per iteration: {total_time/len(optimizer.history['iterations']):.2f}s")
    print(f"  (includes {optimizer.popsize} parallel evaluations per iteration)")
    print(f"{'='*60}")
    
    # Plot convergence
    save_path = args.save_plot or f'cmaes_{args.objective}_convergence.png'
    optimizer.plot_convergence(save_path=save_path)
    
    # Save results
    results_file = f'cmaes_{args.objective}_results.txt'
    with open(results_file, 'w') as f:
        f.write(f"CMA-ES Optimization Results\n")
        f.write(f"{'='*60}\n")
        f.write(f"Objective: {args.objective}\n")
        f.write(f"Population size (λ): {optimizer.popsize}\n")
        f.write(f"Parents (μ): {optimizer.mu}\n")
        f.write(f"Initial σ: {args.sigma0}\n")
        f.write(f"Total evaluations: {optimizer.n_evals}\n")
        f.write(f"Total iterations: {len(optimizer.history['iterations'])}\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Best value: {best_f:.6f}\n\n")
        f.write(f"Best parameters:\n")
        param_names = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'C1', 'C2']
        units = ['kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'kΩ', 'nF', 'nF']
        for name, val, unit in zip(param_names, best_x, units):
            f.write(f"  {name}: {val:.6f} {unit}\n")
        
        f.write(f"\n{'='*60}\n")
        f.write(f"Time Statistics\n")
        f.write(f"{'='*60}\n")
        f.write(f"Total time: {total_time:.2f} seconds\n")
        f.write(f"Total evaluations: {optimizer.n_evals}\n")
        f.write(f"Avg time per evaluation: {total_time/optimizer.n_evals:.3f}s\n")
        f.write(f"Avg time per iteration: {total_time/len(optimizer.history['iterations']):.2f}s\n")
        f.write(f"  (Population size: {optimizer.popsize})\n")
    
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
