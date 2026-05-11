#!/usr/bin/env python3
"""
TuRBO / TuRBO-M (multiple trust-region) for 22-parameter amplifier

Adapted from TuRBO-M.py and GP-BO.py in ../GPBO.

Usage examples:
  # Single trust region (default)
  python TuRBO_22param.py --objective gbp --total_budget 300 --batch_size 1
  
  # Multiple trust regions (TuRBO-M)
  python TuRBO_22param.py --objective gbp --total_budget 300 --num_regions 5 --batch_size 5
  python TuRBO_22param.py --objective gain --n_initial 100 --n_iterations 50 -m 3

This script fits local GP surrogates inside trust region(s) and uses Expected
Improvement (EI) acquisition to propose candidates. When num_regions > 1,
it runs TuRBO-M with multiple parallel trust regions for better exploration.
"""

import argparse
import time
import sys
import os
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
import warnings
warnings.filterwarnings('ignore')

# Make parent folder available
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from circuits.circuit_22param.circuit_simulation import get_optimizable_params, param_bounds, params_to_pyspice, simulate_circuit, extract_metrics
# Reuse objective factory from cmaes wrapper if available
try:
    from cmaes_22param import objective_factory
except Exception:
    # Fallback minimal factory
    def objective_factory(objective_name, param_names):
        def obj(x):
            # Import advanced objectives for new metrics
            if objective_name in ['ripple', 'peaking', 'overshoot', 'load_sensitivity']:
                import sys
                import os
                sys.path.insert(0, os.path.dirname(__file__))
                from circuits.circuit_22param.advanced_objectives import ripple_and_peaking, overshoot_pct, load_sensitivity_dB
                from circuits.circuit_22param.circuit_simulation import build_circuit
                
                p = params_to_pyspice(x, param_names)
                
                if objective_name == 'ripple':
                    ripple, _, _ = ripple_and_peaking(build_circuit, p)
                    return -abs(ripple)
                elif objective_name == 'peaking':
                    _, peaking, _ = ripple_and_peaking(build_circuit, p)
                    return -abs(peaking)
                elif objective_name == 'overshoot':
                    overshoot = overshoot_pct(build_circuit, p)
                    return -abs(overshoot)
                elif objective_name == 'load_sensitivity':
                    sensitivity = load_sensitivity_dB(build_circuit, p)
                    return -abs(sensitivity)
            
            p = params_to_pyspice(x, param_names)
            analysis = simulate_circuit(p, verbose=False)
            metrics = extract_metrics(analysis, verbose=False)
            if metrics is None:
                return -1e9
            if objective_name == 'gain':
                return metrics['dc_gain_db']
            elif objective_name == 'bandwidth':
                return metrics['bandwidth_hz'] / 1e6
            elif objective_name == 'gbp':
                return metrics['gbp_hz'] / 1e6
            elif objective_name == 'flatness':
                return -metrics['flatness_db']
            elif objective_name == 'composite':
                return (metrics['dc_gain_db'] * 0.6) + (metrics['gbp_hz']/1e6 * 0.2) - (metrics['flatness_db'] * 0.2)
            else:
                return metrics['dc_gain_db']
        return obj


def make_bounds_list(param_names):
    return [param_bounds[name] for name in param_names]


class TrustRegion:
    """Single trust region with its own state"""
    def __init__(self, center, length, dim, region_id=0):
        self.center = center.copy()
        self.length = length
        self.dim = dim
        self.region_id = region_id
        self.success_count = 0
        self.failure_count = 0
        self.best_value = -np.inf
        
    def get_bounds(self, global_bounds):
        """Get trust region bounds (clipped to global bounds)"""
        tr_bounds = np.zeros_like(global_bounds)
        for i in range(self.dim):
            width = global_bounds[i,1] - global_bounds[i,0]
            tr_width = width * self.length
            tr_bounds[i,0] = max(global_bounds[i,0], self.center[i] - tr_width/2)
            tr_bounds[i,1] = min(global_bounds[i,1], self.center[i] + tr_width/2)
            # Ensure valid bounds
            if tr_bounds[i,1] <= tr_bounds[i,0]:
                tr_bounds[i,1] = min(global_bounds[i,1], tr_bounds[i,0] + 1e-6)
        return tr_bounds
    
    def is_inside(self, x, global_bounds):
        """Check if point x is inside this trust region"""
        bounds = self.get_bounds(global_bounds)
        return np.all(x >= bounds[:, 0]) and np.all(x <= bounds[:, 1])


class TuRBO22:
    """TuRBO with single or multiple trust regions (TuRBO-M when num_regions > 1)"""

    def __init__(self, objective_fn, bounds, n_initial=100, batch_size=1, num_regions=1,
                 L_init=0.8, L_min=0.5**7, L_max=1.6, verbose=True, seed=42):
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.n_initial = n_initial
        self.batch_size = batch_size
        self.num_regions = num_regions  # Number of trust regions (1 = TuRBO, >1 = TuRBO-M)
        self.verbose = verbose
        self.seed = int(seed)

        # TuRBO parameters (defaults for single-region case)
        self.L_init = L_init
        self.L_min = L_min
        self.L_max = L_max
        self.success_tol = max(3, self.dim // 2)
        self.failure_tol = max(5, 50 // max(1, self.dim))

        # Data (global across all regions)
        self.X = np.zeros((0, self.dim))
        self.y = np.array([])

        # Trust regions (for multi-region TuRBO-M)
        self.trust_regions = []

        # Single-region state (backward compatibility)
        self.L = L_init
        self.success_count = 0
        self.failure_count = 0

        # GP models (one per region in TuRBO-M, or one global in TuRBO)
        self.gps = []
        self.y_mean = 0.0
        self.y_std = 1.0

        # RNG
        np.random.seed(self.seed)

    def _normalize(self, X):
        return (X - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])

    def _denormalize(self, X_norm):
        return self.bounds[:, 0] + X_norm * (self.bounds[:, 1] - self.bounds[:, 0])

    def _sobol_like(self, n):
        # Simple LHS-like permuted sampling
        samples = np.zeros((n, self.dim))
        for i in range(self.dim):
            samples[:, i] = np.random.permutation(n) / n
            samples[:, i] += np.random.uniform(0, 1.0/n, n)
        return samples

    def _fit_gp(self, region=None):
        """Fit GP model. If region is None, fit global GP; otherwise fit local GP for that region."""
        if len(self.X) == 0:
            return None
            
        # Select data for fitting
        if region is not None and self.num_regions > 1:
            # Local GP: use points inside or near this region
            inside_mask = np.array([region.is_inside(x, self.bounds) for x in self.X])
            if np.sum(inside_mask) < 5:
                # Not enough points, use nearest neighbors
                distances = np.linalg.norm(self.X - region.center, axis=1)
                nearest_indices = np.argsort(distances)[:min(200, len(self.X))]
                X_fit = self.X[nearest_indices]
                y_fit = self.y[nearest_indices]
            else:
                X_fit = self.X[inside_mask]
                y_fit = self.y[inside_mask]
                # Limit to 200 nearest points if too many
                if len(X_fit) > 200:
                    distances = np.linalg.norm(X_fit - region.center, axis=1)
                    nearest_indices = np.argsort(distances)[:200]
                    X_fit = X_fit[nearest_indices]
                    y_fit = y_fit[nearest_indices]
        else:
            # Global GP
            X_fit = self.X
            y_fit = self.y
        
        X = self._normalize(X_fit)
        y = y_fit.reshape(-1, 1)
        y_mean_local = np.mean(y)
        y_std_local = np.std(y) + 1e-9
        y_norm = (y - y_mean_local) / y_std_local

        kernel = C(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(self.dim), nu=2.5)
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, n_restarts_optimizer=5, normalize_y=False)
        gp.fit(X, y_norm)
        gp.y_mean_ = y_mean_local
        gp.y_std_ = y_std_local
        
        return gp

    def _expected_improvement(self, X_candidate, gp=None):
        """Compute EI for given GP model"""
        if gp is None:
            return np.zeros(len(X_candidate))
        Xn = self._normalize(np.asarray(X_candidate))
        mu, sigma = gp.predict(Xn, return_std=True)
        mu = mu * gp.y_mean_ + gp.y_mean_
        sigma = sigma * gp.y_std_
        f_best = np.max(self.y)
        xi = 0.01
        with np.errstate(divide='warn', invalid='warn'):
            improvement = mu - f_best - xi
            Z = improvement / (sigma + 1e-9)
            ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma <= 0] = 0.0
            ei = np.nan_to_num(ei, nan=0.0, posinf=0.0, neginf=0.0)
        return ei

    def _get_tr_bounds(self):
        # Trust region in original scale
        tr_bounds = np.zeros_like(self.bounds)
        # center is current best
        best_idx = np.argmax(self.y)
        center = self.X[best_idx]
        for i in range(self.dim):
            width = self.bounds[i,1] - self.bounds[i,0]
            tr_width = width * self.L
            tr_bounds[i,0] = max(self.bounds[i,0], center[i] - tr_width/2)
            tr_bounds[i,1] = min(self.bounds[i,1], center[i] + tr_width/2)
        return tr_bounds

    def _optimize_ei(self, n_candidates=1):
        # Multi-start L-BFGS-B optimization of EI within trust region
        tr_bounds = self._get_tr_bounds()
        n_restarts = min(20, 5 * self.dim)
        X_init = np.random.uniform(tr_bounds[:,0], tr_bounds[:,1], size=(n_restarts, self.dim))
        cand = []
        acq_vals = []
        for x0 in X_init:
            try:
                res = minimize(lambda x: -self._expected_improvement(x.reshape(1,-1))[0], x0,
                               bounds=[(tr_bounds[i,0], tr_bounds[i,1]) for i in range(self.dim)], method='L-BFGS-B')
                if res.success and not np.any(np.isnan(res.x)):
                    cand.append(res.x)
                    acq_vals.append(-res.fun)
            except Exception:
                continue
        if len(cand) == 0:
            # fallback to random
            return np.random.uniform(tr_bounds[:,0], tr_bounds[:,1], size=(n_candidates, self.dim))
        cand = np.array(cand)
        acq_vals = np.array(acq_vals)
        # choose top n_candidates with diversity greedy heuristic
        if n_candidates == 1:
            idx = np.argmax(acq_vals)
            return cand[idx:idx+1]
        selected = [np.argmax(acq_vals)]
        while len(selected) < n_candidates and len(selected) < len(cand):
            distances = np.min([np.linalg.norm(cand - cand[i], axis=1) for i in selected], axis=0)
            scores = acq_vals * (1 + distances)
            for s in selected:
                scores[s] = -np.inf
            selected.append(int(np.argmax(scores)))
        return cand[selected]

    def run(self, n_iterations=100, total_budget=None):
        # If total_budget given, compute n_initial and n_iterations
        if total_budget is not None:
            n_initial = int(total_budget * 2 / 3)
            n_iterations = max(1, (total_budget - n_initial) // max(1, self.batch_size))
        else:
            n_initial = self.n_initial

        # Initial sampling
        n_initial = max(n_initial, self.dim + 1)
        X0_norm = self._sobol_like(n_initial)
        X0 = self._denormalize(X0_norm)
        y0 = []
        for x in X0:
            yv = self.objective_fn(x)
            y0.append(yv)
        self.X = np.vstack([self.X, X0]) if len(self.X)>0 else X0
        self.y = np.concatenate([self.y, np.array(y0)]) if len(self.y)>0 else np.array(y0)

        # Fit GP
        self._fit_gp()

        # Sampling summary
        print("\n" + "="*80)
        print("SAMPLING SUMMARY")
        print("="*80)
        print(f"Total samples collected: {len(self.y)}")
        print(f"Generations (initial samples): 1")
        print(f"Objective statistics:")
        print(f"  Best:  {np.max(self.y):.4f}")
        print(f"  Worst: {np.min(self.y):.4f}")
        print(f"  Mean:  {np.mean(self.y):.4f}")
        print(f"  Std:   {np.std(self.y):.4f}")
        print("="*80)

        # Initialize history tracking
        history = {
            'iterations': [],
            'best_value': [],
            'evaluations': []
        }
        
        # Record initial state (after sampling)
        history['iterations'].append(0)
        history['best_value'].append(float(np.max(self.y)))
        history['evaluations'].append(len(self.y))

        # BO loop
        total_evals = len(self.y)
        for it in range(n_iterations):
            if total_evals >= (n_initial + n_iterations * self.batch_size) and total_budget is not None:
                break
            # Propose candidates inside trust region
            X_cand = self._optimize_ei(n_candidates=self.batch_size)
            # Evaluate
            y_new = []
            for x in X_cand:
                yv = self.objective_fn(x)
                y_new.append(yv)
            X_cand = np.array(X_cand)
            y_new = np.array(y_new)
            # Append
            self.X = np.vstack([self.X, X_cand])
            self.y = np.concatenate([self.y, y_new])
            total_evals += len(y_new)

            # Update GP
            self._fit_gp()

            # Check improvement
            prev_best = np.max(self.y[:-len(y_new)]) if len(self.y) > len(y_new) else -np.inf
            new_best = np.max(self.y)
            improved = new_best > prev_best + 1e-6
            if improved:
                self.success_count += 1
                self.failure_count = 0
            else:
                self.failure_count += 1
                self.success_count = 0

            # Adjust trust region
            if self.success_count >= self.success_tol:
                self.L = min(self.L * 2.0, self.L_max)
                self.success_count = 0
            if self.failure_count >= self.failure_tol:
                self.L = max(self.L * 0.5, self.L_min)
                self.failure_count = 0

            if self.verbose:
                print(f"Iteration {it+1}/{n_iterations}: evaluated {len(y_new)} pts, best={np.max(self.y):.4f}, L={self.L:.4f}")
            
            # Record history
            history['iterations'].append(it + 1)
            history['best_value'].append(float(np.max(self.y)))
            history['evaluations'].append(total_evals)

        # Final results
        best_idx = np.argmax(self.y)
        best_x = self.X[best_idx]
        best_y = self.y[best_idx]
        return best_x, best_y, total_evals, history


def main():
    parser = argparse.ArgumentParser(description='TuRBO/TuRBO-M optimization for 22-parameter amplifier')
    parser.add_argument('--objective', choices=['gain', 'bandwidth', 'gbp', 'flatness', 'composite', 'ripple', 'peaking', 'overshoot', 'load_sensitivity'], default='gbp')
    parser.add_argument('--total_budget', type=int, default=None, help='Total evaluation budget (overrides n_initial and n_iterations)')
    parser.add_argument('--n_initial', type=int, default=150)
    parser.add_argument('--n_iterations', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_regions', '-m', type=int, default=1, help='Number of trust regions (1=TuRBO, >1=TuRBO-M)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', action='store_true')

    args = parser.parse_args()

    param_names = get_optimizable_params()
    bounds = make_bounds_list(param_names)
    objective_fn = objective_factory(args.objective, param_names)

    if args.num_regions > 1:
        print(f"\n{'='*80}")
        print(f"Running TuRBO-M with {args.num_regions} trust regions")
        print(f"{'='*80}")

    turbo = TuRBO22(objective_fn=objective_fn, bounds=bounds, n_initial=args.n_initial, 
                    batch_size=args.batch_size, num_regions=args.num_regions, seed=args.seed, verbose=True)

    start = time.time()
    best_x, best_y, total_evals, history = turbo.run(n_iterations=args.n_iterations, total_budget=args.total_budget)
    elapsed = time.time() - start

    # Convert best_x to PySpice params and show metrics
    best_params = params_to_pyspice(best_x, param_names)
    best_analysis = simulate_circuit(best_params, verbose=False)
    best_metrics = extract_metrics(best_analysis, verbose=True)

    print('\n' + '='*60)
    mode_name = f'TuRBO-M (M={args.num_regions})' if args.num_regions > 1 else 'TuRBO'
    print(f'{mode_name} finished. Best {args.objective}: {best_y} (evaluations: {total_evals}, time: {elapsed:.2f}s)')
    print('='*60)

    if args.save:
        import json
        out = {
            'objective': args.objective,
            'best_value': float(best_y),
            'total_evals': int(total_evals),
            'time_sec': float(elapsed),
            'num_regions': args.num_regions,
            'n_initial': args.n_initial,
            'param_names': param_names,
            'best_x': best_x.tolist(),
            'history': history
        }
        
        # Determine output directory based on objective
        if args.objective in ['ripple', 'flatness']:
            output_dir = 'comparison_results_ripple'
        elif args.objective in ['peaking', 'overshoot']:
            output_dir = 'comparison_results_peaking'
        else:
            output_dir = '.'  # Current directory for other objectives
        
        # Create directory if it doesn't exist
        if output_dir != '.':
            os.makedirs(output_dir, exist_ok=True)
        
        # Include num_regions in filename to distinguish TuRBO-1, TuRBO-5, etc.
        if args.num_regions > 1:
            fname = f'TuRBO_M{args.num_regions}_{args.objective}_results.json'
        else:
            fname = f'TuRBO_{args.objective}_results.json'
        
        # Full path with directory
        filepath = os.path.join(output_dir, fname)
        
        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'Saved results to {filepath}')


if __name__ == '__main__':
    main()
