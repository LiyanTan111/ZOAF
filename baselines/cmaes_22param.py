#!/usr/bin/env python3
"""
CMA-ES wrapper for 22-parameter amplifier

Usage (examples):
  python cmaes_22param.py --objective gain --max_evals 300 --popsize 20
  python cmaes_22param.py --objective gbp --max_evals 500

This script adapts the CMA-ES implementation in ../CMAES/CMAES.py to the
22-parameter amplifier implemented in `circuit_simulation.py`.
"""

import argparse
import time
import numpy as np

from baselines._cmaes import CMAES
from circuits.circuit_22param.circuit_simulation import (
    get_optimizable_params,
    param_bounds,
    params_to_pyspice,
    simulate_circuit,
    extract_metrics,
    default_params
)


def make_bounds_list(param_names):
    return [param_bounds[name] for name in param_names]


def objective_factory(objective_name, param_names):
    """Return an objective function (to maximize) that accepts x (list/array)
    in the same units as param_bounds.
    """
    def obj(x):
        # x is a list or numpy array in SI units matching param_names
        
        # Import advanced objectives for new metrics
        if objective_name in ['ripple', 'peaking', 'overshoot', 'load_sensitivity']:
            import sys
            import os
            sys.path.insert(0, os.path.dirname(__file__))
            from circuits.circuit_22param.advanced_objectives import ripple_and_peaking, overshoot_pct, load_sensitivity_dB
            from circuits.circuit_22param.circuit_simulation import build_circuit
            
            # Convert to PySpice params
            p = params_to_pyspice(x, param_names)
            
            if objective_name == 'ripple':
                ripple, _, _ = ripple_and_peaking(build_circuit, p)
                return -abs(ripple)  # Minimize absolute ripple
            elif objective_name == 'peaking':
                _, peaking, _ = ripple_and_peaking(build_circuit, p)
                return -abs(peaking)  # Minimize absolute peaking
            elif objective_name == 'overshoot':
                overshoot = overshoot_pct(build_circuit, p)
                return -abs(overshoot)  # Minimize absolute overshoot
            elif objective_name == 'load_sensitivity':
                sensitivity = load_sensitivity_dB(build_circuit, p)
                return -abs(sensitivity)  # Minimize absolute sensitivity
        
        # For standard metrics, use PySpice params
        p = params_to_pyspice(x, param_names)
        analysis = simulate_circuit(p, verbose=False)
        metrics = extract_metrics(analysis, verbose=False)
        if metrics is None:
            # Bad simulation -> return very low score
            return -1e9

        if objective_name == 'gain':
            return metrics['dc_gain_db']
        elif objective_name == 'bandwidth':
            return metrics['bandwidth_hz'] / 1e6  # Convert to MHz
        elif objective_name == 'gbp':
            return metrics['gbp_hz'] / 1e6  # Convert to MHz for consistency with ZO
        elif objective_name == 'flatness':
            # lower flatness (dB variation) is better -> invert
            return -metrics['flatness_db']
        elif objective_name == 'composite':
            # simple weighted composite: prioritize gain then gbp then flatness
            return (metrics['dc_gain_db'] * 0.6) + (metrics['gbp_hz']/1e6 * 0.2) - (metrics['flatness_db'] * 0.2)
        else:
            # Default to gain
            return metrics['dc_gain_db']

    return obj


def run_cmaes(objective='gain', max_evals=300, popsize=None, sigma0=0.3, seed=42, save_results=False, print_first_n_samples=0):
    param_names = get_optimizable_params()
    bounds = make_bounds_list(param_names)

    # Create objective
    objective_fn = objective_factory(objective, param_names)

    # Create CMA-ES optimizer
    optimizer = CMAES(objective_fn=objective_fn, bounds=bounds, popsize=popsize, sigma0=sigma0, verbose=True)

    # Print first N samples if requested
    if print_first_n_samples > 0:
        print("\n" + "="*80)
        print(f"CMA-ES SAMPLING - FIRST {print_first_n_samples} POINTS")
        print("="*80)
        print("CMA-ES Sampling Strategy:")
        print(f"  - Initial mean: center of bounds (normalized [0.5, 0.5, ...])")
        print(f"  - Initial covariance: Identity matrix (isotropic)")
        print(f"  - Initial step-size σ: {sigma0}")
        print(f"  - Population size per generation: {optimizer.popsize}")
        print(f"  - Sampling: x = mean + σ * (B * D * z), where z ~ N(0,I)")
        print(f"  - Objective: {objective.upper()}")
        print("="*80)
        
        samples_collected = []
        objectives_collected = []
        n_iters_needed = int(np.ceil(print_first_n_samples / optimizer.popsize))
        
        # Temporarily disable verbose output
        old_verbose = optimizer.verbose
        optimizer.verbose = False
        
        # Run a few iterations to collect samples
        np.random.seed(seed)
        for iter_num in range(n_iters_needed):
            # print(f"\nGeneration {iter_num + 1} (sampling {optimizer.popsize} points):")
            # print("-" * 80)
            
            # Sample population (copied from CMAES.optimize())
            population = []
            for k in range(optimizer.popsize):
                if len(samples_collected) >= print_first_n_samples:
                    break
                    
                # Sample z ~ N(0, I)
                z = np.random.randn(optimizer.dim)
                # Transform: y = B D z
                y = optimizer.BD @ z
                # Generate candidate: x = mean + σ * y
                x_norm = optimizer.mean + optimizer.sigma * y
                # Clip to bounds
                x_norm = np.clip(x_norm, 0, 1)
                # Denormalize to original space
                x_original = optimizer._denormalize(x_norm)
                
                # Evaluate objective
                obj_value = objective_fn(x_original)
                
                samples_collected.append(x_original)
                objectives_collected.append(obj_value)
                population.append(x_norm)
                
                # Print sample info with objective value (COMMENTED OUT - too verbose)
                # print(f"  Sample {len(samples_collected):3d} (Gen {iter_num+1}, Pop {k+1:2d}): "
                #       f"GBP = {obj_value:8.4f} MHz  |  "
                #       f"Params[0:3] = [{x_original[0]:.2e}, {x_original[1]:.2e}, {x_original[2]:.2e}]")
            
            if len(samples_collected) >= print_first_n_samples:
                break
            
            # Update CMA-ES state for next generation
            population = np.array(population)
            fitness = np.array(objectives_collected[-len(population):])
            
            # Sort by fitness (descending for maximization)
            idx_sorted = np.argsort(fitness)[::-1]
            
            # Update mean towards better solutions
            y_samples = np.array([population[i] - optimizer.mean for i in range(len(population))])
            y_selected = y_samples[idx_sorted[:optimizer.mu]]
            y_mean = np.sum(optimizer.weights[:, np.newaxis] * y_selected, axis=0)
            optimizer.mean = optimizer.mean + optimizer.sigma * y_mean
            optimizer.mean = np.clip(optimizer.mean, 0, 1)
            
            # Simple sigma update (keep it constant for sampling demo)
            # In real CMA-ES, sigma adapts based on success rate
        
        print("\n" + "="*80)
        print(f"SAMPLING SUMMARY")
        print("="*80)
        print(f"Total samples collected: {len(samples_collected)}")
        print(f"Generations: {iter_num+1}")
        print(f"Objective statistics:")
        print(f"  Best:  {max(objectives_collected):.4f}")
        print(f"  Worst: {min(objectives_collected):.4f}")
        print(f"  Mean:  {np.mean(objectives_collected):.4f}")
        print(f"  Std:   {np.std(objectives_collected):.4f}")
        print("="*80)
        
        # Save samples to file
        if save_results:
            import json
            samples_list = [s.tolist() for s in samples_collected[:print_first_n_samples]]
            fname = f'cmaes_{objective}_first_{print_first_n_samples}_samples.json'
            with open(fname, 'w') as f:
                json.dump({
                    'objective': objective,
                    'n_samples': len(samples_list),
                    'param_names': param_names,
                    'samples': samples_list,
                    'sampling_method': 'CMA-ES Gaussian with adaptive covariance',
                    'popsize': optimizer.popsize,
                    'sigma0': sigma0
                }, f, indent=2)
            print(f"Saved samples to {fname}\n")
        
        # Restore verbose and reset optimizer for actual optimization
        optimizer.verbose = old_verbose
        optimizer = CMAES(objective_fn=objective_fn, bounds=bounds, popsize=popsize, sigma0=sigma0, verbose=True)
    
    start = time.time()
    np.random.seed(seed)
    best_x, best_f = optimizer.optimize(max_iter=None, max_evals=max_evals)
    total_time = time.time() - start

    # Convert best_x to PySpice params and evaluate
    best_params = params_to_pyspice(best_x, param_names)
    best_analysis = simulate_circuit(best_params, verbose=False)
    best_metrics = extract_metrics(best_analysis, verbose=True)

    # Save results (guard against None)
    if save_results:
        import json
        bx = None
        try:
            bx = np.array(best_x)
        except Exception:
            bx = None

        out = {
            'objective': objective,
            'max_evals': max_evals,
            'best_value': float(best_f) if best_f is not None else None,
            'time_sec': float(total_time),
            'param_names': param_names,
            'best_x': bx.tolist() if bx is not None and bx.size > 0 else None
        }
        
        # Add simplified history for convergence plotting
        if hasattr(optimizer, 'history') and optimizer.history:
            # Convert CMA-ES history to standard format
            # Use 'generations' and 'best_fitness' format
            out['history'] = {
                'generations': [int(i) for i in optimizer.history.get('iterations', [])],
                'best_fitness': [float(v) for v in optimizer.history.get('best_values', [])]
            }
            out['popsize'] = optimizer.popsize
        
        # Determine output directory based on objective
        if objective in ['ripple', 'flatness']:
            output_dir = 'comparison_results_ripple'
        elif objective in ['peaking', 'overshoot']:
            output_dir = 'comparison_results_peaking'
        else:
            output_dir = '.'  # Current directory for other objectives
        
        # Create directory if it doesn't exist
        if output_dir != '.':
            os.makedirs(output_dir, exist_ok=True)
        
        fname = f'cmaes_{objective}_results.json'
        filepath = os.path.join(output_dir, fname)
        
        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {filepath}")

    return best_x, best_f, optimizer, best_metrics, total_time


def main():
    parser = argparse.ArgumentParser(description='CMA-ES optimization for 22-parameter amplifier')
    parser.add_argument('--objective', choices=['gain', 'bandwidth', 'gbp', 'flatness', 'composite', 'ripple', 'peaking', 'overshoot', 'load_sensitivity'], default='gain')
    parser.add_argument('--max_evals', type=int, default=300)
    parser.add_argument('--popsize', type=int, default=None)
    parser.add_argument('--sigma0', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', action='store_true', help='Save results to json')
    parser.add_argument('--print_samples', type=int, default=0, 
                        help='Print first N samples to see CMA-ES sampling strategy (e.g., 50)')

    args = parser.parse_args()

    best_x, best_f, optimizer, best_metrics, total_time = run_cmaes(
        objective=args.objective,
        max_evals=args.max_evals,
        popsize=args.popsize,
        sigma0=args.sigma0,
        seed=args.seed,
        save_results=args.save,
        print_first_n_samples=args.print_samples
    )

    print('\n' + '='*60)
    print(f'CMA-ES finished. Best {args.objective}: {best_f:.6f}')
    print(f'Total evaluations: {optimizer.n_evals}, Time: {total_time:.2f}s')
    print('='*60)


if __name__ == '__main__':
    main()
