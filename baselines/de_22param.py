#!/usr/bin/env python3
"""
Differential Evolution (DE/rand/1/bin) for 22-parameter amplifier

Classic DE algorithm following the standard DE/rand/1/bin variant.

Algorithm: DE/rand/1/bin
  - Mutation: v = X[r1] + F * (X[r2] - X[r3])
  - Crossover: Binomial with probability CR
  - Selection: Replace if offspring is better (greedy)

Usage examples:
  python DE_22param.py --objective gbp --budget 300
  python DE_22param.py --objective gain --budget 500 --popsize 100
  python DE_22param.py --objective bandwidth --F 0.8 --CR 0.7 --save
"""

import argparse
import time
import sys
import os
import numpy as np

# Make parent folder available
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from circuits.circuit_22param.circuit_simulation import get_optimizable_params, param_bounds, params_to_pyspice, simulate_circuit, extract_metrics

# Reuse objective factory from cmaes wrapper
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


class DifferentialEvolution:
    """
    Differential Evolution (DE/rand/1/bin)
    
    Standard DE variant with:
    - Mutation strategy: DE/rand/1
    - Crossover: Binomial
    - Selection: Greedy (replace if better)
    """
    
    def __init__(self, objective_fn, bounds, popsize=None, F=0.5, CR=0.9, seed=42, verbose=True, track_history=False):
        """
        Initialize DE optimizer
        
        Args:
            objective_fn: Objective function to maximize
            bounds: List of (min, max) tuples for each dimension
            popsize: Population size (default: 15 * dim)
            F: Mutation factor (differential weight), typically [0.4, 1.0]
            track_history: Whether to track convergence history
            CR: Crossover probability, typically [0.8, 1.0]
            seed: Random seed
            verbose: Print progress
        """
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.F = F
        self.CR = CR
        self.verbose = verbose
        self.track_history = track_history
        
        # Population size (default: 15 * dim as per convention)
        if popsize is None:
            self.popsize = 15 * self.dim
        else:
            self.popsize = max(4, popsize)  # Need at least 4 for mutation
        
        # Initialize population
        np.random.seed(seed)
        self.population = np.zeros((self.popsize, self.dim))
        self.fitness = np.zeros(self.popsize)
        
        # Best solution
        self.best_idx = 0
        self.best_x = None
        self.best_f = -np.inf
        
        # Statistics
        self.n_evals = 0
        
        # History tracking
        self.history = {
            'generations': [],
            'best_fitness': [],
            'mean_fitness': []
        } if track_history else None
        
    def initialize_population(self):
        """Initialize population with uniform random sampling"""
        for i in range(self.popsize):
            for j in range(self.dim):
                self.population[i, j] = np.random.uniform(
                    self.bounds[j, 0], 
                    self.bounds[j, 1]
                )
            # Evaluate
            self.fitness[i] = self.objective_fn(self.population[i])
            self.n_evals += 1
        
        # Find initial best
        self.best_idx = np.argmax(self.fitness)
        self.best_x = self.population[self.best_idx].copy()
        self.best_f = self.fitness[self.best_idx]
        
        # Record initial generation
        if self.track_history:
            self.history['generations'].append(0)
            self.history['best_fitness'].append(float(self.best_f))
            self.history['mean_fitness'].append(float(np.mean(self.fitness)))
    
    def mutate(self, target_idx):
        """
        DE/rand/1 mutation: v = X[r1] + F * (X[r2] - X[r3])
        
        Args:
            target_idx: Index of target individual
            
        Returns:
            mutant: Mutant vector
        """
        # Select 3 distinct random indices different from target
        indices = list(range(self.popsize))
        indices.remove(target_idx)
        r1, r2, r3 = np.random.choice(indices, size=3, replace=False)
        
        # Mutation: v = X[r1] + F * (X[r2] - X[r3])
        mutant = self.population[r1] + self.F * (self.population[r2] - self.population[r3])
        
        # Clip to bounds
        mutant = np.clip(mutant, self.bounds[:, 0], self.bounds[:, 1])
        
        return mutant
    
    def crossover(self, target, mutant):
        """
        Binomial crossover
        
        Args:
            target: Target vector (current individual)
            mutant: Mutant vector
            
        Returns:
            trial: Trial vector (offspring)
        """
        trial = np.zeros(self.dim)
        
        # Ensure at least one dimension comes from mutant
        j_rand = np.random.randint(0, self.dim)
        
        for j in range(self.dim):
            if np.random.rand() < self.CR or j == j_rand:
                trial[j] = mutant[j]
            else:
                trial[j] = target[j]
        
        # Clip to bounds (in case of numerical issues)
        trial = np.clip(trial, self.bounds[:, 0], self.bounds[:, 1])
        
        return trial
    
    def optimize(self, budget=300):
        """
        Run DE optimization
        
        Args:
            budget: Total evaluation budget
            
        Returns:
            best_x: Best parameters found
            best_f: Best objective value
            n_evals: Number of evaluations used
        """
        # Initialize population
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"DIFFERENTIAL EVOLUTION (DE/rand/1/bin)")
            print(f"{'='*80}")
            print(f"Population size: {self.popsize}")
            print(f"Dimensions: {self.dim}")
            print(f"F (mutation factor): {self.F}")
            print(f"CR (crossover prob): {self.CR}")
            print(f"Budget: {budget} evaluations")
            print(f"{'='*80}")
        
        self.initialize_population()
        
        if self.verbose:
            print("\n" + "="*80)
            print("INITIAL POPULATION SUMMARY")
            print("="*80)
            print(f"Total samples collected: {self.popsize}")
            print(f"Generations: 1 (initialization)")
            print(f"Objective statistics:")
            print(f"  Best:  {np.max(self.fitness):.4f}")
            print(f"  Worst: {np.min(self.fitness):.4f}")
            print(f"  Mean:  {np.mean(self.fitness):.4f}")
            print(f"  Std:   {np.std(self.fitness):.4f}")
            print("="*80)
        
        generation = 1
        
        # Main DE loop
        while self.n_evals < budget:
            improved_count = 0
            
            for i in range(self.popsize):
                if self.n_evals >= budget:
                    break
                
                # Mutation
                mutant = self.mutate(i)
                
                # Crossover
                trial = self.crossover(self.population[i], mutant)
                
                # Evaluation
                trial_fitness = self.objective_fn(trial)
                self.n_evals += 1
                
                # Selection (greedy replacement for maximization)
                if trial_fitness >= self.fitness[i]:
                    self.population[i] = trial
                    self.fitness[i] = trial_fitness
                    improved_count += 1
                    
                    # Update global best
                    if trial_fitness > self.best_f:
                        self.best_f = trial_fitness
                        self.best_x = trial.copy()
                        self.best_idx = i
            
            # Record history after each generation (before incrementing)
            if self.track_history:
                self.history['generations'].append(generation)
                self.history['best_fitness'].append(float(self.best_f))
                self.history['mean_fitness'].append(float(np.mean(self.fitness)))
            
            generation += 1
            
            # Print progress every 10 generations or when improvements happen
            if self.verbose and (generation % 10 == 0 or improved_count > 0):
                print(f"Gen {generation:3d}: evals={self.n_evals:4d}/{budget}, "
                      f"best={self.best_f:.4f}, improved={improved_count}/{self.popsize}, "
                      f"mean={np.mean(self.fitness):.4f}")
        
        if self.verbose:
            print("\n" + "="*80)
            print("DE OPTIMIZATION COMPLETE")
            print("="*80)
            print(f"Total evaluations: {self.n_evals}")
            print(f"Total generations: {generation}")
            print(f"Best fitness: {self.best_f:.4f}")
            print("="*80)
        
        return self.best_x, self.best_f, self.n_evals


def main():
    parser = argparse.ArgumentParser(description='Differential Evolution (DE) for 22-parameter amplifier')
    parser.add_argument('--objective', choices=['gain', 'bandwidth', 'gbp', 'flatness', 'composite', 'ripple', 'peaking', 'overshoot', 'load_sensitivity'], 
                        default='gbp', help='Optimization objective')
    parser.add_argument('--budget', type=int, default=300, 
                        help='Total evaluation budget')
    parser.add_argument('--popsize', type=int, default=None, 
                        help='Population size (default: 15*dim=330 for 22 dims)')
    parser.add_argument('--F', type=float, default=0.5, 
                        help='Mutation factor (differential weight), typically [0.4, 1.0]')
    parser.add_argument('--CR', type=float, default=0.9, 
                        help='Crossover probability, typically [0.8, 1.0]')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', action='store_true', help='Save results to JSON')
    
    args = parser.parse_args()
    
    # Get parameters and bounds
    param_names = get_optimizable_params()
    bounds = make_bounds_list(param_names)
    objective_fn = objective_factory(args.objective, param_names)
    
    # Create DE optimizer
    de = DifferentialEvolution(
        objective_fn=objective_fn,
        bounds=bounds,
        popsize=args.popsize,
        F=args.F,
        CR=args.CR,
        seed=args.seed,
        verbose=True,
        track_history=args.save  # Track history if saving results
    )
    
    # Run optimization
    start = time.time()
    best_x, best_f, n_evals = de.optimize(budget=args.budget)
    elapsed = time.time() - start
    
    # Convert best_x to PySpice params and show metrics
    best_params = params_to_pyspice(best_x, param_names)
    best_analysis = simulate_circuit(best_params, verbose=False)
    best_metrics = extract_metrics(best_analysis, verbose=True)
    
    print('\n' + '='*60)
    print(f'DE finished. Best {args.objective}: {best_f:.6e}')
    print(f'Evaluations: {n_evals}, Time: {elapsed:.2f}s')
    print('='*60)
    
    if args.save:
        import json
        out = {
            'algorithm': 'DE/rand/1/bin',
            'objective': args.objective,
            'best_value': float(best_f),
            'total_evals': int(n_evals),
            'time_sec': float(elapsed),
            'popsize': de.popsize,
            'F': args.F,
            'CR': args.CR,
            'param_names': param_names,
            'best_x': best_x.tolist()
        }
        
        # Add history if tracked
        if de.history is not None:
            out['history'] = de.history
        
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
        
        fname = f'DE_{args.objective}_results.json'
        filepath = os.path.join(output_dir, fname)
        
        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'Saved results to {filepath}')


if __name__ == '__main__':
    main()
