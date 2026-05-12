#!/usr/bin/env python3
"""
Particle Swarm Optimization (PSO) for 22-parameter amplifier

Classic PSO algorithm with global-best topology.

Algorithm: PSO (global variant)
  - Velocity update: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
  - Position update: x = x + v (with boundary projection)
  - Topology: Global best (all particles aware of global best)

Usage examples:
  python PSO_22param.py --objective gbp --budget 300
  python PSO_22param.py --objective gain --budget 500 --swarmsize 50
  python PSO_22param.py --objective bandwidth --w 0.7 --c1 1.5 --c2 1.5 --save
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


class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization (PSO) - Global Best Topology
    
    Standard PSO variant with:
    - Velocity update: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
    - Position update: x = x + v (clipped to bounds)
    - Topology: Global best (all particles communicate)
    """
    
    def __init__(self, objective_fn, bounds, swarmsize=None, w=0.729, c1=1.49445, c2=1.49445, 
                 vmax_factor=0.2, seed=42, verbose=True, track_history=False):
        """
        Initialize PSO optimizer
        
        Args:
            objective_fn: Objective function to maximize
            bounds: List of (min, max) tuples for each dimension
            swarmsize: Number of particles (default: 10 + 2*sqrt(dim))
            w: Inertia weight, typically [0.4, 0.9]
            c1: Cognitive (personal best) coefficient, typically ~1.5
            c2: Social (global best) coefficient, typically ~1.5
            vmax_factor: Maximum velocity as fraction of search range
            seed: Random seed
            verbose: Print progress
            track_history: Whether to track convergence history
        """
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.verbose = verbose
        self.track_history = track_history
        
        # Swarm size (default: 10 + 2*sqrt(dim) as per Clerc's recommendation)
        if swarmsize is None:
            self.swarmsize = int(10 + 2 * np.sqrt(self.dim))
        else:
            self.swarmsize = max(2, swarmsize)
        
        # Velocity limits
        self.search_range = self.bounds[:, 1] - self.bounds[:, 0]
        self.vmax = vmax_factor * self.search_range
        self.vmin = -self.vmax
        
        # Initialize particles
        np.random.seed(seed)
        self.positions = np.zeros((self.swarmsize, self.dim))
        self.velocities = np.zeros((self.swarmsize, self.dim))
        self.fitness = np.zeros(self.swarmsize)
        
        # Personal best for each particle
        self.pbest_positions = np.zeros((self.swarmsize, self.dim))
        self.pbest_fitness = np.full(self.swarmsize, -np.inf)
        
        # Global best
        self.gbest_position = None
        self.gbest_fitness = -np.inf
        self.gbest_idx = 0
        
        # Statistics
        self.n_evals = 0
        
        # History tracking
        self.history = {
            'iterations': [],
            'best_fitness': [],
            'mean_fitness': []
        } if track_history else None
        
    def initialize_swarm(self):
        """Initialize particle positions and velocities"""
        for k in range(self.swarmsize):
            # Initialize position uniformly in search space
            for j in range(self.dim):
                self.positions[k, j] = np.random.uniform(
                    self.bounds[j, 0], 
                    self.bounds[j, 1]
                )
            
            # Initialize velocity to small random values
            # v ~ Uniform(-0.1*(u-ℓ), 0.1*(u-ℓ))
            self.velocities[k] = np.random.uniform(
                -0.1 * self.search_range,
                0.1 * self.search_range
            )
            
            # Evaluate initial fitness
            self.fitness[k] = self.objective_fn(self.positions[k])
            self.n_evals += 1
            
            # Initialize personal best
            self.pbest_positions[k] = self.positions[k].copy()
            self.pbest_fitness[k] = self.fitness[k]
        
        # Find initial global best
        self.gbest_idx = np.argmax(self.pbest_fitness)
        self.gbest_position = self.pbest_positions[self.gbest_idx].copy()
        self.gbest_fitness = self.pbest_fitness[self.gbest_idx]
        
        # Record initial iteration
        if self.track_history:
            self.history['iterations'].append(0)
            self.history['best_fitness'].append(float(self.gbest_fitness))
            self.history['mean_fitness'].append(float(np.mean(self.fitness)))
    
    def update_velocity(self, k):
        """
        Update velocity for particle k using PSO velocity update rule
        
        v_k = w*v_k + c1*r1*(pbest_k - x_k) + c2*r2*(gbest - x_k)
        
        Args:
            k: Particle index
        """
        # Random coefficients (element-wise for each dimension)
        r1 = np.random.rand(self.dim)
        r2 = np.random.rand(self.dim)
        
        # Velocity update
        cognitive = self.c1 * r1 * (self.pbest_positions[k] - self.positions[k])
        social = self.c2 * r2 * (self.gbest_position - self.positions[k])
        
        self.velocities[k] = self.w * self.velocities[k] + cognitive + social
        
        # Clamp velocity to vmax
        self.velocities[k] = np.clip(self.velocities[k], self.vmin, self.vmax)
    
    def update_position(self, k):
        """
        Update position for particle k
        
        x_k = clip(x_k + v_k, ℓ, u)
        
        Args:
            k: Particle index
        """
        self.positions[k] = self.positions[k] + self.velocities[k]
        
        # Clip to bounds
        self.positions[k] = np.clip(
            self.positions[k], 
            self.bounds[:, 0], 
            self.bounds[:, 1]
        )
    
    def optimize(self, budget=300):
        """
        Run PSO optimization
        
        Args:
            budget: Total evaluation budget
            
        Returns:
            gbest_position: Best parameters found
            gbest_fitness: Best objective value
            n_evals: Number of evaluations used
        """
        # Initialize swarm
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"PARTICLE SWARM OPTIMIZATION (PSO)")
            print(f"{'='*80}")
            print(f"Swarm size: {self.swarmsize}")
            print(f"Dimensions: {self.dim}")
            print(f"Inertia weight (w): {self.w}")
            print(f"Cognitive coeff (c1): {self.c1}")
            print(f"Social coeff (c2): {self.c2}")
            print(f"Velocity max: {self.vmax[0]:.4f} (example for dim 0)")
            print(f"Budget: {budget} evaluations")
            print(f"{'='*80}")
        
        self.initialize_swarm()
        
        if self.verbose:
            print("\n" + "="*80)
            print("INITIAL SWARM SUMMARY")
            print("="*80)
            print(f"Total samples collected: {self.swarmsize}")
            print(f"Iterations: 1 (initialization)")
            print(f"Objective statistics:")
            print(f"  Best:  {np.max(self.fitness):.4f}")
            print(f"  Worst: {np.min(self.fitness):.4f}")
            print(f"  Mean:  {np.mean(self.fitness):.4f}")
            print(f"  Std:   {np.std(self.fitness):.4f}")
            print("="*80)
        
        iteration = 1
        
        # Main PSO loop
        while self.n_evals < budget:
            pbest_updates = 0
            gbest_updated = False
            
            for k in range(self.swarmsize):
                if self.n_evals >= budget:
                    break
                
                # Update velocity
                self.update_velocity(k)
                
                # Update position
                self.update_position(k)
                
                # Evaluate new position
                self.fitness[k] = self.objective_fn(self.positions[k])
                self.n_evals += 1
                
                # Update personal best (maximize)
                if self.fitness[k] >= self.pbest_fitness[k]:
                    self.pbest_positions[k] = self.positions[k].copy()
                    self.pbest_fitness[k] = self.fitness[k]
                    pbest_updates += 1
                
                # Update global best (maximize)
                if self.fitness[k] > self.gbest_fitness:
                    self.gbest_position = self.positions[k].copy()
                    self.gbest_fitness = self.fitness[k]
                    self.gbest_idx = k
                    gbest_updated = True
            
            # Record history after each iteration (before incrementing)
            if self.track_history:
                self.history['iterations'].append(iteration)
                self.history['best_fitness'].append(float(self.gbest_fitness))
                self.history['mean_fitness'].append(float(np.mean(self.fitness)))
            
            iteration += 1
            
            # Print progress every 10 iterations or when global best improves
            if self.verbose and (iteration % 10 == 0 or gbest_updated):
                avg_velocity = np.mean(np.linalg.norm(self.velocities, axis=1))
                print(f"Iter {iteration:3d}: evals={self.n_evals:4d}/{budget}, "
                      f"gbest={self.gbest_fitness:.4f}, pbest_updates={pbest_updates}/{self.swarmsize}, "
                      f"mean_fitness={np.mean(self.fitness):.4f}, avg_vel={avg_velocity:.4f}")
        
        if self.verbose:
            print("\n" + "="*80)
            print("PSO OPTIMIZATION COMPLETE")
            print("="*80)
            print(f"Total evaluations: {self.n_evals}")
            print(f"Total iterations: {iteration}")
            print(f"Best fitness: {self.gbest_fitness:.4f}")
            print("="*80)
        
        return self.gbest_position, self.gbest_fitness, self.n_evals


def main():
    parser = argparse.ArgumentParser(description='Particle Swarm Optimization (PSO) for 22-parameter amplifier')
    parser.add_argument('--objective', choices=['gain', 'bandwidth', 'gbp', 'flatness', 'composite', 'ripple', 'peaking', 'overshoot', 'load_sensitivity'], 
                        default='gbp', help='Optimization objective')
    parser.add_argument('--budget', type=int, default=300, 
                        help='Total evaluation budget')
    parser.add_argument('--swarmsize', type=int, default=None, 
                        help='Swarm size (default: 10+2*sqrt(dim)≈19 for 22 dims)')
    parser.add_argument('--w', type=float, default=0.729, 
                        help='Inertia weight, typically [0.4, 0.9]')
    parser.add_argument('--c1', type=float, default=1.49445, 
                        help='Cognitive coefficient (personal best), typically ~1.5')
    parser.add_argument('--c2', type=float, default=1.49445, 
                        help='Social coefficient (global best), typically ~1.5')
    parser.add_argument('--vmax_factor', type=float, default=0.2,
                        help='Max velocity as fraction of search range')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', action='store_true', help='Save results to JSON')
    
    args = parser.parse_args()
    
    # Get parameters and bounds
    param_names = get_optimizable_params()
    bounds = make_bounds_list(param_names)
    objective_fn = objective_factory(args.objective, param_names)
    
    # Create PSO optimizer
    pso = ParticleSwarmOptimizer(
        objective_fn=objective_fn,
        bounds=bounds,
        swarmsize=args.swarmsize,
        w=args.w,
        c1=args.c1,
        c2=args.c2,
        vmax_factor=args.vmax_factor,
        seed=args.seed,
        verbose=True,
        track_history=args.save  # Track history if saving results
    )
    
    # Run optimization
    start = time.time()
    best_x, best_f, n_evals = pso.optimize(budget=args.budget)
    elapsed = time.time() - start
    
    # Convert best_x to PySpice params and show metrics
    best_params = params_to_pyspice(best_x, param_names)
    best_analysis = simulate_circuit(best_params, verbose=False)
    best_metrics = extract_metrics(best_analysis, verbose=True)
    
    print('\n' + '='*60)
    print(f'PSO finished. Best {args.objective}: {best_f:.6e}')
    print(f'Evaluations: {n_evals}, Time: {elapsed:.2f}s')
    print('='*60)
    
    if args.save:
        import json
        out = {
            'algorithm': 'PSO',
            'objective': args.objective,
            'best_value': float(best_f),
            'total_evals': int(n_evals),
            'time_sec': float(elapsed),
            'swarmsize': pso.swarmsize,
            'w': args.w,
            'c1': args.c1,
            'c2': args.c2,
            'param_names': param_names,
            'best_x': best_x.tolist()
        }
        
        # Add history if tracked
        if pso.history is not None:
            out['history'] = pso.history
        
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
        
        fname = f'PSO_{args.objective}_results.json'
        filepath = os.path.join(output_dir, fname)
        
        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'Saved results to {filepath}')


if __name__ == '__main__':
    main()
