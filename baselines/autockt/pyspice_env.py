import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
import os

# Ensure we can import from the same directory
from circuits.circuit_22param import circuit_simulation
from circuits.circuit_22param.circuit_simulation import simulate_circuit, extract_metrics, param_bounds, params_to_pyspice, default_params, build_circuit
from circuits.circuit_22param.advanced_objectives import ripple_and_peaking, overshoot_pct, load_sensitivity_dB

class PySpiceCircuitEnv(gym.Env):
    """
    Reinforcement Learning Environment for the 22-parameter Two-Stage Amplifier.
    Supports single-objective optimization for benchmarking against ZO/CMA-ES/DE.
    """
    metadata = {'render.modes': ['console']}

    def __init__(self, target_specs=None, objective='gain'):
        super(PySpiceCircuitEnv, self).__init__()
        
        # Internal simulation counter
        self.simulation_count = 0
        
        # Objective selection
        self.objective = objective
        # print(f"Initializing RL Env with Objective: {self.objective}")
        
        self.target_specs = target_specs if target_specs else {}
        self.param_names = sorted(list(param_bounds.keys()))
        
        self.bounds_low = np.array([param_bounds[k][0] for k in self.param_names], dtype=np.float32)
        self.bounds_high = np.array([param_bounds[k][1] for k in self.param_names], dtype=np.float32)
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(self.param_names),), dtype=np.float32)
        
        # Metric keys include standard + advanced
        self.metric_keys = [
            'dc_gain_db', 'bandwidth_hz', 'gbp_hz', 'phase_at_unity_deg', 'flatness_db', 'peak_gain_db',
            'ripple_db', 'peaking_db', 'overshoot_pct', 'load_sensitivity_db'
        ]
        
        obs_dim = len(self.param_names) + len(self.metric_keys)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.current_params = {}
        self.current_metrics = {}
        self.best_reward = -np.inf
        self.best_metrics = {} # Initialize to empty dict

    def denormalize_action(self, action):
        action = np.clip(action, -1.0, 1.0)
        real_params_arr = (action + 1.0) / 2.0 * (self.bounds_high - self.bounds_low) + self.bounds_low
        return params_to_pyspice(real_params_arr, self.param_names)

    def normalize_params(self, params_dict):
        norm_params = []
        for i, name in enumerate(self.param_names):
            val = float(params_dict[name])
            low, high = self.bounds_low[i], self.bounds_high[i]
            norm = 2.0 * (val - low) / (high - low) - 1.0
            norm_params.append(norm)
        return np.array(norm_params, dtype=np.float32)

    def calculate_reward(self, metrics):
        """
        Calculate scalar reward based on the selected single objective.
        For minimization tasks (ripple, peaking, overshoot), reward is negative value.
        """
        if metrics is None:
            return -100.0 # Heavy penalty for simulation failure
            
        obj = self.objective
        
        # --- Maximization Objectives ---
        if obj == 'gain':
            return metrics['dc_gain_db']
        elif obj == 'bandwidth':
            return np.log10(metrics['bandwidth_hz'] + 1e-6)
        elif obj == 'gbp':
            # ZO scripts use MHz, let's align
            return metrics['gbp_hz'] / 1e6 
            
        # --- Minimization Objectives (Return Negative) ---
        elif obj == 'ripple':
            val = metrics.get('ripple_db', 100.0)
            # If ripple is infinite (no passband), penalty
            if val == float('inf'): return -100.0
            return -abs(val)
            
        elif obj == 'peaking':
            val = metrics.get('peaking_db', 100.0)
            return -abs(val)
            
        elif obj == 'overshoot':
            val = metrics.get('overshoot_pct', 100.0)
            return -abs(val)
            
        elif obj == 'load_sensitivity':
            val = metrics.get('load_sensitivity_db', 100.0)
            return -abs(val)
        
        elif obj == 'flatness':
            return -metrics.get('flatness_db', 100.0)
            
        else:
            return metrics['dc_gain_db']

    def _compute_all_metrics(self, params):
        """Compute both standard and advanced metrics."""
        self.simulation_count += 1
        metrics = {}
        try:
            # 1. Standard Simulation
            # Attempt with debug print if it fails
            analysis = simulate_circuit(params, verbose=False)
            
            if analysis is None:
                # If analysis is None, simulate_circuit caught an exception but maybe didn't print it fully or it was silent.
                # Let's verify parameter validity
                # print(f"DEBUG: Simulation returned None. Params sample: {list(params.values())[:3]}")
                return None
                
            std = extract_metrics(analysis, verbose=False)
            if std is None: 
                print("DEBUG: extract_metrics returned None")
                return None
            metrics.update(std)
            
            # 2. Advanced Metrics
            ripple, peaking, _ = ripple_and_peaking(build_circuit, params)
            overshoot = overshoot_pct(build_circuit, params)
            ls = load_sensitivity_dB(build_circuit, params)
            
            metrics['ripple_db'] = ripple
            metrics['peaking_db'] = peaking
            metrics['overshoot_pct'] = overshoot
            metrics['load_sensitivity_db'] = ls
            
            return metrics
        except Exception as e:
            print(f"CRITICAL ENV ERROR: {e}")
            import traceback
            traceback.print_exc()
            return None

    def step(self, action):
        params = self.denormalize_action(action)
        self.current_params = params
        
        metrics = self._compute_all_metrics(params)
        
        terminated = False
        truncated = False
        
        if metrics is None:
            reward = -100.0 # Heavier penalty for failure
        else:
            self.current_metrics = metrics
            reward = self.calculate_reward(metrics)
            
        # Update Best Reward
        if reward > self.best_reward:
            self.best_reward = reward
            if metrics is not None:
                self.best_metrics = self.current_metrics.copy()
             
        obs = self._get_obs()
        return obs, reward, terminated, truncated, {'metrics': self.current_metrics}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize near default parameters with noise
        defaults_arr = []
        for i, name in enumerate(self.param_names):
            if name in default_params:
                defaults_arr.append(float(default_params[name]))
            else:
                 defaults_arr.append((self.bounds_high[i] + self.bounds_low[i])/2)
        
        defaults_arr = np.array(defaults_arr)
        # Normalize to [-1, 1]
        defaults_norm = 2.0 * (defaults_arr - self.bounds_low) / (self.bounds_high - self.bounds_low) - 1.0
        
        # Add Exploration Noise
        # Reduced noise from 0.3 to 0.05 to ensure initial circuit is functional
        noise = np.random.normal(0, 0.05, size=len(defaults_norm))
        initial_action = np.clip(defaults_norm + noise, -1.0, 1.0)
        
        self.current_params = self.denormalize_action(initial_action)
        self.current_metrics = self._compute_all_metrics(self.current_params)
        
        if self.current_metrics is None:
             self.current_metrics = {k: 0.0 for k in self.metric_keys}

        return self._get_obs(), {}

    def _get_obs(self):
        param_vals = self.normalize_params(self.current_params)
        
        m = self.current_metrics
        def safe(k):
            val = m.get(k, 0.0) if m else 0.0
            if val == float('inf'): return 100.0 # Clip inf
            return val
            
        met_vals = np.array([safe(k) for k in self.metric_keys], dtype=np.float32)
        
        # Basic normalization for neural net stability
        # Gain ~ 40-80 -> scale by 100
        met_vals[0] /= 100.0 
        # BW ~ 1e6 -> log
        met_vals[1] = np.log10(met_vals[1] + 1e-6) / 7.0 
        # GBP ~ 1e7 -> log
        met_vals[2] = np.log10(met_vals[2] + 1e-6) / 7.0
        
        # Others can be raw or scaled. 
        # Ripple/Peaking usually small < 5. Overshoot < 20.
        
        return np.concatenate([param_vals, met_vals], dtype=np.float32)



