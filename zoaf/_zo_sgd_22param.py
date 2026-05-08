#!/usr/bin/env python3
"""
ZO-SGD with Multi-Restart Strategy for 22-parameter amplifier
零阶随机梯度下降 + 多重启策略

Matches the framework of advanced_intelligent_optimizer.py but uses SGD instead of CGD:
- Multi-restart from quasi-random candidates
- Stochastic gradient estimation (K random directions)
- Early convergence detection
- Adaptive parameter tuning

Usage:
  python zo_sgd_22param.py --objective gain --restarts 5 --candidates 10 --iterations 20 --K 4
"""

import argparse
import numpy as np
from datetime import datetime
import time
from typing import Tuple, List, Dict, Any, Optional
from scipy.stats import qmc, norm
from tqdm import tqdm

from circuits.circuit_22param.circuit_simulation import (
    simulate_circuit,
    extract_metrics,
    default_params,
    get_optimizable_params,
    params_to_pyspice,
    param_bounds
)


# ============================================================================
# Objective Functions for 22-parameter Circuit
# ============================================================================

def objective_gain_22param(params):
    """Maximize DC gain (dB)"""
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        metrics = extract_metrics(analysis, verbose=False)
        return metrics['dc_gain_db'] if metrics else -1000.0
    except:
        return -1000.0


def objective_bandwidth_22param(params):
    """Maximize -3dB bandwidth (MHz)"""
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        metrics = extract_metrics(analysis, verbose=False)
        return metrics['bandwidth_hz'] / 1e6 if metrics else -1000.0
    except:
        return -1000.0


def objective_gbp_22param(params):
    """Maximize Gain-Bandwidth Product (MHz)"""
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        metrics = extract_metrics(analysis, verbose=False)
        return metrics['gbp_hz'] / 1e6 if metrics else -1000.0
    except:
        return -1000.0


def objective_flatness_22param(params):
    """Minimize gain flatness (maximize -flatness)"""
    try:
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        analysis = simulate_circuit(params_dict, verbose=False)
        if analysis is None:
            return -1000.0
        metrics = extract_metrics(analysis, verbose=False)
        return -metrics['flatness_db'] if metrics else -1000.0
    except:
        return -1000.0


def objective_ripple_22param(params):
    """Minimize passband ripple (maximize -ripple)"""
    try:
        from circuits.circuit_22param.advanced_objectives import ripple_and_peaking
        from circuits.circuit_22param.circuit_simulation import build_circuit
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        ripple, _, _ = ripple_and_peaking(build_circuit, params_dict)
        return -ripple
    except:
        return -1000.0


def objective_peaking_22param(params):
    """Minimize high-frequency peaking (maximize -peaking)"""
    try:
        from circuits.circuit_22param.advanced_objectives import ripple_and_peaking
        from circuits.circuit_22param.circuit_simulation import build_circuit
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        _, peaking, _ = ripple_and_peaking(build_circuit, params_dict)
        return -peaking
    except:
        return -1000.0


def objective_overshoot_22param(params):
    """Minimize transient overshoot (maximize -overshoot)"""
    try:
        from circuits.circuit_22param.advanced_objectives import overshoot_pct
        from circuits.circuit_22param.circuit_simulation import build_circuit
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        os = overshoot_pct(build_circuit, params_dict)
        return -os
    except:
        return -1000.0


def objective_load_sensitivity_22param(params):
    """Minimize load sensitivity (maximize -sensitivity)"""
    try:
        from circuits.circuit_22param.advanced_objectives import load_sensitivity_dB
        from circuits.circuit_22param.circuit_simulation import build_circuit
        param_names = get_optimizable_params()
        params_dict = params_to_pyspice(np.array(params), param_names)
        ls = load_sensitivity_dB(build_circuit, params_dict)
        return -ls
    except:
        return -1000.0


# ============================================================================
# Helper Functions
# ============================================================================

def apply_bounds_22param(params: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Apply bounds to 22 circuit parameters"""
    return np.clip(params, bounds[:, 0], bounds[:, 1])


def sample_direction(d: int, dist='sphere') -> np.ndarray:
    """
    Sample a random direction vector.
    
    Parameters:
    -----------
    d : int
        Dimension
    dist : str
        'sphere' - uniform on unit sphere (Gaussian normalized)
        'rademacher' - ±1/√d coordinate-wise
    
    Returns:
    --------
    u : np.ndarray
        Direction vector (d,)
    """
    if dist == 'sphere':
        u = np.random.randn(d)
        u = u / np.linalg.norm(u)
    elif dist == 'rademacher':
        u = np.random.choice([-1, 1], size=d) / np.sqrt(d)
    else:
        raise ValueError(f"Unknown distribution: {dist}")
    
    return u


class QMCDirectionSampler:
    """
    Low-discrepancy (QMC) direction sampler using Sobol/Halton sequences.
    
    Provides more uniform coverage than i.i.d. random sampling.
    Single instance should be used throughout optimization for best coverage.
    """
    
    def __init__(self, d: int, dist: str = 'qmc_sphere', seed: int = 42, symmetric: bool = True):
        """
        Initialize QMC direction sampler.
        
        Args:
            d: Dimension
            dist: 'qmc_sphere' (uniform on sphere) or 'qmc_rademacher' (±1 patterns)
            seed: Random seed for scrambling
            symmetric: If True, generate pairs (u, -u) for perfect symmetry
        """
        self.d = d
        self.dist = dist
        self.symmetric = symmetric
        
        # Create Sobol engine (single instance for entire optimization)
        self.sobol = qmc.Sobol(d=d, scramble=True, seed=seed)
        
        # Constants for numerical stability
        self.eps = 1e-12
        
    def sample(self, K: int) -> np.ndarray:
        """
        Sample K direction vectors using QMC.
        
        Args:
            K: Number of directions to sample
            
        Returns:
            directions: Array of shape (K, d) with unit direction vectors
        """
        if self.symmetric:
            # Generate K//2 directions and add their negatives
            K_half = K // 2
            U = self.sobol.random(K_half)  # shape: (K//2, d), values in [0,1]
        else:
            U = self.sobol.random(K)
        
        if self.dist == 'qmc_sphere':
            # Transform to sphere via inverse normal CDF
            # Clip to avoid ppf(0) = -inf and ppf(1) = +inf
            U_clipped = np.clip(U, self.eps, 1 - self.eps)
            Z = norm.ppf(U_clipped)  # N(0,1) samples
            
            # Normalize each row to unit sphere
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            directions = Z / (norms + 1e-15)  # avoid division by zero
            
        elif self.dist == 'qmc_rademacher':
            # Binary ±1 pattern normalized by √d
            R = ((U > 0.5) * 2 - 1).astype(float)
            directions = R / np.sqrt(self.d)
            
        else:
            raise ValueError(f"Unknown QMC distribution: {self.dist}")
        
        if self.symmetric:
            # Concatenate with negatives for perfect symmetry
            directions = np.vstack([directions, -directions])
        
        return directions
    
    def reset(self):
        """Reset the QMC engine (use for restarts if needed)."""
        self.sobol.reset()


class CosineAnnealingScheduler:
    """
    Cosine annealing learning rate scheduler with optional warm restarts (SGDR).
    
    η_t = η_min + 0.5 * (η_max - η_min) * (1 + cos(π * t_cur / T_period))
    """
    
    def __init__(self, 
                 eta_max: float,
                 eta_min: float = None,
                 T_period: int = 10,
                 T_mult: int = 1,
                 warm_restarts: bool = False):
        """
        Initialize cosine annealing scheduler.
        
        Args:
            eta_max: Maximum learning rate
            eta_min: Minimum learning rate (default: eta_max * 0.1)
            T_period: Period of cosine cycle (in epochs)
            T_mult: Multiply T_period by this factor after each restart (only if warm_restarts=True)
            warm_restarts: Enable SGDR (stochastic gradient descent with warm restarts)
        """
        self.eta_max = eta_max
        self.eta_min = eta_min if eta_min is not None else eta_max * 0.1
        self.T_period = T_period
        self.T_mult = T_mult
        self.warm_restarts = warm_restarts
        
        # Internal state
        self.t_cur = 0  # Current step within period
        self.T_cur = T_period  # Current period length
        self.epoch = 0  # Global epoch counter
        
    def step(self) -> float:
        """
        Get learning rate for current step and advance counter.
        
        Returns:
            eta: Current learning rate
        """
        # Cosine annealing formula
        eta = self.eta_min + 0.5 * (self.eta_max - self.eta_min) * \
              (1 + np.cos(np.pi * self.t_cur / self.T_cur))
        
        # Advance counters
        self.t_cur += 1
        self.epoch += 1
        
        # Check for restart
        if self.warm_restarts and self.t_cur >= self.T_cur:
            self.restart()
        elif self.t_cur >= self.T_cur:
            # Without warm restarts, just cycle
            self.t_cur = 0
        
        return eta
    
    def restart(self):
        """Restart the cosine cycle (SGDR)."""
        self.t_cur = 0
        if self.T_mult > 1:
            self.T_cur = self.T_cur * self.T_mult
    
    def manual_restart(self):
        """Manually trigger a restart (e.g., when optimization stage changes)."""
        self.restart()
    
    def get_current_lr(self) -> float:
        """Get current learning rate without advancing."""
        return self.eta_min + 0.5 * (self.eta_max - self.eta_min) * \
               (1 + np.cos(np.pi * self.t_cur / self.T_cur))


def zo_sgd_gradient_estimate(
    params: np.ndarray,
    objective_func,
    K: int,
    mu: float,
    bounds: np.ndarray,
    dist: str = 'sphere',
    mode: str = 'two_point',
    qmc_sampler: Optional[QMCDirectionSampler] = None
) -> Tuple[np.ndarray, int]:
    """
    Estimate gradient using ZO-SGD with K random or QMC directions.
    
    使用自适应扰动：根据参数方向的尺度调整mu，
    确保大参数（电阻）和小参数（电容）都能得到合适的扰动。
    
    Parameters:
    -----------
    params : np.ndarray
        Current parameter values
    objective_func : callable
        Objective function to evaluate
    K : int
        Number of directions to sample
    mu : float
        Perturbation scale
    bounds : np.ndarray
        Parameter bounds
    dist : str
        Distribution type ('sphere', 'rademacher', 'qmc_sphere', 'qmc_rademacher')
    mode : str
        'two_point' or 'one_point' gradient estimator
    qmc_sampler : QMCDirectionSampler, optional
        QMC sampler instance (required if dist starts with 'qmc_')
    
    Returns:
    --------
    g_hat : np.ndarray
        Gradient estimate
    n_evals : int
        Number of function evaluations used
    """
    d = len(params)
    g_hat = np.zeros(d)
    n_evals = 0
    
    # Sample K directions (random or QMC)
    if dist.startswith('qmc_'):
        if qmc_sampler is None:
            raise ValueError("QMC sampler required for QMC distributions")
        U = qmc_sampler.sample(K)  # Already normalized directions
    else:
        # Original random sampling
        U = [sample_direction(d, dist) for _ in range(K)]
        U = np.array(U)
    
    if mode == 'two_point':
        # Two-point symmetric difference
        for u in U:
            # Adaptive perturbation size based on parameter scale in this direction
            # 计算该方向上参数的典型尺度
            direction_scale = np.sum(np.abs(params * u))  # Weighted by direction
            if direction_scale < 1e-10:
                direction_scale = 1.0
            adaptive_mu = mu * direction_scale
            
            params_plus = apply_bounds_22param(params + adaptive_mu * u, bounds)
            params_minus = apply_bounds_22param(params - adaptive_mu * u, bounds)
            
            f_plus = objective_func(params_plus.tolist())
            f_minus = objective_func(params_minus.tolist())
            n_evals += 2
            
            # Finite difference (normalized by actual adaptive_mu used)
            g_hat += ((f_plus - f_minus) / (2 * adaptive_mu)) * u
        
        g_hat /= K  # Average over K directions
    
    elif mode == 'one_point':
        # One-point Gaussian smoothing with adaptive perturbation
        for u in U:
            # Adaptive perturbation size
            direction_scale = np.sum(np.abs(params * u))
            if direction_scale < 1e-10:
                direction_scale = 1.0
            adaptive_mu = mu * direction_scale
            
            params_plus = apply_bounds_22param(params + adaptive_mu * u, bounds)
            f_plus = objective_func(params_plus.tolist())
            n_evals += 1
            
            # Gaussian smoothing: (d/μ) * f(x + μu) * u
            g_hat += (d / adaptive_mu) * f_plus * u
        
        g_hat /= K
    
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    # Gradient clipping
    max_grad_norm = 1000.0
    g_hat = np.clip(g_hat, -max_grad_norm, max_grad_norm)
    
    return g_hat, n_evals


# ============================================================================
# ZO-SGD Multi-Restart Optimizer Class
# ============================================================================

class ZOSGD22ParamOptimizer:
    def __init__(self,
                 n_initial_candidates: int = 10,
                 max_restarts: int = 5,
                 min_improvement_threshold: float = 5e-5,  # Less strict
                 stagnation_patience: int = 12,  # More patience
                 gradient_norm_threshold: float = 0.005,  # Less strict
                 K: int = 8,  # More directions for better gradient estimate
                 dist: str = 'sphere',
                 mode: str = 'two_point',
                 sampling_method: str = 'lhs',
                 perturb_seed: bool = False,
                 lr_decay: float = 0.95,
                 mu_decay: float = 0.95,
                 lr_schedule: str = 'exponential',
                 eta_max: float = 0.1,
                 eta_min: float = 0.01,
                 T_period: int = 10,
                 T_mult: int = 1,
                 cosine_warm_restarts: bool = False,
                 momentum_type: str = 'none',
                 momentum_beta: float = 0.9,
                 momentum_warmup_epochs: int = 0,
                 grad_clip: float = 0.0,
                 boundary_damp: float = 0.0):
        """
        ZO-SGD Multi-Restart Optimizer for 22-parameter circuit
        
        Args:
            n_initial_candidates: Number of initial candidate points
            max_restarts: Maximum number of restarts
            min_improvement_threshold: Minimum improvement for convergence
            stagnation_patience: Epochs to tolerate stagnation
            gradient_norm_threshold: Gradient norm threshold for convergence
            K: Number of random directions per gradient estimate
            dist: Direction distribution ('sphere', 'rademacher', 'qmc_sphere', 'qmc_rademacher')
            mode: Gradient estimator ('two_point' or 'one_point')
            sampling_method: Initial sampling ('lhs', 'sobol', 'halton', 'hybrid')
            perturb_seed: If True, use seed to control random perturbations for full reproducibility.
                         If False, only use seed for initial sampling (default behavior).
            lr_decay: Learning rate decay factor per epoch (for exponential schedule, default: 0.95)
            mu_decay: Perturbation scale decay factor per epoch (default: 0.95)
            lr_schedule: Learning rate schedule ('exponential' or 'cosine')
            eta_max: Maximum learning rate (for cosine schedule)
            eta_min: Minimum learning rate (for cosine schedule)
            T_period: Period of cosine cycle in epochs (for cosine schedule)
            T_mult: Multiply T_period after each restart (for cosine with warm restarts)
            cosine_warm_restarts: Enable SGDR (stochastic gradient descent with warm restarts)
            momentum_type: Momentum variant ('none', 'heavy_ball', 'nesterov')
            momentum_beta: Momentum coefficient β ∈ [0, 1), typically 0.85-0.95
            momentum_warmup_epochs: Linear warmup for beta (0.7 → beta over N epochs, 0=no warmup)
            grad_clip: Global gradient norm clipping threshold (0=no clipping)
            boundary_damp: Damping factor for momentum at boundaries [0, 1], 0=no damping
        """
        self.n_initial_candidates = n_initial_candidates
        self.max_restarts = max_restarts
        self.min_improvement_threshold = min_improvement_threshold
        self.stagnation_patience = stagnation_patience
        self.gradient_norm_threshold = gradient_norm_threshold
        self.K = K
        self.dist = dist
        self.mode = mode
        self.sampling_method = sampling_method
        self.perturb_seed = perturb_seed
        self.lr_decay = lr_decay
        self.mu_decay = mu_decay
        self.lr_schedule = lr_schedule
        self.eta_max = eta_max
        self.eta_min = eta_min
        self.T_period = T_period
        self.T_mult = T_mult
        self.cosine_warm_restarts = cosine_warm_restarts
        
        # Momentum parameters
        self.momentum_type = momentum_type
        self.momentum_beta = momentum_beta
        self.momentum_warmup_epochs = momentum_warmup_epochs
        self.grad_clip = grad_clip
        self.boundary_damp = boundary_damp
        
        self.candidate_points = []
        self.candidate_scores = []
        self.used_candidates = set()
        self.total_function_evaluations = 0
        
    def generate_candidates(self, param_names: List[str], bounds: np.ndarray, seed: int = 42) -> np.ndarray:
        """Generate candidate points using quasi-random sampling"""
        d = len(param_names)
        
        # Generate unit hypercube samples [0, 1]^d based on method
        if self.sampling_method == 'sobol':
            sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
            samples = sampler.random(self.n_initial_candidates)
        elif self.sampling_method == 'halton':
            sampler = qmc.Halton(d=d, scramble=True, seed=seed)
            samples = sampler.random(self.n_initial_candidates)
        elif self.sampling_method == 'lhs':
            sampler = qmc.LatinHypercube(d=d, seed=seed)
            samples = sampler.random(self.n_initial_candidates)
        elif self.sampling_method == 'hybrid':
            # Hybrid: 70% LHS + 30% Gaussian perturbations around center
            n_lhs = int(0.7 * self.n_initial_candidates)
            n_gaussian = self.n_initial_candidates - n_lhs
            
            # LHS component
            sampler_lhs = qmc.LatinHypercube(d=d, seed=seed)
            samples_lhs = sampler_lhs.random(n_lhs)
            
            # Gaussian component: perturb around center of parameter space
            np.random.seed(seed)
            samples_gaussian = np.random.normal(0.5, 0.15, size=(n_gaussian, d))
            samples_gaussian = np.clip(samples_gaussian, 0, 1)  # Ensure [0,1] bounds
            
            # Concatenate
            samples = np.vstack([samples_lhs, samples_gaussian])
        else:
            np.random.seed(seed)
            samples = np.random.uniform(0, 1, size=(self.n_initial_candidates, d))
        
        # Transform from unit hypercube to parameter space
        candidates = np.zeros((self.n_initial_candidates, d))
        for i in range(self.n_initial_candidates):
            for j in range(d):
                min_val, max_val = bounds[j]
                # Log-uniform for large-range parameters
                if max_val / min_val > 100:
                    log_min, log_max = np.log(min_val), np.log(max_val)
                    candidates[i, j] = np.exp(log_min + samples[i, j] * (log_max - log_min))
                else:
                    candidates[i, j] = min_val + samples[i, j] * (max_val - min_val)
        
        return candidates
    
    def evaluate_initial_candidates(self, candidates: np.ndarray, objective_func) -> None:
        """Evaluate all candidate points"""
        print("STEP 1: Generating and evaluating initial candidate points...")
        print("=" * 80)
        
        self.candidate_points = []
        self.candidate_scores = []
        
        for i, candidate in enumerate(candidates):
            score = objective_func(candidate.tolist())
            self.candidate_points.append(candidate)
            self.candidate_scores.append(score)
            self.total_function_evaluations += 1
            
            point_type = self.sampling_method.upper()
            print(f"  Candidate {i+1:3d} ({point_type:11s}): Score = {score:8.3f}")
        
        # Sort by score (descending)
        sorted_indices = np.argsort(self.candidate_scores)[::-1]
        self.candidate_points = [self.candidate_points[i] for i in sorted_indices]
        self.candidate_scores = [self.candidate_scores[i] for i in sorted_indices]
        
        print("\n" + "=" * 80)
        print("SAMPLING SUMMARY")
        print("=" * 80)
        print(f"Total samples collected: {len(self.candidate_scores)}")
        print(f"Sampling method: {self.sampling_method.upper()}")
        print(f"Objective statistics:")
        print(f"  Best:  {max(self.candidate_scores):.4f}")
        print(f"  Worst: {min(self.candidate_scores):.4f}")
        print(f"  Mean:  {np.mean(self.candidate_scores):.4f}")
        print(f"  Std:   {np.std(self.candidate_scores):.4f}")
        print("=" * 80)
    
    def detect_convergence(self, recent_improvements: List[float], recent_grad_norms: List[float]) -> Tuple[bool, str, Dict]:
        """Detect convergence using sliding window statistics"""
        window_size = self.stagnation_patience
        
        if len(recent_improvements) < window_size:
            return False, "Not enough history", {}
        
        recent_impr = recent_improvements[-window_size:]
        recent_grads = recent_grad_norms[-window_size:]
        
        avg_improvement = np.mean(recent_impr)
        avg_grad_norm = np.mean(recent_grads)
        
        # Trend analysis
        x = np.arange(len(recent_impr))
        if len(recent_impr) > 2:
            trend_slope = np.polyfit(x, recent_impr, 1)[0]
        else:
            trend_slope = 0
        
        criteria = {
            'avg_improvement': avg_improvement,
            'avg_grad_norm': avg_grad_norm,
            'trend_slope': trend_slope
        }
        
        # Detection rules
        improvement_stagnant = avg_improvement < self.min_improvement_threshold
        gradient_too_small = avg_grad_norm < self.gradient_norm_threshold
        
        reasons = []
        if improvement_stagnant:
            reasons.append(f"Avg improvement {avg_improvement:.2e} < threshold")
        if gradient_too_small:
            reasons.append(f"Avg gradient {avg_grad_norm:.2e} < threshold")
        
        converged = len(reasons) >= 2
        reason_str = "; ".join(reasons) if reasons else "No convergence"
        
        return converged, reason_str, criteria
    
    def select_next_candidate(self, restart_num: int) -> Tuple[np.ndarray, int, str]:
        """Select next candidate for restart"""
        n_candidates = len(self.candidate_points)
        unused = [i for i in range(n_candidates) if i not in self.used_candidates]
        
        if not unused:
            # Resample
            idx = np.random.choice(n_candidates)
            strategy = "resample"
        elif restart_num == 0:
            # Start with best
            idx = unused[0]
            strategy = "best"
        elif restart_num <= 2:
            # Top candidates
            idx = unused[min(restart_num, len(unused)-1)]
            strategy = "top"
        else:
            # Random from unused
            idx = np.random.choice(unused)
            strategy = "explore"
        
        self.used_candidates.add(idx)
        candidate = self.candidate_points[idx].copy()
        score = self.candidate_scores[idx]
        
        print(f"Selected candidate #{idx+1} (strategy: {strategy}, score: {score:.3f})")
        return candidate, idx, strategy
    
    def single_restart_sgd(self,
                          start_params: np.ndarray,
                          objective_func,
                          objective_name: str,
                          restart_id: int,
                          bounds: np.ndarray,
                          max_iterations: int = 20,
                          initial_lr: float = 0.05,
                          initial_mu: float = 0.3,
                          qmc_sampler: Optional[QMCDirectionSampler] = None,
                          cosine_scheduler: Optional[CosineAnnealingScheduler] = None) -> Tuple[np.ndarray, float, Dict]:
        """Single restart optimization using ZO-SGD with optional momentum (Heavy-Ball or Nesterov)"""
        
        current_params = start_params.copy()
        current_obj = objective_func(current_params.tolist())
        self.total_function_evaluations += 1
        
        best_obj = current_obj
        best_params = current_params.copy()
        
        print(f"\n--- RESTART #{restart_id} (Max Iterations: {max_iterations}) ---")
        print(f"Starting {objective_name.upper()}: {current_obj:.3f}")
        if self.momentum_type != 'none':
            print(f"Momentum: {self.momentum_type.upper()} (β={self.momentum_beta:.3f}, warmup={self.momentum_warmup_epochs})")
        
        # Initialize momentum vector (reset for each restart)
        d = len(current_params)
        momentum = np.zeros(d)
        
        # History tracking
        recent_improvements = []
        recent_grad_norms = []
        prev_obj = current_obj
        
        # Convergence history tracking
        history = {
            'epochs': [],
            'current_obj': [],
            'best_obj': [],
            'improvement': [],
            'grad_norm': [],
            'lr': [],
            'mu': [],
            'momentum_norm': [],  # Track momentum magnitude
            'beta_effective': []  # Track effective beta (during warmup)
        }
        
        # Add epoch 0 (initial sampling best point)
        history['epochs'].append(0)
        history['current_obj'].append(current_obj)
        history['best_obj'].append(best_obj)
        history['improvement'].append(0.0)
        history['grad_norm'].append(0.0)
        history['lr'].append(initial_lr)
        history['mu'].append(initial_mu)
        history['momentum_norm'].append(0.0)
        history['beta_effective'].append(0.0)
        
        # Initialize learning rate and perturbation
        current_lr = initial_lr
        current_mu = initial_mu
        
        # Setup learning rate schedule
        if self.lr_schedule == 'cosine' and cosine_scheduler is not None:
            cosine_scheduler.manual_restart()
        elif self.lr_schedule == 'exponential':
            lr_decay = self.lr_decay
        else:
            lr_decay = self.lr_decay
        
        # Always use exponential decay for mu
        mu_decay = self.mu_decay
        
        # Metrics
        restart_metrics = {
            'early_convergence': False,
            'max_gradient_norm': 0.0,
            'max_momentum_norm': 0.0,
            'total_improvement': 0.0,
            'evals_used': 1
        }
        
        for epoch in range(1, max_iterations + 1):
            # Update learning rate based on schedule
            if self.lr_schedule == 'cosine' and cosine_scheduler is not None:
                current_lr = cosine_scheduler.step()
            elif self.lr_schedule == 'exponential':
                current_lr *= lr_decay
            
            # Always decay mu exponentially
            current_mu *= mu_decay
            
            # Compute effective beta (with warmup)
            if self.momentum_warmup_epochs > 0 and epoch <= self.momentum_warmup_epochs:
                # Linear warmup: 0.7 → momentum_beta
                beta_effective = 0.7 + (self.momentum_beta - 0.7) * (epoch / self.momentum_warmup_epochs)
            else:
                beta_effective = self.momentum_beta
            
            # ============================================================
            # MOMENTUM-SPECIFIC GRADIENT ESTIMATION
            # ============================================================
            
            if self.momentum_type == 'nesterov':
                # Nesterov: lookahead first, then estimate gradient at lookahead point
                x_look = current_params + beta_effective * momentum
                x_look = apply_bounds_22param(x_look, bounds)
                
                # Estimate gradient at lookahead point
                grad, n_evals = zo_sgd_gradient_estimate(
                    x_look,  # ← Key difference: gradient at lookahead point
                    objective_func,
                    self.K,
                    current_mu,
                    bounds,
                    self.dist,
                    self.mode,
                    qmc_sampler=qmc_sampler
                )
            else:
                # Heavy-Ball or no momentum: estimate gradient at current point
                grad, n_evals = zo_sgd_gradient_estimate(
                    current_params,  # ← Standard: gradient at current point
                    objective_func,
                    self.K,
                    current_mu,
                    bounds,
                    self.dist,
                    self.mode,
                    qmc_sampler=qmc_sampler
                )
            
            self.total_function_evaluations += n_evals
            restart_metrics['evals_used'] += n_evals
            
            # ============================================================
            # GRADIENT CLIPPING (optional)
            # ============================================================
            grad_norm = float(np.linalg.norm(grad))
            if self.grad_clip > 0 and grad_norm > self.grad_clip:
                grad = grad * (self.grad_clip / grad_norm)
                grad_norm = self.grad_clip
            
            restart_metrics['max_gradient_norm'] = max(restart_metrics['max_gradient_norm'], grad_norm)
            recent_grad_norms.append(grad_norm)
            
            # ============================================================
            # MOMENTUM UPDATE
            # ============================================================
            if self.momentum_type in ['heavy_ball', 'nesterov']:
                # m_{t+1} = β * m_t + (1 - β) * g_hat
                momentum = beta_effective * momentum + (1 - beta_effective) * grad
            else:
                # No momentum: just use gradient
                momentum = grad
            
            momentum_norm = float(np.linalg.norm(momentum))
            restart_metrics['max_momentum_norm'] = max(restart_metrics['max_momentum_norm'], momentum_norm)
            
            # ============================================================
            # PARAMETER UPDATE
            # ============================================================
            new_params = current_params + current_lr * momentum
            new_params_clipped = apply_bounds_22param(new_params, bounds)
            
            # ============================================================
            # BOUNDARY DAMPING (optional)
            # ============================================================
            if self.boundary_damp > 0 and self.momentum_type != 'none':
                for i in range(d):
                    # If we hit lower bound and momentum is negative, damp it
                    if new_params_clipped[i] == bounds[i, 0] and momentum[i] < 0:
                        momentum[i] *= self.boundary_damp
                    # If we hit upper bound and momentum is positive, damp it
                    elif new_params_clipped[i] == bounds[i, 1] and momentum[i] > 0:
                        momentum[i] *= self.boundary_damp
            
            # Evaluate new point
            new_obj = objective_func(new_params_clipped.tolist())
            self.total_function_evaluations += 1
            restart_metrics['evals_used'] += 1
            
            improvement = new_obj - prev_obj
            recent_improvements.append(max(improvement, 0))
            
            # Update current and best
            if new_obj > current_obj:
                current_params = new_params_clipped
                current_obj = new_obj
                status = "↑"
                if new_obj > best_obj:
                    best_obj = new_obj
                    best_params = new_params_clipped.copy()
                    status = "↑↑"
            else:
                current_params = new_params_clipped
                current_obj = new_obj
                status = "="
            
            # Record history
            history['epochs'].append(epoch)
            history['current_obj'].append(current_obj)
            history['best_obj'].append(best_obj)
            history['improvement'].append(improvement)
            history['grad_norm'].append(grad_norm)
            history['lr'].append(current_lr)
            history['mu'].append(current_mu)
            history['momentum_norm'].append(momentum_norm)
            history['beta_effective'].append(beta_effective)
            
            # Print epoch details
            momentum_str = f"||m||={momentum_norm:.2e}" if self.momentum_type != 'none' else ""
            print(f"  Epoch {epoch:3d}: {objective_name.upper()} = {current_obj:8.4f} (best: {best_obj:8.4f}) | "
                  f"Δ = {improvement:+.2e} | ||g||={grad_norm:.2e} {momentum_str} | lr={current_lr:.2e} | {status}")
            
            # Check convergence
            if len(recent_improvements) >= self.stagnation_patience:
                converged, reason, _ = self.detect_convergence(recent_improvements, recent_grad_norms)
                if converged:
                    print(f"  >>> Restart {restart_id} converged early at epoch {epoch}: {reason}")
                    restart_metrics['early_convergence'] = True
                    break
            
            prev_obj = new_obj
        
        restart_metrics['total_improvement'] = best_obj - objective_func(start_params.tolist())
        restart_metrics['epochs_completed'] = epoch
        restart_metrics['final_grad_norm'] = grad_norm
        restart_metrics['final_momentum_norm'] = momentum_norm
        restart_metrics['history'] = history
        
        print(f"Restart #{restart_id}: Final {objective_name.upper()} = {best_obj:.3f}")
        
        return best_params, best_obj, restart_metrics
    
    def optimize(self,
                objective_func,
                objective_name: str,
                param_names: List[str],
                bounds: np.ndarray,
                seed: int = 42,
                max_iterations: int = 20,
                initial_lr: float = 0.05,
                initial_mu: float = 0.3) -> Tuple[np.ndarray, float, Dict]:
        """
        Main optimization workflow with multi-restart
        
        Args:
            seed: Random seed. Behavior depends on self.perturb_seed:
                  - If perturb_seed=False: Only controls initial sampling (default)
                  - If perturb_seed=True: Controls all randomness (full reproducibility)
        """
        optimization_start_time = time.time()
        
        # Set global random seed based on perturb_seed flag
        if self.perturb_seed:
            # Full reproducibility: control all random operations
            np.random.seed(seed)
            seed_mode = "Full (sampling + perturbations)"
        else:
            # Default: only seed initial sampling, perturbations remain stochastic
            seed_mode = "Partial (sampling only)"
        
        print("=" * 80)
        print("ZERO-ORDER STOCHASTIC GRADIENT DESCENT (ZO-SGD)")
        print("=" * 80)
        print(f"Objective: {objective_name.upper()}")
        print(f"Parameters: {len(param_names)}")
        print(f"Initial candidates: {self.n_initial_candidates}")
        print(f"Max restarts: {self.max_restarts}")
        print(f"K (directions/step): {self.K}")
        print(f"Mode: {self.mode}")
        print(f"Distribution: {self.dist}")
        print(f"Sampling: {self.sampling_method}")
        print(f"LR Schedule: {self.lr_schedule}")
        if self.lr_schedule == 'cosine':
            print(f"  η_max={self.eta_max}, η_min={self.eta_min}, T_period={self.T_period}")
            if self.cosine_warm_restarts:
                print(f"  Warm restarts enabled (T_mult={self.T_mult})")
        print(f"Momentum: {self.momentum_type.upper()}")
        if self.momentum_type != 'none':
            print(f"  β={self.momentum_beta}, warmup={self.momentum_warmup_epochs} epochs")
            if self.grad_clip > 0:
                print(f"  Gradient clipping: ||g|| ≤ {self.grad_clip}")
            if self.boundary_damp > 0:
                print(f"  Boundary damping: {self.boundary_damp}")
        print(f"Random seed mode: {seed_mode}")
        
        if self.mode == 'two_point':
            evals_per_grad = 2 * self.K
        else:
            evals_per_grad = self.K
        print(f"Evals per gradient: {evals_per_grad} (+ 1 for update)")
        print("=" * 80)
        
        # Initialize QMC sampler if using QMC distributions
        qmc_sampler = None
        if self.dist.startswith('qmc_'):
            d = len(param_names)
            qmc_sampler = QMCDirectionSampler(
                d=d,
                dist=self.dist,
                seed=seed,
                symmetric=True  # Use symmetric pairs for two-point estimator
            )
            print(f"✓ QMC Direction Sampler initialized ({self.dist}, symmetric pairs)")
        
        # Initialize Cosine Annealing Scheduler if using cosine schedule
        cosine_scheduler = None
        if self.lr_schedule == 'cosine':
            cosine_scheduler = CosineAnnealingScheduler(
                eta_max=self.eta_max,
                eta_min=self.eta_min,
                T_period=self.T_period,
                T_mult=self.T_mult,
                warm_restarts=self.cosine_warm_restarts
            )
            print(f"✓ Cosine Annealing Scheduler initialized")
        print("=" * 80)
        
        # Step 1: Generate and evaluate candidates
        candidates = self.generate_candidates(param_names, bounds, seed)
        self.evaluate_initial_candidates(candidates, objective_func)
        
        # Step 2: Multi-restart optimization
        global_best_params = None
        global_best_obj = -np.inf
        all_restart_results = []
        
        for restart_num in range(self.max_restarts):
            if restart_num == 0:
                start_point = self.candidate_points[0].copy()
                self.used_candidates.add(0)
            else:
                start_point, _, _ = self.select_next_candidate(restart_num)
            
            # Single restart
            best_params, best_obj, metrics = self.single_restart_sgd(
                start_point,
                objective_func,
                objective_name,
                restart_num + 1,
                bounds,
                max_iterations,
                initial_lr,
                initial_mu,
                qmc_sampler=qmc_sampler,
                cosine_scheduler=cosine_scheduler
            )
            
            if best_obj > global_best_obj:
                global_best_obj = best_obj
                global_best_params = best_params.copy()
                print(f"NEW GLOBAL BEST: {global_best_obj:.3f}")
            
            all_restart_results.append({
                'restart_id': restart_num + 1,
                'final_score': best_obj,
                'restart_metrics': metrics
            })
        
        # Final summary
        total_time = time.time() - optimization_start_time
        
        print("\n" + "=" * 80)
        print("OPTIMIZATION COMPLETE")
        print("=" * 80)
        print(f"Global Best {objective_name.upper()}: {global_best_obj:.3f}")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Total function evaluations: {self.total_function_evaluations}")
        print(f"Evaluations per second: {self.total_function_evaluations/total_time:.2f}")
        
        early_stops = sum(1 for r in all_restart_results if r['restart_metrics']['early_convergence'])
        print(f"Early convergences: {early_stops}/{self.max_restarts}")
        print("=" * 80)
        
        summary = {
            'global_best_obj': global_best_obj,
            'global_best_params': global_best_params,
            'all_restarts': all_restart_results,
            'total_time': total_time,
            'total_evaluations': self.total_function_evaluations
        }
        
        return global_best_params, global_best_obj, summary


# ============================================================================
# Visualization Functions
# ============================================================================

def plot_convergence_history(summary: Dict, objective_name: str):
    """
    Plot convergence history for all restarts
    
    Parameters:
    -----------
    summary : dict
        Optimization summary containing all_restarts with history
    objective_name : str
        Name of the objective for labeling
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
    fig.suptitle(f'ZO-SGD Convergence History - {objective_name.upper()}', fontsize=16)
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_restarts))
    
    for idx, restart_info in enumerate(all_restarts):
        restart_id = restart_info['restart_id']
        history = restart_info['restart_metrics'].get('history', {})
        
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
                       markersize=3, label=f'{label} (current)')
        axes[0, 0].plot(epochs, best_obj, '-', color=color, linewidth=2, 
                       label=f'{label} (best)')
        
        # Plot 2: Improvement vs epoch
        axes[0, 1].plot(epochs, improvement, '-o', color=color, alpha=0.6, 
                       markersize=3, label=label)
        
        # Plot 3: Gradient norm vs epoch
        axes[1, 0].semilogy(epochs, grad_norm, '-o', color=color, alpha=0.6, 
                           markersize=3, label=label)
        
        # Plot 4: Learning rate & mu vs epoch
        if 'lr' in history and 'mu' in history:
            lr = history['lr']
            mu = history['mu']
            axes[1, 1].semilogy(epochs, lr, '-', color=color, alpha=0.7, 
                               linewidth=2, label=f'{label} (lr)')
            axes[1, 1].semilogy(epochs, mu, '--', color=color, alpha=0.7, 
                               linewidth=2, label=f'{label} (μ)')
    
    # Configure subplots
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel(f'{objective_name.upper()}')
    axes[0, 0].set_title('Objective Value')
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Improvement')
    axes[0, 1].set_title('Per-Epoch Improvement')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Gradient Norm')
    axes[1, 0].set_title('Gradient Norm (log scale)')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Parameter Value')
    axes[1, 1].set_title('Learning Rate & Perturbation (log scale)')
    axes[1, 1].legend(fontsize=8, ncol=2)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    filename = f'zo_sgd_{objective_name}_convergence.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Convergence plot saved to: {filename}')
    
    plt.show()


# ============================================================================
# Main CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ZO-SGD with Multi-Restart for 22-parameter amplifier',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--objective',
                        choices=['gain', 'bandwidth', 'gbp', 'flatness', 
                                'ripple', 'peaking', 'overshoot', 'load_sensitivity'],
                        default='gain',
                        help='Optimization objective')
    parser.add_argument('--candidates', type=int, default=10,
                        help='Number of initial candidates')
    parser.add_argument('--restarts', type=int, default=5,
                        help='Maximum number of restarts')
    parser.add_argument('--iterations', type=int, default=20,
                        help='Maximum iterations per restart')
    parser.add_argument('--K', type=int, default=8,
                        help='Number of random directions per gradient estimate')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Initial learning rate')
    parser.add_argument('--mu', type=float, default=0.05,
                        help='Initial perturbation scale')
    parser.add_argument('--mode',
                        choices=['two_point', 'one_point'],
                        default='two_point',
                        help='Gradient estimator mode')
    parser.add_argument('--dist',
                        choices=['sphere', 'rademacher', 'qmc_sphere', 'qmc_rademacher'],
                        default='sphere',
                        help='Direction sampling distribution (qmc_* for low-discrepancy sequences)')
    parser.add_argument('--sampling',
                        choices=['lhs', 'sobol', 'halton', 'hybrid'],
                        default='lhs',
                        help='Initial sampling method')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--perturb_seed', type=int, choices=[0, 1], default=0,
                        help='Control seed scope: 0=sampling only (default), 1=full reproducibility (sampling+perturbations)')
    parser.add_argument('--lr_schedule',
                        choices=['exponential', 'cosine'],
                        default='exponential',
                        help='Learning rate schedule type')
    parser.add_argument('--lr_decay', type=float, default=0.95,
                        help='Learning rate decay factor per epoch (for exponential schedule)')
    parser.add_argument('--mu_decay', type=float, default=0.95,
                        help='Perturbation scale decay factor per epoch')
    parser.add_argument('--eta_max', type=float, default=None,
                        help='Maximum learning rate (for cosine schedule, default: same as --lr)')
    parser.add_argument('--eta_min', type=float, default=None,
                        help='Minimum learning rate (for cosine schedule, default: eta_max * 0.1)')
    parser.add_argument('--T_period', type=int, default=10,
                        help='Period of cosine cycle in epochs (for cosine schedule)')
    parser.add_argument('--T_mult', type=int, default=1,
                        help='Multiply T_period after each restart (for cosine with warm restarts)')
    parser.add_argument('--cosine_warm_restarts', action='store_true',
                        help='Enable warm restarts for cosine schedule (SGDR)')
    parser.add_argument('--momentum',
                        choices=['none', 'heavy_ball', 'nesterov'],
                        default='none',
                        help='Momentum type: none, heavy_ball (classic), or nesterov (lookahead)')
    parser.add_argument('--momentum_beta', type=float, default=0.9,
                        help='Momentum coefficient β ∈ [0, 1), typically 0.85-0.95')
    parser.add_argument('--momentum_warmup', type=int, default=0,
                        help='Linear warmup epochs for β (0.7 → beta), 0=no warmup')
    parser.add_argument('--grad_clip', type=float, default=0.0,
                        help='Gradient norm clipping threshold (0=no clipping)')
    parser.add_argument('--boundary_damp', type=float, default=0.0,
                        help='Momentum damping at boundaries [0, 1], 0=no damping, 0.2=recommended')
    parser.add_argument('--save', action='store_true',
                        help='Save results to JSON')
    parser.add_argument('--save_history', action='store_true',
                        help='Save detailed convergence history for each restart')
    parser.add_argument('--plot_history', action='store_true',
                        help='Plot convergence history')
    
    args = parser.parse_args()
    
    print('=' * 80)
    print('ZO-SGD: Zero-Order Stochastic Gradient Descent')
    print('22-Parameter Amplifier Optimization')
    print('=' * 80)
    print(f'Time: {datetime.now().isoformat()}')
    print(f'Objective: {args.objective}')
    print(f'K (directions): {args.K}')
    print(f'Mode: {args.mode}')
    print(f'Sampling: {args.sampling}')
    print(f'Perturb seed: {"Enabled (full reproducibility)" if args.perturb_seed else "Disabled (sampling only)"}')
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
    
    # Determine eta_max and eta_min for cosine schedule
    if args.lr_schedule == 'cosine':
        eta_max = args.eta_max if args.eta_max is not None else args.lr
        eta_min = args.eta_min if args.eta_min is not None else eta_max * 0.1
    else:
        eta_max = args.lr
        eta_min = args.lr * 0.1
    
    # Create optimizer
    optimizer = ZOSGD22ParamOptimizer(
        n_initial_candidates=args.candidates,
        max_restarts=args.restarts,
        K=args.K,
        dist=args.dist,
        mode=args.mode,
        sampling_method=args.sampling,
        perturb_seed=bool(args.perturb_seed),
        lr_decay=args.lr_decay,
        mu_decay=args.mu_decay,
        lr_schedule=args.lr_schedule,
        eta_max=eta_max,
        eta_min=eta_min,
        T_period=args.T_period,
        T_mult=args.T_mult,
        cosine_warm_restarts=args.cosine_warm_restarts,
        momentum_type=args.momentum,
        momentum_beta=args.momentum_beta,
        momentum_warmup_epochs=args.momentum_warmup,
        grad_clip=args.grad_clip,
        boundary_damp=args.boundary_damp
    )
    
    # Run optimization
    start_time = time.time()
    
    best_params, best_obj, summary = optimizer.optimize(
        objective_func=objective_func,
        objective_name=args.objective,
        param_names=param_names,
        bounds=bounds,
        seed=args.seed,
        max_iterations=args.iterations,
        initial_lr=args.lr,
        initial_mu=args.mu
    )
    
    elapsed_time = time.time() - start_time
    
    print(f'\nBest objective: {best_obj:.4f}')
    print(f'Time (s): {summary["total_time"]:.2f}')
    
    # Plot convergence history
    if args.plot_history:
        plot_convergence_history(summary, args.objective)
    
    # Save results
    if args.save:
        results = {
            'objective': args.objective,
            'best_value': float(best_obj),
            'best_params': best_params.tolist(),
            'param_names': param_names,
            'total_time': summary['total_time'],
            'total_evaluations': summary['total_evaluations'],
            'algorithm': 'ZO-SGD',
            'config': {
                'candidates': args.candidates,
                'K': args.K,
                'mode': args.mode,
                'dist': args.dist,
                'sampling': args.sampling,
                'restarts': args.restarts,
                'iterations': args.iterations,
                'lr': args.lr,
                'mu': args.mu,
                'lr_schedule': args.lr_schedule,
                'lr_decay': args.lr_decay,
                'mu_decay': args.mu_decay,
                'eta_max': eta_max if args.lr_schedule == 'cosine' else None,
                'eta_min': eta_min if args.lr_schedule == 'cosine' else None,
                'T_period': args.T_period if args.lr_schedule == 'cosine' else None,
                'T_mult': args.T_mult if args.lr_schedule == 'cosine' else None,
                'cosine_warm_restarts': args.cosine_warm_restarts if args.lr_schedule == 'cosine' else None,
                'momentum_type': args.momentum,
                'momentum_beta': args.momentum_beta if args.momentum != 'none' else None,
                'momentum_warmup': args.momentum_warmup if args.momentum != 'none' else None,
                'grad_clip': args.grad_clip if args.grad_clip > 0 else None,
                'boundary_damp': args.boundary_damp if args.boundary_damp > 0 else None,
                'seed': args.seed,
                'perturb_seed': args.perturb_seed
            }
        }
        
        # Add convergence history if requested
        if args.save_history:
            results['convergence_history'] = []
            for restart_info in summary['all_restarts']:
                restart_id = restart_info['restart_id']
                history = restart_info['restart_metrics'].get('history', {})
                results['convergence_history'].append({
                    'restart_id': restart_id,
                    'epochs': history.get('epochs', []),
                    'current_obj': history.get('current_obj', []),
                    'best_obj': history.get('best_obj', []),
                    'improvement': history.get('improvement', []),
                    'grad_norm': history.get('grad_norm', []),
                    'lr': history.get('lr', []),
                    'mu': history.get('mu', []),
                    'momentum_norm': history.get('momentum_norm', []),
                    'beta_effective': history.get('beta_effective', [])
                })
        
        import json
        filename = f'zo_sgd_{args.objective}_result.json'
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Results saved to: {filename}')
    
    print('=' * 80)


if __name__ == '__main__':
    main()
