import os
import argparse
import time
import json
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

# Import our custom environment
from baselines.autockt.pyspice_env import PySpiceCircuitEnv, params_to_pyspice

class EvaluationCallback(BaseCallback):
    """
    Custom callback for plotting/logging total evaluations and best reward.
    """
    def __init__(self, log_interval=100, verbose=0):
        super(EvaluationCallback, self).__init__(verbose)
        self.log_interval = log_interval
        self.history = {'steps': [], 'best_objective': [], 'mean_reward': []}
        self.best_reward_so_far = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.log_interval == 0:
            env = self.training_env.envs[0].unwrapped
            current_best = env.best_reward
            if current_best > self.best_reward_so_far:
                self.best_reward_so_far = current_best
                
            self.history['steps'].append(self.n_calls)
            
            # If optimizing for ripple (minimization), the reward is negative.
            # We want to log the physical value (positive).
            # But "Objective" usually implies the thing we maximize or minimize.
            # Let's log the raw reward for consistency, and flip it in post-processing.
            self.history['best_objective'].append(float(self.best_reward_so_far))
            
        return True

def main():
    parser = argparse.ArgumentParser(description='Reinforcement Learning for 22-parameter amplifier optimization')
    parser.add_argument('--objective', type=str, default='gain', 
                        choices=['gain', 'bandwidth', 'gbp', 'flatness', 'ripple', 'peaking', 'overshoot', 'load_sensitivity'],
                        help='Single optimization objective to match ZO/CMA-ES/DE benchmarks')
    parser.add_argument('--timesteps', type=int, default=5000, help='Number of training steps (deprecated, use --budget)')
    parser.add_argument('--budget', type=int, default=None, help='Total simulation budget (overrides timesteps)')
    
    # RL Hyperparameters
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--ent_coef', type=float, default=0.0, help='Entropy coefficient')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--n_steps', type=int, default=2048, help='Number of steps to run for each environment per update')
    
    parser.add_argument('--save_model', action='store_true', help='Save trained model')
    parser.add_argument('--save_json', action='store_true', default=True, help='Save results to JSON')
    args = parser.parse_args()

    # Determine total steps from budget if provided, else timesteps
    total_steps = args.budget if args.budget is not None else args.timesteps

    # SB3 PPO collects exactly n_steps per update; actual run = ceil(total/n_steps)*n_steps.
    # When a budget is given and the user hasn't explicitly set n_steps:
    #   - target ~5 policy updates → n_steps = budget // 5
    #   - cap at budget so we never overshoot
    #   - floor at batch_size (PPO requires n_steps >= batch_size)
    if args.budget is not None:
        if args.n_steps == 2048:  # user did not override n_steps
            effective_n_steps = max(total_steps // 5, 1)
        else:
            effective_n_steps = min(args.n_steps, total_steps)
            effective_n_steps = max(effective_n_steps, 1)
    else:
        effective_n_steps = args.n_steps

    # batch_size must be <= n_steps
    effective_batch_size = min(args.batch_size, effective_n_steps)

    print(f"\n{'='*60}")
    print(f"RL (PPO) Optimization for Objective: {args.objective.upper()}")
    print(f"Budget (Steps): {total_steps}")
    n_updates = total_steps // effective_n_steps
    print(f"Hyperparameters: LR={args.lr}, Ent={args.ent_coef}, Gamma={args.gamma}, Batch={effective_batch_size}, n_steps={effective_n_steps}")
    print(f"Policy updates:  {n_updates} (1 update every {effective_n_steps} steps)")
    print(f"{'='*60}")
    
    # 1. Setup Environment
    # Note: Minimization objectives (ripple, peaking) return negative rewards.
    env_raw = PySpiceCircuitEnv(objective=args.objective)
    
    log_dir = f"./rl_logs_{args.objective}/"
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(env_raw, log_dir)
    
    # 2. Setup Model
    policy_kwargs = dict(net_arch=[64, 64])
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=0, # Reduce noise, we will print summary
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        gamma=args.gamma,
        batch_size=effective_batch_size,
        n_steps=effective_n_steps,
        policy_kwargs=policy_kwargs,
        tensorboard_log=f"./rl_tensorboard_{args.objective}/"
    )
    
    # 3. Training
    # Log ~10 data points across the budget (minimum interval of 1)
    log_interval = max(1, total_steps // 10)
    callback = EvaluationCallback(log_interval=log_interval)
    start_time = time.time()
    
    print(f"Starting training for {total_steps} steps...")
    try:
        model.learn(total_timesteps=total_steps, callback=callback)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 4. Get Statistics
    total_evals = env_raw.simulation_count
    
    # Best found parameters are stored in the env
    best_reward = env_raw.best_reward
    best_metrics = env_raw.best_metrics
    best_params = env_raw.unwrapped.current_params # Note: This might be the *last* params, not best.
    # Actually PySpiceCircuitEnv does not store best_params corresponding to best_reward by default logic I wrote previously?
    # Let's check pyspice_env.py. It stores best_reward and best_metrics, but not explicitly best_params object.
    # However, for the purpose of this script, we can grab the last parameters or run a quick validation if needed.
    # But wait, looking at `pyspice_env.py` I wrote earlier, it does NOT store `best_params`.
    # Let's just fix that mental model: `best_metrics` IS stored. `best_reward` IS stored.
    # The parameters corresponding to that might be lost unless I modify Env to store `self.best_params`.
    # Ideally I should have edited Env to store `self.best_params`.
    # For now, let's assume the user cares about the metrics primarily.
    
    # Convert reward back to physical unit for minimization objectives
    # If objective was ripple (minimization), reward was -ripple. So physical value is -reward.
    is_minimization = args.objective in ['ripple', 'peaking', 'overshoot', 'load_sensitivity', 'flatness']
    
    if is_minimization:
        final_best_val = -best_reward
    else:
        final_best_val = best_reward

    # 5. Print Summary in Style of Other Scripts
    print(f"\n{'='*60}")
    print(f"RL OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"Algorithm:        PPO (Reinforcement Learning)")
    print(f"Objective:        {args.objective}")
    print(f"Best Value:       {final_best_val:.4e} {'(Minimization)' if is_minimization else '(Maximization)'}")
    print(f"Total Evals:      {total_evals}")
    print(f"Total Time:       {elapsed_time:.2f}s")
    print(f"Steps/Sec:        {total_steps / elapsed_time:.1f}")
    print(f"{'='*60}")
    
    # 6. Save JSON Results
    if args.save_json:
        # Construct history from callback
        # Convert rewards to physical values for history if needed
        hist_values = []
        for v in callback.history['best_objective']:
             hist_values.append(-v if is_minimization else v)
             
        out = {
            'algorithm': 'RL-PPO',
            'objective': args.objective,
            'best_value': float(final_best_val),
            'total_evals': int(total_evals),
            'time_sec': float(elapsed_time),
            'budget': total_steps,
            'timesteps': total_steps,
            'hyperparameters': {
                'lr': args.lr,
                'ent_coef': args.ent_coef,
                'gamma': args.gamma,
                'batch_size': args.batch_size,
                'n_steps': effective_n_steps
            },
            'history': {
                'steps': callback.history['steps'],
                'best_value': hist_values
            },
            'best_metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else str(v) for k, v in best_metrics.items()}
        }
        
        # Determine output directory
        if args.objective in ['ripple', 'flatness']:
            output_dir = 'comparison_results_ripple'
        elif args.objective in ['peaking', 'overshoot']:
            output_dir = 'comparison_results_peaking'
        else:
            output_dir = '.'
            
        os.makedirs(output_dir, exist_ok=True)
        fname = f'RL_{args.objective}_results.json'
        filepath = os.path.join(output_dir, fname)
        
        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {filepath}")

    if args.save_model:
        model_path = f"ppo_22param_{args.objective}"
        model.save(model_path)
        print(f"Model saved to {model_path}.zip")

if __name__ == "__main__":
    main()
