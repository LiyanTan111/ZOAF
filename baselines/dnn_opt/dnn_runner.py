import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import pickle
import time
import json
from tqdm import tqdm

# Add parent directory to path to import env
from baselines.autockt.pyspice_env import PySpiceCircuitEnv
from baselines.dnn_opt.dnn_models import Regressor, Actor

class DNNOptimizer:
    def __init__(self, data_dir='dnn_data'):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize an environment to get dimensions and bounds
        self.env = PySpiceCircuitEnv(objective='gain') # Objective doesn't matter for structure
        self.param_names = self.env.param_names
        self.metric_keys = [
            'dc_gain_db', 'bandwidth_hz', 'gbp_hz', 'phase_at_unity_deg', 
            'ripple_db', 'peaking_db', 'overshoot_pct'
        ]
        
        self.param_dim = len(self.param_names)
        self.metric_dim = len(self.metric_keys)
        
        self.regressor_path = os.path.join(self.data_dir, 'regressor.pth')
        self.actor_path = os.path.join(self.data_dir, 'actor.pth')
        self.scalers_path = os.path.join(self.data_dir, 'scalers.pkl')
        self.time_log_path = os.path.join(self.data_dir, 'time_stats.json')

    def _log_time(self, key, duration):
        data = {}
        if os.path.exists(self.time_log_path):
            with open(self.time_log_path, 'r') as f:
                try:
                    data = json.load(f)
                except:
                    pass
        data[key] = duration
        with open(self.time_log_path, 'w') as f:
            json.dump(data, f, indent=4)

    def _print_total_stats(self):
        if not os.path.exists(self.time_log_path):
            return
        with open(self.time_log_path, 'r') as f:
            data = json.load(f)
        
        t_c = data.get('collect', 0.0)
        t_t = data.get('train', 0.0)
        t_o = data.get('optimize', 0.0)
        total = t_c + t_t + t_o
        
        print("\n" + "="*50)
        print("       DNN-Opt Execution Time Statistics")
        print("="*50)
        print(f"1. Data Collection : {t_c:.4f} s")
        print(f"2. Model Training  : {t_t:.4f} s")
        print(f"3. Optimization    : {t_o:.4f} s")
        print("-" * 30)
        print(f"TOTAL TIME         : {total:.4f} s")
        print("="*50 + "\n")

    def collect_data(self, samples=1000):
        start_time = time.time()
        print(f"[*] Collecting {samples} data points via simulation...")
        
        X = [] # Parameters
        Y = [] # Metrics
        
        # Use Latin Hypercube Sampling logic (simplified as random for now or leveraging env reset)
        # We can just use the Env's random reset mechanics + noise but we need full random coverage.
        # Actually proper random sampling in [-1, 1] is effectively what env.action_space.sample() does
        
        for i in tqdm(range(samples)):
            # Random Action in [-1, 1]
            action = np.random.uniform(-1, 1, size=self.param_dim).astype(np.float32)
            
            # Get Physical Params
            params = self.env.denormalize_action(action)
            
            # Simulate
            metrics = self.env._compute_all_metrics(params)
            
            if metrics is not None:
                # Construct Metric Vector
                y_vec = []
                valid = True
                for k in self.metric_keys:
                    val = metrics.get(k, 0.0)
                    if val == float('inf') or val == float('-inf') or np.isnan(val):
                        # valid = False # Optional: skip failed circuits or clamp
                        val = -100.0 if 'gain' in k else 100.0 # Heavy penalty replacement
                    y_vec.append(val)
                
                if valid:
                    X.append(action)
                    Y.append(y_vec)
        
        X = np.array(X)
        Y = np.array(Y)
        
        print(f"[*] Data Collection Complete. Valid Samples: {len(X)}/{samples}")
        
        # Normalize Metrics (Y) using Standard Scaling
        y_mean = np.mean(Y, axis=0)
        y_std = np.std(Y, axis=0) + 1e-8
        
        # Save dataset and scalers
        np.savez(os.path.join(self.data_dir, 'dataset.npz'), X=X, Y=Y)
        with open(self.scalers_path, 'wb') as f:
            pickle.dump({'mean': y_mean, 'std': y_std}, f)
        print("[*] Dataset saved.")
        self._log_time('collect', time.time() - start_time)

    def train_models(self, epochs_reg=1000, epochs_gen=1000, lr=0.001, focus='balanced'):
        start_time = time.time()
        if not os.path.exists(os.path.join(self.data_dir, 'dataset.npz')):
            print("[!] Dataset not found. Run --collect first.")
            return

        # Load Data
        data = np.load(os.path.join(self.data_dir, 'dataset.npz'))
        X_raw = data['X'].astype(np.float32) # Already in [-1, 1]
        Y_raw = data['Y'].astype(np.float32)
        
        with open(self.scalers_path, 'rb') as f:
            scalers = pickle.load(f)
        y_mean = torch.tensor(scalers['mean'], dtype=torch.float32)
        y_std = torch.tensor(scalers['std'], dtype=torch.float32)
        
        # Normalize Y
        Y_norm = (Y_raw - scalers['mean']) / scalers['std']
        
        X_tensor = torch.from_numpy(X_raw)
        Y_tensor = torch.from_numpy(Y_norm).float()
        
        # --- Stage 1: Train Regressor ---
        print("\n[*] Stage 1: Training Regressor (Critic)...")
        regressor = Regressor(self.param_dim, self.metric_dim)
        opt_r = optim.Adam(regressor.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs_reg):
            pred = regressor(X_tensor)
            loss = criterion(pred, Y_tensor)
            
            opt_r.zero_grad()
            loss.backward()
            opt_r.step()
            
            if epoch % 100 == 0:
                print(f"    Epoch {epoch}: Loss = {loss.item():.6f}")
        
        torch.save(regressor.state_dict(), self.regressor_path)
        print("[*] Regressor Trained and Frozen.")
        
        # --- Stage 2: Train Actor ---
        print("\n[*] Stage 2: Training Actor (Designer)...")
        # Freeze Regressor
        for p in regressor.parameters():
            p.requires_grad = False
            
        actor = Actor(self.param_dim, self.param_dim)
        opt_a = optim.Adam(actor.parameters(), lr=lr)
        
        # Define Optimization Goals (The 'FoM')
        # We want: High DC Gain, High GBP, Low Ripple
        # scaling: we used standard scaler for Y.
        # We can construct a "Ideal" vector in normalized space.
        
        # approximate targets: 
        # Gain: 90dB, Ripple: 0.0dB, GBP: 20MHz (2e7)
        # We need to normalize these targets using the same scalers
        
        target_vec_phys = np.zeros(self.metric_dim)
        # Default fillers (mean values)
        for i in range(self.metric_dim):
            target_vec_phys[i] = scalers['mean'][i]
            
        # Hard optimization targets
        idx_gain = self.metric_keys.index('dc_gain_db')
        idx_ripple = self.metric_keys.index('ripple_db')
        idx_gbp = self.metric_keys.index('gbp_hz')
        idx_peaking = self.metric_keys.index('peaking_db')
        idx_overshoot = self.metric_keys.index('overshoot_pct')
        
        # Default Targets (Aggressive)
        target_vec_phys[idx_gain] = 90.0
        target_vec_phys[idx_ripple] = 0.001
        target_vec_phys[idx_gbp] = 2e7 # 20MHz
        target_vec_phys[idx_peaking] = 0.001
        target_vec_phys[idx_overshoot] = 0.01

        # Handle Single-Objective Focus
        # We adjust weights to effectively ignore everything except the focused content
        # Note: We keeps minimal weights on others to prevent total collapse (optional)
        w_gain = 0.1
        w_ripple = 0.1
        w_gbp = 0.000001
        w_peaking = 0.1
        w_overshoot = 0.1

        print(f"[*] Training Focus: {focus.upper()}")
        
        if focus == 'balanced':
            w_gain = 10.0
            w_ripple = 2000.0
            w_gbp = 0.0001
        elif focus == 'ripple':
            w_ripple = 5000.0 # Extreme focus
            # Set others to zero? Or kept small? Let's keep small to maintain circuit validity
            w_gain = 1.0 # Minimal constraint
        elif focus == 'gbp':
            w_gbp = 0.001 # Boosted weight for GBP (since value is huge, we need careful scaling of weight)
            target_vec_phys[idx_gbp] = 5e7 # Push target even higher (50MHz)
            w_gain = 1.0
        elif focus == 'peaking':
            w_peaking = 5000.0
            w_gain = 1.0
        elif focus == 'overshoot':
            w_overshoot = 5000.0
            w_gain = 1.0
        elif focus == 'gain':
            w_gain = 100.0
            target_vec_phys[idx_gain] = 120.0
            
        # Normalize target
        target_vec_norm = (target_vec_phys - scalers['mean']) / scalers['std']
        target_tensor = torch.tensor([target_vec_norm], dtype=torch.float32).to(X_tensor.device)
        
        print(f"[*] Weights -> Gain: {w_gain}, Ripple: {w_ripple}, GBP: {w_gbp}, Peak: {w_peaking}, Over: {w_overshoot}")

        batch_size = 64
        
        for epoch in range(epochs_gen):
            # Sample random initial parameters from the dataset or random space
            # Using dataset ensures we start from valid regions
            indices = np.random.choice(len(X_raw), batch_size)
            current_params = X_tensor[indices].clone() # Shape [batch, param_dim]
            
            # 1. Actor proposes modification
            delta = actor(current_params)
            
            # 2. Apply modification
            # clamp to stay in [-1, 1]
            new_params = torch.clamp(current_params + delta, -1.0, 1.0)
            
            # 3. Regressor predicts performance
            pred_metrics = regressor(new_params)
            
            # 4. Directed Loss
            # We enforce inequalities:
            # Gain > Target (Loss if Target - Pred > 0)
            # GBP > Target (Loss if Target - Pred > 0)
            # Ripple < Target (Loss if Pred - Target > 0)
            # Peaking < Target
            # Overshoot < Target
            
            loss_gain = torch.relu(target_tensor[:, idx_gain] - pred_metrics[:, idx_gain]) ** 2
            loss_gbp = torch.relu(target_tensor[:, idx_gbp] - pred_metrics[:, idx_gbp]) ** 2
            loss_ripple = torch.relu(pred_metrics[:, idx_ripple] - target_tensor[:, idx_ripple]) ** 2
            loss_peaking = torch.relu(pred_metrics[:, idx_peaking] - target_tensor[:, idx_peaking]) ** 2
            loss_overshoot = torch.relu(pred_metrics[:, idx_overshoot] - target_tensor[:, idx_overshoot]) ** 2

            loss_a = torch.mean(
                loss_gain * w_gain + 
                loss_ripple * w_ripple + 
                loss_gbp * w_gbp +
                loss_peaking * w_peaking +
                loss_overshoot * w_overshoot
            )

            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            
            if epoch % 100 == 0:
                print(f"    Epoch {epoch}: Loss = {loss_a.item():.6f}")

        torch.save(actor.state_dict(), self.actor_path)
        print("[*] Actor Trained.")
        self._log_time('train', time.time() - start_time)

    def optimize(self, target_spec_dict=None):
        """
        Use the trained Actor to iteratively optimize a circuit.
        """
        start_time = time.time()
        if not os.path.exists(self.actor_path):
            print("[!] Models not found. Run --train first.")
            return

        print(f"[*] Starting Iterative Optimization (Actor-Critic Loop)...")
        
        # Load Actor
        actor = Actor(self.param_dim, self.param_dim)
        actor.load_state_dict(torch.load(self.actor_path))
        actor.eval()
        
        # Start with a random parameter set
        # Better: Start with best specific sample from dataset?
        # For now: Random
        current_action = np.random.uniform(-1, 1, size=self.param_dim).astype(np.float32)
        current_tensor = torch.tensor([current_action], dtype=torch.float32)
        
        steps = 20
        print(f"[*] Initial Parameters: {current_action}")
        
        for step in range(steps):
            with torch.no_grad():
                delta = actor(current_tensor)
                current_tensor = torch.clamp(current_tensor + delta, -1.0, 1.0)
                
            step_action = current_tensor.numpy()[0]
            # Optional: Simulate every step or just at end?
            # Let's simulate every 5 steps to check progress
            if step % 5 == 0:
                print(f"    Step {step}: Delta norm {torch.norm(delta).item():.4f}")

        final_action = current_tensor.numpy()[0]
        params = self.env.denormalize_action(final_action)
        
        print("\n[*] Optimization Finished.")
        print("[*] Final Parameters:", params)
        print("\n[*] Verification Simulation...")
        v_metrics = self.env._compute_all_metrics(params)
        
        if v_metrics:
            print(f"{'Metric':<20} | {'Achieved':<15}")
            print("-" * 40)
            for k in self.metric_keys:
                ach = v_metrics.get(k, "N/A")
                
                # Special formatting for GBP to MHz
                if k == 'gbp_hz' and isinstance(ach, (float, int)):
                    print(f"{k:<20} | {ach/1e6:<15.4f} (MHz)")
                else:
                    a_str = f"{ach:.4f}" if isinstance(ach, (float, int)) else "-"
                    print(f"{k:<20} | {a_str:<15}")
        
        self._log_time('optimize', time.time() - start_time)
        self._print_total_stats()
        return params, v_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', action='store_true', help='Step 1: Collect Data')
    parser.add_argument('--samples', type=int, default=1000, help='Number of samples for collection')
    
    parser.add_argument('--train', action='store_true', help='Step 2: Train DNN Models')
    parser.add_argument('--optimize', action='store_true', help='Step 3: Inference')
    
    # Target arguments
    parser.add_argument('--target_gain', type=float, help='Target Gain (dB)')
    parser.add_argument('--target_gbp', type=float, help='Target GBP (Hz)')
    parser.add_argument('--target_ripple', type=float, help='Target Ripple (dB)')
    parser.add_argument('--target_peaking', type=float, help='Target Peaking (dB)')
    parser.add_argument('--target_overshoot', type=float, help='Target Overshoot (%)')
    
    parser.add_argument('--train_focus', type=str, default='balanced', 
                      choices=['balanced', 'gain', 'gbp', 'ripple', 'peaking', 'overshoot'],
                      help='Focus objective for single-metric optimization')

    args = parser.parse_args()
    
    runner = DNNOptimizer(data_dir='dnn_opt_data')
    
    if args.collect:
        runner.collect_data(samples=args.samples)
        
    if args.train:
        runner.train_models(focus=args.train_focus)
        
    if args.optimize:
        targets = {}
        if args.target_gain is not None: targets['dc_gain_db'] = args.target_gain
        # USER REQUEST: COMMAND LINE INPUT IS MHz, CONVERT TO Hz
        if args.target_gbp is not None: targets['gbp_hz'] = args.target_gbp * 1e6
        if args.target_ripple is not None: targets['ripple_db'] = args.target_ripple
        if args.target_peaking is not None: targets['peaking_db'] = args.target_peaking
        if args.target_overshoot is not None: targets['overshoot_pct'] = args.target_overshoot
        
        if not targets:
            print("[!] Please specify at least one target (e.g., --target_ripple 0.1)")
        else:
            runner.optimize(targets)

