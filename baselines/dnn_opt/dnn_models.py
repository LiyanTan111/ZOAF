import torch
import torch.nn as nn
import numpy as np

class Regressor(nn.Module):
    """
    Stage 1 Model: The 'Fast Simulator' (Critic).
    Input: Circuit Parameters (Normalized)
    Output: Performance Metrics (Normalized)
    """
    def __init__(self, input_dim, output_dim):
        super(Regressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim) 
        )

    def forward(self, x):
        return self.net(x)

class Actor(nn.Module):
    """
    Stage 2 Model: The 'Designer' (Actor).
    Input: Current Circuit Parameters (Normalized)
    Output: Proposed Parameter Modifications (Delta) (Normalized in range [-1, 1])
    """
    def __init__(self, input_dim, output_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Tanh() # Output delta is bounded
        )

    def forward(self, x):
        return self.net(x)
