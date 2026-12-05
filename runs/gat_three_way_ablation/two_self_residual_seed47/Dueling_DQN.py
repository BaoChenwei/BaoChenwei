"""Dueling output heads on the existing DDQN's two-layer tanh backbone."""
import torch.nn as nn


class DuelingDQN(nn.Module):
    def __init__(self, num_states, num_extra_params):
        super().__init__()
        hidden_size = 2 * num_states
        self.layer1 = nn.Linear(num_states + num_extra_params, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.tanh = nn.Tanh()
        self.value_head = nn.Linear(hidden_size, 1)
        self.advantage_head = nn.Linear(hidden_size, num_states)

    def forward(self, x):
        features = self.tanh(self.layer1(x))
        features = self.tanh(self.layer2(features))
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        # Center across actions for each state, never across the batch.
        # Legal-next-hop masking remains in QAgent, as for the existing DDQN.
        return value + advantage - advantage.mean(dim=-1, keepdim=True)
