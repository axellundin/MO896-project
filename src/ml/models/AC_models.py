import torch 
from torch import nn
import torch.nn.functional as F 

class Critic(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim, num_layers):
        super().__init__()
        self.input_dim = x_dim + u_dim
        self.input = nn.Linear(self.input_dim, hidden_dim)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.layers = nn.Sequential(*[
            nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)
        ])
        self.output = nn.Linear(self.hidden_dim, 1)
        
    def forward(self, x, u):
        x = x.to(torch.float32)
        u = u.to(torch.float32)
        x0 = torch.cat([x, u], dim=-1)
        h = self.input(x0)
        h = F.relu(h)

        for i in range(self.num_layers):
            h = self.layers[i](h)
            h = F.relu(h)

        return self.output(h)

class Actor(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim, num_layers, action_low, action_high):
        super().__init__()
        self.register_buffer('action_low', torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer('action_high', torch.tensor(action_high, dtype=torch.float32))
        self.input = nn.Linear(x_dim, hidden_dim)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.layers = nn.Sequential(*[
            nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)
        ])
        self.output = nn.Linear(self.hidden_dim, u_dim)
        
    def forward(self, x):
        x = x.to(torch.float32)
        h = self.input(x)
        h = F.relu(h)
        for i in range(self.num_layers):
            h = self.layers[i](h)
            h = F.relu(h)
        u = self.output(h)
        u = F.tanh(u) 
        u = self.action_low + (u + 1) * 0.5 * (self.action_high - self.action_low)
        return u