from ml.replay_buffer import ReplayBuffer
from settings import device 
import torch 
from torch import nn
import torch.nn.functional as F 
from torch.distributions import MultivariateNormal
import numpy as np

class Qfn(nn.Module):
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
        self.output_mean = nn.Linear(self.hidden_dim, u_dim)
        self.output_log_std = nn.Linear(self.hidden_dim, u_dim)
        
    def forward(self, x):
        x = x.to(torch.float32)
        h = self.input(x)
        h = F.relu(h)
        for i in range(self.num_layers):
            h = self.layers[i](h)
            h = F.relu(h)
        mean = self.output_mean(h)
        log_std = self.output_log_std(h)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std

    def squash(self, u):
        u = F.tanh(u)
        u = self.action_low + (u + 1) * 0.5 * (self.action_high - self.action_low)
        return u

class SoftActorCritic(nn.Module):
    def __init__(self, xdim, udim, hidden_dim, num_layers, action_low, action_high, tau):
        super().__init__()

        self.Q1 = Qfn(xdim, udim, hidden_dim, num_layers)
        self.Q2 = Qfn(xdim, udim, hidden_dim, num_layers)
        self.Q1_slow = Qfn(xdim, udim, hidden_dim, num_layers)
        self.Q2_slow = Qfn(xdim, udim, hidden_dim, num_layers)

        self.actor = Actor(xdim, udim, hidden_dim, num_layers, action_low, action_high)

        self.Q1_slow.load_state_dict(self.Q1.state_dict())
        self.Q2_slow.load_state_dict(self.Q2.state_dict())

        self.tau = tau
    
    def forward(self, x):
        raise NotImplementedError

    def act(self, x, detach=True):
        action_mean_raw, action_log_std = self.actor(x)
        action_std = torch.exp(action_log_std)
        batch_size = action_mean_raw.shape[0]
        cov_mat = torch.diag_embed(action_std**2)
        dist = MultivariateNormal(action_mean_raw, cov_mat)

        pre_action = dist.rsample()
        # action_logprob = dist.log_prob(pre_action) - torch.sum(torch.log(1-F.tanh(pre_action)**2 + 1e-6), dim=-1, keepdim=True)
        logp = dist.log_prob(pre_action).unsqueeze(-1)
        logp -= torch.sum(torch.log(1 - torch.tanh(pre_action)**2 + 1e-6), dim=-1, keepdim=True)
        action_logprob = logp
        action = self.actor.squash(pre_action)
        if detach:
            return action.detach(), action_logprob.detach()
        return action, action_logprob

    def update_Q_slow(self):
        for theta_bar, theta in zip(self.Q1_slow.parameters(), self.Q1.parameters()):
            theta_bar.data.mul_(1 - self.tau).add_(self.tau * theta.data)
        for theta_bar, theta in zip(self.Q2_slow.parameters(), self.Q2.parameters()):
            theta_bar.data.mul_(1 - self.tau).add_(self.tau * theta.data)

class SAC_Agent:
    def __init__(self, xdim, udim, hidden_dim, num_layers, batch_size, action_low, action_high, lr_actor, lr_critic, gamma, alpha, tau):
        self.lr_actor = lr_actor 
        self.lr_critic = lr_critic 
        self.gamma = gamma 
        self.policy = SoftActorCritic(xdim, udim, hidden_dim, num_layers, action_low, action_high, tau).to(device)

        self.Q1_optim = torch.optim.Adam(self.policy.Q1.parameters(), lr=self.lr_critic)
        self.Q2_optim = torch.optim.Adam(self.policy.Q2.parameters(), lr=self.lr_critic)
        self.actor_optim = torch.optim.Adam(self.policy.actor.parameters(), lr=self.lr_actor)

        self.buffer = ReplayBuffer(int(1e6), xdim, udim)
        self.batch_size = batch_size

        self.alpha = alpha

        self.last_state = None
        self.last_action = None
        self.last_action_logprob = None

    def get_action(self, state):
        with torch.no_grad():
            # accept numpy or torch; avoid extra copies when already a tensor
            state = state.detach() if isinstance(state, torch.Tensor) else torch.as_tensor(state)
            state = state.to(device=device, dtype=torch.float32)
            if state.dim() == 1:
                state = state.unsqueeze(0)
            action, action_logprob = self.policy.act(state)
            self.last_state = state.cpu().numpy()
            self.last_action = action.cpu().numpy()

        return action.squeeze(0).cpu().numpy()

    def add_to_buffer(self, reward, next_state, is_done):

        last_state = self.last_state
        last_action = self.last_action
        
        self.buffer.add(last_state, last_action, reward, next_state, is_done)
    
    def Q_objective(self, states, actions, rewards, next_states, is_done, Q_fn):
        # 1. compute the Q-values using current Q-fn 
        Q_vals = Q_fn(states, actions)
        # 2. Compute the value functions 
        with torch.no_grad():
            next_actions, next_action_logprobs = self.policy.act(next_states, detach=True)
            # print("mean |a|:", next_actions.abs().mean().item())
            state_vals_1 = self.policy.Q1_slow(next_states, next_actions)
            state_vals_2 = self.policy.Q2_slow(next_states, next_actions)
            state_vals_min = torch.minimum(state_vals_1, state_vals_2) - self.alpha * next_action_logprobs
        # 3. Compute loss
        loss = 0.5 * F.mse_loss(Q_vals, (rewards + (1 - is_done) * self.gamma * state_vals_min) )
        return loss

    def actor_objective(self, states):
        # 1. compute actions and logprobs  
        actions, action_logprobs = self.policy.act(states, detach=False)
        # 2. compute Q_values
        # with torch.no_grad():
        Q_val_1 = self.policy.Q1(states, actions)
        Q_val_2 = self.policy.Q2(states, actions)
        # 3. compute loss 
        loss = self.alpha * action_logprobs - torch.minimum(Q_val_1, Q_val_2)
        return loss

    def update(self):
        # 1. sample from buffer 
        states, actions, rewards, next_states, is_done_flags = self.buffer.sample(self.batch_size)

        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        is_done_flags = torch.FloatTensor(is_done_flags).to(device)

        # 2. compute losses
        Q1_loss = self.Q_objective(states, actions, rewards, next_states, is_done_flags, self.policy.Q1)
        Q2_loss = self.Q_objective(states, actions, rewards, next_states, is_done_flags, self.policy.Q2)

        # --- Critic update ---
        self.Q1_optim.zero_grad()
        self.Q2_optim.zero_grad()
        Q1_loss.backward()
        Q2_loss.backward()
        self.Q1_optim.step()
        self.Q2_optim.step()

        # --- Actor update ---
        self.actor_optim.zero_grad()
        actor_loss = self.actor_objective(states).mean()
        actor_loss.backward()
        # print(sum(p.grad.abs().mean() for p in self.policy.actor.parameters()))
        self.actor_optim.step()

        # 4. Update the V-fn weights 
        self.policy.update_Q_slow()

    def load(self, filepath, er_filename=None):
        self.policy.load_state_dict(torch.load(filepath, map_location=lambda storage, loc: storage))
        if er_filename is not None:
            self.buffer.load(er_filename)
   
    def save(self, filepath, er_filename=None):
        torch.save(self.policy.state_dict(), filepath)
        if er_filename is not None:
            self.buffer.save(er_filename)

    def get_hyperparameters(self):
        return {
            "lr_actor":self.lr_actor, 
            "lr_critic":self.lr_critic,
            "gamma": self.gamma,
            "tau": self.policy.tau,
            "alpha":self.alpha,
            "batch_size":self.batch_size,
            "hidden_dim":self.policy.actor.hidden_dim,
            "num_layers":self.policy.actor.num_layers
        }

