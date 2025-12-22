from settings import device
import torch 
from torch import nn
import torch.nn.functional as F 
from torch.distributions import MultivariateNormal
import math

class RolloutBuffer:
    def __init__(self):
        self.pre_actions = []
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
    
    def clear(self):
        del self.pre_actions[:]
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

class Critic(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim, num_layers):
        super().__init__()
        self.input_dim = x_dim #+ u_dim
        self.input = nn.Linear(self.input_dim, hidden_dim)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.layers = nn.Sequential(*[
            nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)
        ])
        self.output = nn.Linear(self.hidden_dim, 1)
        
    def forward(self, x):
        h = self.input(x)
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
        return u

    def squash(self, u):
        u = F.tanh(u) 
        u = self.action_low + (u + 1) * 0.5 * (self.action_high - self.action_low)
        return u

    def unsquash(self, u):
        normalized = (u - self.action_low) / (self.action_high - self.action_low + 1e-8)
        pre_u = torch.atanh(torch.clamp(2 * normalized - 1, -1 + 1e-6, 1 - 1e-6))
        return pre_u

class ActorCritic(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim, num_layers, action_low, action_high, action_std_init, learned_std: bool = False, log_std_min: float = -20.0, log_std_max: float = 2.0):
        super().__init__()
        self.actor = Actor(x_dim, u_dim, hidden_dim, num_layers, action_low, action_high)
        self.critic = Critic(x_dim, u_dim, hidden_dim, num_layers)
        
        self.action_dim = u_dim
        self.learned_std = learned_std
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        if self.learned_std:
            init_log_std = math.log(float(action_std_init))
            self.log_std = nn.Parameter(torch.full((u_dim,), init_log_std, device=device, dtype=torch.float32))
        else:
            self.action_var = torch.full((u_dim,), action_std_init * action_std_init).to(device)

    def _action_var(self, action_mean_raw: torch.Tensor) -> torch.Tensor:
        if self.learned_std:
            log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
            std = torch.exp(log_std)
            return (std * std).expand_as(action_mean_raw)
        return self.action_var.expand_as(action_mean_raw)

    def set_action_std(self, new_action_std):
        if self.learned_std:
            with torch.no_grad():
                self.log_std.fill_(math.log(float(new_action_std)))
        else:
            self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)

    def act(self, state, return_pre_action=False):
        action_mean_raw = self.actor(state)
        action_var = self._action_var(action_mean_raw)
        cov_mat = torch.diag_embed(action_var).to(device)
        dist = MultivariateNormal(action_mean_raw, cov_mat)

        pre_action = dist.sample()
        logp = dist.log_prob(pre_action)
        logp -= torch.sum(torch.log(1 - torch.tanh(pre_action)**2 + 1e-6), dim=-1)
        action_logprob = logp
        action = self.actor.squash(pre_action)
        state_val = self.critic(state)

        if torch.isnan(action_mean_raw).any():
            print("NaNs in action_mean_raw")
            print("max |action_mean_raw|:", action_mean_raw.abs().max())
            raise RuntimeError

        if torch.isnan(action).any():
            print("NaNs in action (buffer)")
            raise RuntimeError
        if return_pre_action: 
            return action.detach(), action_logprob.detach(), state_val.detach(), pre_action.detach()
        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action, pre_action):
        action_mean_raw = self.actor(state)
        
        action_var = self._action_var(action_mean_raw)
        cov_mat = torch.diag_embed(action_var).to(device)
        dist = MultivariateNormal(action_mean_raw, cov_mat)
        
        if self.action_dim == 1:
            action = action.reshape(-1, self.action_dim)

        # old_pre_action = self.actor.unsquash(action)
        logp = dist.log_prob(pre_action)
        logp -= torch.sum(torch.log(1 - torch.tanh(pre_action)**2 + 1e-6), dim=-1)
        action_logprobs = logp
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPO:
    def __init__(self, n, m, 
                gamma, 
                eps_clip, 
                K_epochs,
                action_low, 
                action_high, 
                action_var,
                lr_actor, 
                lr_critic, 
                batch_size=64, 
                hidden_dim=256, 
                num_layers=2,
                learned_std: bool = False):
        self.gamma=gamma 
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.action_std = action_var
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.batch_size = batch_size
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.learned_std = learned_std

        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(n, m, hidden_dim, num_layers, action_low, action_high, action_var, learned_std=self.learned_std).to(device)
        
        optim_groups = [
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ]
        if self.learned_std:
            optim_groups.append({'params': [self.policy.log_std], 'lr': lr_actor})
        self.optimizer = torch.optim.Adam(optim_groups)

        self.policy_last = ActorCritic(n, m, hidden_dim, num_layers, action_low, action_high, action_var, learned_std=self.learned_std).to(device)
        self.policy_last.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def get_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            if state.dim() == 1:
                state = state.unsqueeze(0)
            action, action_logprob, state_val, pre_action = self.policy_last.act(state, return_pre_action=True)

        self.buffer.pre_actions.append(pre_action)
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)

        if self.policy.action_dim == 1:
            return action.item()
        return action.squeeze(0).cpu().numpy()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_last.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        if self.learned_std:
            return
        self.action_std = self.action_std - action_std_decay_rate
        self.action_std = round(self.action_std, 4)
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
        self.set_action_std(self.action_std)

    def compute_gae(self, values):
        values = values.squeeze(-1)
        T = len(self.buffer.rewards)

        advantages = torch.zeros(T, device=values.device)
        gae = 0.0

        values_ext = torch.cat([values, torch.zeros(1, device=values.device)])

        for t in reversed(range(T)):
            mask = 1.0 - float(self.buffer.is_terminals[t])
            delta = (
                self.buffer.rewards[t]
                + self.gamma * values_ext[t + 1] * mask
                - values_ext[t]
            )
            gae = delta + self.gamma * 0.95 * mask * gae
            advantages[t] = gae

        returns = advantages + values
        return returns.detach(), advantages.detach()

    def update(self):
        # convert list to tensor
        old_states = torch.cat(self.buffer.states, dim=0).detach().to(device)
        old_actions = torch.cat(self.buffer.actions, dim=0).detach().to(device)
        pre_actions = torch.cat(self.buffer.pre_actions, dim=0).detach().to(device)
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).detach().to(device).squeeze(-1)
        old_state_values = torch.cat(self.buffer.state_values, dim=0).detach().to(device)

        # calculate advantages
        rewards, advantages = self.compute_gae(old_state_values)
        # print(torch.mean(advantages).detach().cpu().numpy())
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Optimize policy for K epochs
        dataset_size = old_states.shape[0]
        indices = torch.arange(dataset_size, device=device)
        
        for _ in range(self.K_epochs):
            indices_shuffled = indices[torch.randperm(dataset_size, device=device)]
            
            for start_idx in range(0, dataset_size, self.batch_size):
                end_idx = min(start_idx + self.batch_size, dataset_size)
                batch_indices = indices_shuffled[start_idx:end_idx]
                
                batch_states = old_states[batch_indices]
                batch_pre_actions = pre_actions[batch_indices]
                batch_actions = old_actions[batch_indices]
                batch_old_logprobs = old_logprobs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_rewards = rewards[batch_indices]
                
                logprobs, state_values, entropy = self.policy.evaluate(batch_states, batch_actions, batch_pre_actions)
                
                state_values = state_values.squeeze()
                
                ratios = torch.exp(logprobs - batch_old_logprobs.detach())
                
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * batch_advantages
                
                rewards_target = batch_rewards.detach().squeeze()
                loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards_target) - 0.01 * entropy
                
                self.optimizer.zero_grad()
                loss.mean().backward()
                self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_last.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()
    
    def save(self, checkpoint_path):
        torch.save(self.policy_last.state_dict(), checkpoint_path)
   
    def load(self, checkpoint_path):
        self.policy_last.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))

    def get_hyperparameters(self):
        if self.learned_std:
            with torch.no_grad():
                log_std = torch.clamp(self.policy.log_std, self.policy.log_std_min, self.policy.log_std_max)
                self.action_std = float(torch.exp(log_std).mean().item())
        return {
            "lr_actor":self.lr_actor, 
            "lr_critic":self.lr_critic,
            "gamma": self.gamma,
            "eps_clip":self.eps_clip,
            "K_epochs":self.K_epochs,
            "action_std":self.action_std,
            "learned_std":self.learned_std,
            "hidden_dim":self.policy.actor.hidden_dim,
            "num_layers":self.policy.actor.num_layers
        }
        
        
       