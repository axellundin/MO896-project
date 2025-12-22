from ml.models.AC_models import Actor, Critic
from ml.replay_buffer import ReplayBuffer
import torch.nn.functional as F
from util.model_storage import *
from util.simulation_help import *
import torch
import os

from dm_control import suite
import numpy as np

from tqdm import tqdm

# Task configuration
domain = "swimmer"
task = "swimmer6"

# Files
actor_target_filename = f"actor_target_{domain}_{task}.pt"
actor_filename = f"actor_{domain}_{task}.pt"
critic_target_filename = f"critic_target_{domain}_{task}.pt"
critic_filename = f"critic_{domain}_{task}.pt"
er_buf_filename = f"er_buf_{domain}_{task}.npz"

# Environment setup
env = suite.load(domain_name=domain, task_name=task)
action_spec = env.action_spec()
observation_spec = env.observation_spec()

# Extract dimensionalities
x_dim = int(sum(np.prod(spec.shape) for spec in observation_spec.values()))
u_dim = action_spec.shape[0]
action_min = action_spec.minimum
action_max = action_spec.maximum

# Models setup
actor_hidden_dim = 64
actor_num_layers = 4
critic_hidden_dim = 64
critic_num_layers = 4

device = torch.device("mps" if torch.mps.is_available() else "cpu")

actor = Actor(x_dim, u_dim, actor_hidden_dim, actor_num_layers, action_min, action_max).float().to(device)
critic = Critic(x_dim, u_dim, critic_hidden_dim, critic_num_layers).float().to(device)

actor_target = Actor(x_dim, u_dim, actor_hidden_dim, actor_num_layers, action_min, action_max).float().to(device)
critic_target = Critic(x_dim, u_dim, critic_hidden_dim, critic_num_layers).float().to(device)

actor_target_path = os.path.join(models_dir, actor_filename)
critic_target_path = os.path.join(models_dir, critic_filename)

if os.path.exists(actor_target_path):
    load_model_from_file(actor_target, actor_target_filename)
    load_model_from_file(actor, actor_filename)
    actor_target = actor_target.to(device)
    actor = actor.to(device)
    print("Loaded actor models from file")

if os.path.exists(critic_target_path):
    load_model_from_file(critic_target, critic_target_filename)
    load_model_from_file(critic, critic_filename)
    critic_target = critic_target.to(device)
    critic = critic.to(device)
    print("Loaded critic models from file")

# Training
actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.001)

# ER
replay_buf_size = 1000000
ER_buf = ReplayBuffer(replay_buf_size, x_dim, u_dim)
ER_buf_path = os.path.join(cache_dir, er_buf_filename)
if os.path.exists(ER_buf_path):
    ER_buf.load(er_buf_filename)
    print("Loaded ER from buffer")

# Training loop
T_max = 100000
batch_size = 256
min_samples = 10000
update_steps_per_env_step = 1
gamma = torch.tensor(0.99).to(device)
smoothing_factor_actor = 0.01
smoothing_factor_critic = 0.01
exploration_size = 1

time_step = env.reset()

def update_critic(x, u, r, x_next, target_actor=actor_target, target_critic=critic_target):
    x = x.to(torch.float32).to(device)
    u = u.to(torch.float32).to(device)
    r = r.to(torch.float32).to(device)
    x_next = x_next.to(torch.float32).to(device)

    with torch.no_grad():
        u_next = target_actor(x_next).to(torch.float32)
        noise =  np.random.normal(0, exploration_size, size=u_dim)
        u_next += torch.tensor(np.random.normal(0, exploration_size, size=u_dim)).to(torch.float32).to(device)
        y = r + gamma * target_critic(x_next, u_next)

    critic_loss = F.mse_loss(critic(x, u), y)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()
    return critic_loss

def update_actor(x):
    x = x.to(torch.float32).to(device)
    actor_loss = -critic(x, actor(x)).mean()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()
    return actor_loss

def update_targets(tau_critic=smoothing_factor_critic, tau_actor=smoothing_factor_actor):
    for p, p_targ in zip(critic.parameters(), critic_target.parameters()):
        p_targ.data.mul_(1 - tau_critic).add_(tau_critic * p.data)
    for p, p_targ in zip(actor.parameters(), actor_target.parameters()):
        p_targ.data.mul_(1 - tau_actor).add_(tau_actor * p.data)


episode_reward = 0.0
for t in tqdm(range(T_max)):
    x = extract_state(time_step).to(device)
    with torch.no_grad():
        u = actor(x).cpu().numpy()
        u += np.random.normal(0, exploration_size, size=u_dim)
        u = np.clip(u, action_min, action_max)

    time_step = env.step(u)
    reward = time_step.reward if time_step.reward is not None else 0.0
    done = time_step.last()
    episode_reward += reward

    x_next = extract_state(time_step)
    ER_buf.add(x.cpu().numpy(), u, reward, x_next.numpy(), done)

    if done:
        episode_reward = 0.0
        time_step = env.reset()

    if ER_buf.full or ER_buf.ptr >= min_samples:
        for k in range(update_steps_per_env_step):
            x, u, r, x_next, done = ER_buf.sample(batch_size)
            x = torch.from_numpy(x).float().to(device)
            u = torch.from_numpy(u).float().to(device)
            r = torch.from_numpy(r).float().to(device)
            x_next = torch.from_numpy(x_next).float().to(device)
            done = torch.from_numpy(done).float().to(device)
            critic_loss = update_critic(x, u, r, x_next, actor_target, critic_target)
            actor_loss = update_actor(x)
            update_targets()

# Save Learned models
save_model_to_file(critic_target, critic_target_filename)
save_model_to_file(actor_target, actor_target_filename)
save_model_to_file(critic, critic_filename)
save_model_to_file(actor, actor_filename)

ER_buf.save(er_buf_filename)


