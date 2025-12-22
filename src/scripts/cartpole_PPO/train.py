from settings import *
from ml.models.PPO_models import PPO
import torch.nn.functional as F
from util.model_storage import *
from util.simulation_help import *
import torch
import os
from datetime import datetime
from tqdm import tqdm
from dm_control import suite
import numpy as np
from util.logger import Logger

# Task configuration
domain = "cartpole"
task = "swingup"

# Files
policy_filename = f"ppo_{domain}_{task}_latest.pt"
log_filename = f"ppo_{domain}_{task}_latest.npz"
replay_buf_filename = f"ppo_er_{domain}_{task}.npz"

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
hidden_dim = 256
num_layers = 2

# Training parameters
max_ep_len = 1000                   
T_max = int(2e6) + 2*int(1e5)   
print_freq = max_ep_len * 10        
log_freq = max_ep_len * 2           
N = 10
update_timestep = max_ep_len * 2  * N
save_model_freq = int(update_timestep) 
K_epoch=10

gamma = 0.99
eps_clip= torch.tensor(0.2).to(device)
lr_actor = 0.0003    
lr_critic = 0.0003   

action_std_decay_rate = 0.01      
action_std = 0.6     
min_action_std = 0.1               
action_std_decay_freq = int(2.5e5) 
learned_std = True

# -------- Load earlier state --------
logger = Logger(log_filename)

latest_hyperparams = logger.get_latest_hyperparams()
if latest_hyperparams is not None:
    gamma = latest_hyperparams.get("gamma", gamma)
    lr_actor = latest_hyperparams.get("lr_actor", lr_actor)
    lr_critic = latest_hyperparams.get("lr_critic", lr_critic)
    K_epoch = latest_hyperparams.get("K_epochs", K_epoch)
    action_std = latest_hyperparams.get("action_std", action_std)
    learned_std = latest_hyperparams.get("learned_std", learned_std)
    eps_clip = latest_hyperparams.get("eps_clip", eps_clip)
    if not torch.is_tensor(eps_clip):
        eps_clip = torch.tensor(float(eps_clip), device=device)
    else:
        eps_clip = eps_clip.to(device)

# other settings
print_freq = 1  # Every episode (printing cadence only)

action_std_decay_rate = 0.01      
action_std = 0.2     
min_action_std = 0.05      

ppo_agent = PPO(x_dim, u_dim, gamma, eps_clip, K_epoch, action_min, action_max, action_std, lr_actor, lr_critic, learned_std=learned_std)

policy_target_path = os.path.join(models_dir, policy_filename)

if os.path.exists(policy_target_path):
    ppo_agent.load(policy_target_path)
    print("Loaded PPO models from file")

start_time = datetime.now().replace(microsecond=0)
time_step = logger.time_steps[-1] if len(logger.time_steps) > 0 else 0
i_episode = logger.episode_numbers[-1] if len(logger.episode_numbers) > 0 else 0
print_running_reward = 0
print_running_episodes = 0
print_counter = 0

# --- Deterministic Monte Carlo evaluation (logging only) ---
total_training_time = 0.0
windowed_average_reward = logger.compute_windowed_avg_reward()
last_checkpoint_timestep = time_step

def eval_deterministic_policy(ppo_agent, n_episodes=5, max_ep_len=1000):
    ppo_agent.policy.eval()
    returns = []

    for _ in range(n_episodes):
        tmp_env = suite.load(domain_name=domain, task_name=task)
        ts = tmp_env.reset()
        ep_ret = 0.0

        for _ in range(max_ep_len):
            x = extract_state(ts)
            with torch.no_grad():
                # extract_state returns a CPU torch.Tensor; move + cast safely
                x_t = x.detach().to(device=device, dtype=torch.float32)
                if x_t.dim() == 1:
                    x_t = x_t.unsqueeze(0)
                mean = ppo_agent.policy.actor(x_t)
                u = ppo_agent.policy.actor.squash(mean).squeeze(0).cpu().numpy()
                u = np.clip(u, action_min, action_max)

            ts = tmp_env.step(u)
            ep_ret += float(ts.reward or 0.0)
            if ts.last():
                break

        tmp_env.close()
        returns.append(ep_ret)

    ppo_agent.policy.train()
    return float(np.mean(returns)), float(np.std(returns))

print("Staring training...")
while time_step <= T_max:

    ts = env.reset()
    state = extract_state(ts)
    current_ep_reward = 0.0
    distances = [0.0]  # Default for tasks without distance metric
    episode_start_time = datetime.now().replace(microsecond=0)

    # for _ in tqdm(range(1, max_ep_len + 1)):
    for _ in range(1, max_ep_len + 1):
        # select action with policy
        action = ppo_agent.get_action(state)
        ts = env.step(action)
        reward = ts.reward if ts.reward is not None else 0.0
        done = ts.last()
        state = extract_state(ts)

        # saving reward and is_terminals
        ppo_agent.buffer.rewards.append(reward)
        ppo_agent.buffer.is_terminals.append(done)

        time_step += 1
        current_ep_reward += float(reward)

        # update PPO agent
        if time_step % update_timestep == 0:
            ppo_agent.update()

        if (time_step % action_std_decay_freq == 0) and (not learned_std):
            ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

        if done:
            break

    episode_wall_time = datetime.now().replace(microsecond=0) - episode_start_time
    total_training_time += float(episode_wall_time.total_seconds())

    # running average training reward (not MC-eval)
    print_running_reward += current_ep_reward
    print_running_episodes += 1

    if print_counter % print_freq == 0 and False:
        print_avg_reward = (print_running_reward / max(print_running_episodes, 1))
        print_avg_reward = round(float(print_avg_reward), 2)
        print(
            "Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(
                i_episode, time_step, print_avg_reward
            )
        )

    # periodic checkpoint + deterministic MC evaluation logging
    if (time_step - last_checkpoint_timestep) >= save_model_freq:
        print("--------------------------------------------------------------------------------------------")
        print("saving model at : " + policy_target_path)
        ppo_agent.save(policy_target_path)
        print("model saved")

        hyperparams = ppo_agent.get_hyperparameters()
        avg_rewards, std_rewards = eval_deterministic_policy(ppo_agent)
        logger.log(i_episode, time_step, avg_rewards, std_rewards, distances, total_training_time, hyperparams)
        logger.save(filename=log_filename)

        windowed_average_reward = logger.compute_windowed_avg_reward()
        total_training_time = 0.0
        last_checkpoint_timestep = time_step

        print("Logged MC eval mean/std : ", round(avg_rewards, 2), "/", round(std_rewards, 2))
        print("Windowed avg reward     : ", round(float(windowed_average_reward), 2))
        print("Elapsed Time (overall)  : ", datetime.now().replace(microsecond=0) - start_time)
        print("--------------------------------------------------------------------------------------------")

    print_counter += 1
    i_episode += 1

env.close()

ppo_agent.save(policy_target_path)


