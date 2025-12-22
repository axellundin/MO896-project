from ml.models.SAC_models import SAC_Agent
from settings import *
from util.model_storage import *
from util.simulation_help import *
import torch
import os
from datetime import datetime
from dm_control import suite
import numpy as np
from util.logger import Logger

# Task configuration
domain = "hopper"
task = "stand"
# task = "hop"

# Files
policy_filename_best = f"sac_{domain}_{task}_best.pt"
log_filename_best = f"sac_{domain}_{task}_best.npz"
replay_buf_filename_best = f"sac_er_{domain}_{task}_best.npz"

policy_filename_latest = f"sac_{domain}_{task}_latest.pt"
log_filename_latest = f"sac_{domain}_{task}_latest.npz"
replay_buf_filename_latest = f"sac_er_{domain}_{task}_latest.npz"

# Environment setup
env = suite.load(domain_name=domain, task_name=task)
action_spec = env.action_spec()
observation_spec = env.observation_spec()
physics = env.physics

# Extract dimensionalities
x_dim = int(sum(np.prod(spec.shape) for spec in observation_spec.values()))
u_dim = action_spec.shape[0]
action_min = action_spec.minimum
action_max = action_spec.maximum

# ------ Default hyperparams --------
# Models setup
hidden_dim = 256
num_layers = 2

# Training parameters
max_ep_len = 1000                   
max_ep_len = 200                   
T_max = int(4e5)               
batch_size = 256
min_buf_size = 5000 

gamma = 0.99
lr_actor = 1e-4    
lr_critic = 3e-4    
# alpha=0.05
alpha=0.02
tau=0.005
reward_scale = 1


logger = Logger(log_filename_latest)

latest_hyperparams = logger.get_latest_hyperparams()
if latest_hyperparams is not None:
    hidden_dim = latest_hyperparams['hidden_dim']
    num_layers = latest_hyperparams['num_layers']
    batch_size = latest_hyperparams['batch_size']
    gamma = latest_hyperparams['gamma']
    lr_actor = latest_hyperparams['lr_actor'] 
    lr_critic = latest_hyperparams['lr_critic'] 
    alpha=latest_hyperparams['alpha'] 
    tau=latest_hyperparams['tau'] 

# other settings 
print_freq = 10 

sac_agent = SAC_Agent(x_dim, u_dim, hidden_dim, num_layers, batch_size, action_min, action_max, lr_actor,lr_critic, gamma, alpha, tau)

policy_target_path_best = os.path.join(models_dir, policy_filename_best)
policy_target_path_latest = os.path.join(models_dir, policy_filename_latest)

if os.path.exists(policy_target_path_latest):
    sac_agent.load(policy_target_path_latest, er_filename=replay_buf_filename_latest)
    print("Loaded SAC models from file")

start_time = datetime.now().replace(microsecond=0)
time_step = logger.time_steps[-1] if len(logger.time_steps) > 0 else 0
i_episode = logger.episode_numbers[-1] if len(logger.episode_numbers) > 0 else 0
print_counter = 0
total_training_time = 0
windowed_average_reward = 0

def eval_deterministic_policy(sac_agent, n_episodes=5, max_ep_len=1000):
    sac_agent.policy.eval()
    returns = []

    for _ in range(n_episodes):
        tmp_env = suite.load(domain_name=domain, task_name=task)  
        ts = tmp_env.reset()
        ep_ret = 0.0

        for _ in range(max_ep_len):
            x = extract_state(ts)
            with torch.no_grad():
                if isinstance(x, torch.Tensor):
                    x_t = x.detach().to(device=device, dtype=torch.float32)
                else:
                    x_t = torch.as_tensor(x, device=device, dtype=torch.float32)

                if x_t.dim() == 1:
                    x_t = x_t.unsqueeze(0)
                mean, _ = sac_agent.policy.actor(x_t)
                u = sac_agent.policy.actor.squash(mean).squeeze(0).cpu().numpy()
                u = np.clip(u, action_min, action_max)

            ts = tmp_env.step(u)
            ep_ret += float(ts.reward or 0.0)
            if ts.last():
                break

        tmp_env.close()
        returns.append(ep_ret)

    sac_agent.policy.train()
    return float(np.mean(returns)), float(np.std(returns))

print("Staring training...")
while time_step <= T_max:
    ts = env.reset()
    state = extract_state(ts)
    
    current_ep_reward = 0
    current_ep_len = 0
    distances = [0.0]
    episode_start_time = datetime.now().replace(microsecond=0)

    for t in range(1, max_ep_len+1):
    
        # select action with policy
        if sac_agent.buffer.ptr > min_buf_size:
            action = sac_agent.get_action(state)
        else: 
            action = np.random.uniform(action_min, action_max)
            sac_agent.last_action = action
            sac_agent.last_state = state
        ts = env.step(action)
        reward = ts.reward if ts.reward is not None else 0.0
        
        done = ts.last()
        state = extract_state(ts)
        sac_agent.add_to_buffer(reward * reward_scale, state, done)

        time_step +=1
        current_ep_len+=1
        current_ep_reward += reward

        # update SAC agent
        if sac_agent.buffer.ptr > min_buf_size:
            sac_agent.update()

        if done:
            break
    
    last_best = logger.last_best_rewards_avg
    ep_reward = current_ep_reward
    episode_wall_time = datetime.now().replace(microsecond=0) - episode_start_time
    total_training_time += episode_wall_time.total_seconds()

    if print_counter % print_freq == 0:
        print("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step, windowed_average_reward))
    
    if sac_agent.buffer.ptr > min_buf_size:
        
        if last_best < windowed_average_reward:
            print("--------------------------------------------------------------------------------------------")
            print("saving model at : " + policy_target_path_best)
            sac_agent.save(policy_target_path_best, er_filename=replay_buf_filename_best)
            logger.save(filename=None)
            print("model saved")
            print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
            print("--------------------------------------------------------------------------------------------")
        
        if i_episode % print_freq == 0:
            hyperparams = sac_agent.get_hyperparameters()
            avg_rewards, std_rewards = eval_deterministic_policy(sac_agent)
            logger.log(i_episode, time_step, avg_rewards, std_rewards, distances, total_training_time, hyperparams)
            windowed_average_reward = logger.compute_windowed_avg_reward()
            total_training_time = 0

            print("Saving checkpoint")
            sac_agent.save(policy_target_path_latest, er_filename=replay_buf_filename_latest)
            logger.save(filename=log_filename_latest)

    print_counter += 1

    i_episode += 1

env.close()

