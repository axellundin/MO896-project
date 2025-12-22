from settings import *
from ml.models.PPO_models import PPO
import torch.nn.functional as F
from util.model_storage import *
from util.simulation_help import *
from util.logger import Logger
import torch
import os
from datetime import datetime
from dm_control import suite
import numpy as np

# Task configuration
domain = "fish"
task = "upright"

# Files
policy_filename_best = f"ppo_{domain}_{task}_best.pt"
log_filename_best = f"ppo_{domain}_{task}_best.npz"
replay_buf_filename_best = f"ppo_er_{domain}_{task}_best.npz"

policy_filename_latest = f"ppo_{domain}_{task}_latest.pt"
log_filename_latest = f"ppo_{domain}_{task}_latest.npz"
replay_buf_filename_latest = f"ppo_er_{domain}_{task}_latest.npz"

# Environment setup
env = suite.load(domain_name=domain, task_name=task)
action_spec = env.action_spec()
observation_spec = env.observation_spec()
physics = env.physics

# Task specification 
target_movement_axis = np.array([1, 0, 0])
target_movement_amplitude = 0.05
target_movement_max_speed = 0.05 # length unit per time unit
target_movement_frequency = target_movement_max_speed / target_movement_amplitude

def update_target_pos(t):
  time_value = t * physics.timestep() 
  
  target_offset = target_movement_amplitude * np.cos(
      2 * np.pi * target_movement_frequency * time_value
  ) * target_movement_axis
  
  current_target_pos = physics.named.data.geom_xpos['target'].copy()
  physics.named.model.geom_pos['target'][:] =  current_target_pos + target_offset
  physics.forward()

def compute_distance():
    fish_pos = physics.named.data.site_xpos['torso']
    target_pos = physics.named.data.geom_xpos['target']
    dist = np.linalg.norm(fish_pos - target_pos)
    return dist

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
T_max = int(3e6)   
print_freq = max_ep_len * 10        
log_freq = max_ep_len * 2           
save_model_freq = int(print_freq)    
update_timestep = max_ep_len * 10 
K_epoch=10

gamma = 0.99
eps_clip= torch.tensor(0.2).to(device)
lr_actor = 0.0003    
lr_critic = 0.0001    

action_std_decay_rate = 0.005       
action_std = 0.6     
min_action_std = 0.2              
action_std_decay_freq = int(5e5) 

logger = Logger(log_filename_latest)

latest_hyperparams = logger.get_latest_hyperparams()
if latest_hyperparams is not None:
    hidden_dim = latest_hyperparams['hidden_dim']
    num_layers = latest_hyperparams['num_layers']
    gamma = latest_hyperparams['gamma']
    eps_clip_val = latest_hyperparams['eps_clip']
    if isinstance(eps_clip_val, torch.Tensor):
        eps_clip = eps_clip_val.to(device)
    else:
        eps_clip = torch.tensor(eps_clip_val).to(device)
    K_epoch = latest_hyperparams['K_epochs']
    lr_actor = latest_hyperparams['lr_actor']
    lr_critic = latest_hyperparams['lr_critic']
    action_std = latest_hyperparams['action_std']
    if 'action_std_decay_rate' in latest_hyperparams:
        action_std_decay_rate = latest_hyperparams['action_std_decay_rate']
    if 'min_action_std' in latest_hyperparams:
        min_action_std = latest_hyperparams['min_action_std']
    if 'action_std_decay_freq' in latest_hyperparams:
        action_std_decay_freq = latest_hyperparams['action_std_decay_freq']

print_freq_episodes = 10

ppo_agent = PPO(x_dim, u_dim, gamma, eps_clip, K_epoch, action_min, action_max, action_std, lr_actor, lr_critic, hidden_dim=hidden_dim, num_layers=num_layers)

policy_target_path_best = os.path.join(models_dir, policy_filename_best)
policy_target_path_latest = os.path.join(models_dir, policy_filename_latest)

if os.path.exists(policy_target_path_latest):
    ppo_agent.load(policy_target_path_latest)
    print("Loaded PPO models from file")

start_time = datetime.now().replace(microsecond=0)
time_step = logger.time_steps[-1] if len(logger.time_steps) > 0 else 0
i_episode = logger.episode_numbers[-1] if len(logger.episode_numbers) > 0 else 0
print_counter = 0

print("Staring training...")
while time_step <= T_max:
    ts = env.reset()
    state = extract_state(ts)
    current_ep_reward = 0
    current_ep_len = 0
    distances = []
    episode_start_time = datetime.now().replace(microsecond=0)

    for t in range(1, max_ep_len+1):
        
        # update_target_pos(t)

        # select action with policy
        action = ppo_agent.get_action(state)
        ts = env.step(action)
        distances.append(compute_distance())
        reward = ts.reward if ts.reward is not None else 0.0
        done = ts.last()
        state = extract_state(ts)

        # saving reward and is_terminals
        ppo_agent.buffer.rewards.append(reward)
        ppo_agent.buffer.is_terminals.append(done)

        time_step +=1
        current_ep_len += 1
        current_ep_reward += reward

        # update PPO agent
        if time_step % update_timestep == 0:
            ppo_agent.update()

        # if continuous action space; then decay action std of ouput action distribution
        if time_step % action_std_decay_freq == 0:
            ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

        # break; if the episode is over
        if done:
            break

    last_best = logger.last_best_rewards_avg
    ep_reward = current_ep_reward
    hyperparams = ppo_agent.get_hyperparameters()
    hyperparams['action_std_decay_rate'] = action_std_decay_rate
    hyperparams['min_action_std'] = min_action_std
    hyperparams['action_std_decay_freq'] = action_std_decay_freq
    episode_wall_time = datetime.now().replace(microsecond=0) - episode_start_time
    logger.log(i_episode, time_step, ep_reward, distances, episode_wall_time, hyperparams)
    windowed_average_reward = logger.compute_windowed_avg_reward()

    if i_episode % print_freq_episodes == 0:
        print("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step, windowed_average_reward))

    if i_episode % print_freq_episodes == 0:
        # print("Saving checkpoint")
        ppo_agent.save(policy_target_path_latest)
        logger.save(filename=log_filename_latest)
    
    if last_best < windowed_average_reward:
        print("--------------------------------------------------------------------------------------------")
        print("saving model at : " + policy_target_path_best)
        ppo_agent.save(policy_target_path_best)
        logger.save(filename=None)
        print("model saved")
        print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
        print("--------------------------------------------------------------------------------------------")

    print_counter += 1
    i_episode += 1

env.close()


