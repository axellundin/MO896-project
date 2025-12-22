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
domain = "fish"
task = "swim"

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

# Task specification 
target_movement_axis = np.array([1, 0, 0])
target_movement_amplitude = .5
target_movement_frequency = 1
target_base_pos = np.array([0,0,0])

def update_target_pos(t):
    global target_base_pos
    delta_t = physics.timestep()
    time_value = t * delta_t

    target_offset = target_movement_amplitude * np.cos(
        target_movement_frequency * time_value
        ) * np.array([1,0,0])

    physics.named.model.geom_pos['target'][:] =  target_base_pos + target_offset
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

# ------ Default hyperparams --------
# Models setup
hidden_dim = 256
num_layers = 2

# Training parameters
max_ep_len = 1000                   
T_max = int(3e6)   
print_freq = max_ep_len * 10               
save_model_freq = int(print_freq)    
batch_size = 256
min_buf_size = 20000 

gamma = torch.tensor(0.99).to(device)
lr_actor = 1e-4    
lr_critic = 3e-4    
alpha=0.01
tau=0.005
reward_scale = 1

# -------- Load earlier state --------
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

alpha=0.02 # Override cache
lr_actor = 1e-4
tau=0.005

# other settings 
print_freq = 1 # Every episode

sac_agent = SAC_Agent(x_dim, u_dim, hidden_dim, num_layers, batch_size, action_min, action_max, lr_actor,lr_critic, gamma, alpha, tau)

#  ****** DEBUG *****
print(f"DEBUG: Alpha (entropy coefficient) = {alpha} (fixed, not automatic entropy tuning)")
print(f"DEBUG: Alpha type: {'Fixed' if not hasattr(sac_agent, 'log_alpha') or sac_agent.log_alpha is None else 'Automatic'}")
# *********************

policy_target_path_best = os.path.join(models_dir, policy_filename_best)
policy_target_path_latest = os.path.join(models_dir, policy_filename_latest)

if os.path.exists(policy_target_path_latest):
    sac_agent.load(policy_target_path_latest, er_filename=replay_buf_filename_latest)
    print("Loaded SAC models from file")

start_time = datetime.now().replace(microsecond=0)
time_step = logger.time_steps[-1] if len(logger.time_steps) > 0 else 0
i_episode = logger.episode_numbers[-1] if len(logger.episode_numbers) > 0 else 0
print_counter = 0

#  ****** DEBUG *****
episode_rewards_debug = []
# *********************

print("Staring training...")
while time_step <= T_max:
    ts = env.reset()
    target_base_pos = physics.named.data.geom_xpos['target'].copy()
    state = extract_state(ts)
    
    #  ****** DEBUG *****
    if i_episode == 0:
        state_np = np.array(state) if not isinstance(state, np.ndarray) else state
        print(f"DEBUG: Observation stats - mean={np.mean(state_np):.4f}, std={np.std(state_np):.4f}, min={np.min(state_np):.4f}, max={np.max(state_np):.4f}")
        print(f"DEBUG: Observations {'ARE' if np.abs(np.mean(state_np)) < 1.0 and np.std(state_np) < 5.0 else 'ARE NOT'} normalized (rough check)")
    # *********************
    
    current_ep_reward = 0
    current_ep_len = 0
    distances = []
    episode_start_time = datetime.now().replace(microsecond=0)

    for t in range(1, max_ep_len+1):
    
        # update_target_pos(t)

        # select action with policy
        action = sac_agent.get_action(state)
        ts = env.step(action)
        distances.append(compute_distance())
        reward = ts.reward if ts.reward is not None else 0.0
        done = ts.last()
        state = extract_state(ts)
        sac_agent.add_to_buffer(reward * reward_scale, state, done)

        time_step +=1
        current_ep_len+=1
        current_ep_reward += reward

        # update SAC agent
        if sac_agent.buffer.ptr > min_buf_size:
            #  ****** DEBUG *****
            if time_step % (max_ep_len * 5) == 0:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
                    q1_val = sac_agent.policy.Q1(state_tensor, action_tensor).item()
                    q2_val = sac_agent.policy.Q2(state_tensor, action_tensor).item()
                    print(f"DEBUG: Q-values at timestep {time_step} - Q1={q1_val:.4f}, Q2={q2_val:.4f}")
                    if abs(q1_val) > 1000 or abs(q2_val) > 1000:
                        print(f"DEBUG: WARNING - Q-values may be exploding!")
                    elif abs(q1_val) < 0.01 and abs(q2_val) < 0.01:
                        print(f"DEBUG: WARNING - Q-values very close to zero!")
            # *********************
            sac_agent.update()

        if done:
            break
    
    last_best = logger.last_best_rewards_avg
    ep_reward = current_ep_reward
    
    #  ****** DEBUG *****
    episode_rewards_debug.append(ep_reward)
    if len(episode_rewards_debug) >= 10:
        recent_rewards = episode_rewards_debug[-10:]
        reward_mean = np.mean(recent_rewards)
        reward_std = np.std(recent_rewards)
        reward_min = np.min(recent_rewards)
        reward_max = np.max(recent_rewards)
        print(f"DEBUG: Episode reward variance (last 10 episodes) - mean={reward_mean:.4f}, std={reward_std:.4f}, min={reward_min:.4f}, max={reward_max:.4f}")
        if reward_std < 1e-6:
            print(f"DEBUG: WARNING - Episode rewards are LITERALLY IDENTICAL (no variance)!")
        elif reward_std < 0.01:
            print(f"DEBUG: WARNING - Episode rewards have very low variance!")
    # *********************
    
    hyperparams = sac_agent.get_hyperparameters()
    episode_wall_time = datetime.now().replace(microsecond=0) - episode_start_time
    logger.log(i_episode, time_step, ep_reward, distances, episode_wall_time, hyperparams)
    windowed_average_reward = logger.compute_windowed_avg_reward()

    if print_counter % print_freq == 0:
        print("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step, windowed_average_reward))
    
    if sac_agent.buffer.ptr > min_buf_size:
        if i_episode % print_freq == 0:
            print("Saving checkpoint")
            sac_agent.save(policy_target_path_latest, er_filename=replay_buf_filename_latest)
            logger.save(filename=log_filename_latest)
        
        if last_best < windowed_average_reward:
            print("--------------------------------------------------------------------------------------------")
            print("saving model at : " + policy_target_path_best)
            sac_agent.save(policy_target_path_best, er_filename=replay_buf_filename_best)
            logger.save(filename=None)
            print("model saved")
            print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
            print("--------------------------------------------------------------------------------------------")

    print_counter += 1

    i_episode += 1

env.close()

# sac_agent.save(policy_target_path)


