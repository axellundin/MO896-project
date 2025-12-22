from dm_control import suite
from dm_control import viewer
import numpy as np
import torch

from ml.models.PPO_models import PPO
from util.simulation_help import extract_state
from settings import *

# Task configuration
domain = "fish"
# task = "swim"
task = "upright"

# Files
policy_filename = f"ppo_{domain}_{task}_latest.pt"
# policy_filename = f"ppo_{domain}_{task}_best.pt"

# Environment setup
env = suite.load(domain_name=domain, task_name=task)
action_spec = env.action_spec()
observation_spec = env.observation_spec()

# Extract dimensionalities (must match ac_cartpole_swingup.py)
x_dim = int(sum(np.prod(spec.shape) for spec in observation_spec.values()))
u_dim = action_spec.shape[0]
action_min = action_spec.minimum
action_max = action_spec.maximum

# Model architecture (must match ac_cartpole_swingup.py)
actor_hidden_dim = 64
actor_num_layers = 4

gamma = torch.tensor(0.99).to(device)
eps_clip= torch.tensor(0.2).to(device)
lr_actor = 0.0003    
lr_critic = 0.001    

action_std = 0.6                   
action_std_decay_rate = 0.05       
min_action_std = 0.1               
action_std_decay_freq = int(2.5e5) 

# other settings 
max_ep_len = 1000                   
T_max = int(3e6)   
print_freq = max_ep_len * 10        
log_freq = max_ep_len * 2           
save_model_freq = int(print_freq)    
update_timestep = max_ep_len * 4  
K_epoch=80
print_freq = max_ep_len * 10      
         

ppo_agent = PPO(x_dim, u_dim, gamma, eps_clip, K_epoch, action_min, action_max, action_std, lr_actor, lr_critic)

policy_target_path = os.path.join(models_dir, policy_filename)

if os.path.exists(policy_target_path):
    ppo_agent.load(policy_target_path)
    print("Loaded actor models from file")
ppo_agent.policy.eval()  # Set to evaluation mode

def run_PPO_policy(time_step):
    """Deterministic policy used by the viewer."""
    x = extract_state(time_step)
    with torch.no_grad():
        u_raw = ppo_agent.policy.actor(x.to(device))
        u = ppo_agent.policy.actor.squash(u_raw)
        u = u.cpu().numpy()
        u = np.clip(u, action_min, action_max)
    return u

# Launch the viewer application.
viewer.launch(env, policy=run_PPO_policy)


