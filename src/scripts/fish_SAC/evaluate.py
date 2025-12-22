from dm_control import suite
from dm_control import viewer
import numpy as np
import torch

from ml.models.SAC_models import SAC_Agent
from util.simulation_help import extract_state
from settings import *

# Task configuration
domain = "fish"
task = "swim"

# Files
policy_filename = f"sac_{domain}_{task}_latest.pt"
# policy_filename = f"sac_{domain}_{task}_best.pt"

# Environment setup
env = suite.load(domain_name=domain, task_name=task)
action_spec = env.action_spec()
observation_spec = env.observation_spec()
physics = env.physics

# Task specification 
target_movement_axis = np.array([1, 0, 0])
target_movement_amplitude = .1
target_movement_frequency = .5
target_base_pos = np.array([0,0,0])

def update_target_pos():
    time_value = env.physics.data.time
    delta_t = physics.timestep()

    target_offset = target_movement_amplitude * np.cos(
        target_movement_frequency * time_value
        ) * np.array([1,0,0]) 

    current_target_pos = physics.named.data.geom_xpos['target'].copy()
    physics.named.model.geom_pos['target'][:] =  target_base_pos + target_offset
    physics.forward()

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
save_model_freq = int(print_freq)    
batch_size = 256

gamma = torch.tensor(0.99).to(device)
lr_actor = 1e-4    
lr_critic = 3e-4      
alpha=0.1 
tau=0.01

# other settings 
print_freq = max_ep_len * 10               

sac_agent = SAC_Agent(x_dim, u_dim, hidden_dim, num_layers, batch_size, action_min, action_max, lr_actor, lr_critic, gamma, alpha, tau)

policy_target_path = os.path.join(models_dir, policy_filename)

if os.path.exists(policy_target_path):
    sac_agent.load(policy_target_path)
    print("Loaded actor models from file")
sac_agent.policy.eval() 

def run_SAC_policy(time_step):
    global target_base_pos
    if env.physics.data.time == 0:
        target_base_pos = physics.named.data.geom_xpos['target'].copy()
    # update_target_pos()
    x = extract_state(time_step)
    with torch.no_grad():
        u, _ = sac_agent.policy.actor(x.to(device))
        u = sac_agent.policy.actor.squash(u)
        u = u.cpu().numpy()
        u = np.clip(u, action_min, action_max)
    return u

# Launch the viewer application.
viewer.launch(env, policy=run_SAC_policy)


