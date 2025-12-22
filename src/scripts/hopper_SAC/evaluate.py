from dm_control import suite
from dm_control import viewer
import numpy as np
import torch

from ml.models.SAC_models import SAC_Agent
from util.simulation_help import extract_state
from settings import *

# Task configuration
domain = "hopper"
task = "stand"

# Files
policy_filename = f"sac_{domain}_{task}_latest_OLD2.pt"
# policy_filename = f"sac_{domain}_{task}_best.pt"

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
alpha=0.2
tau=0.005

# other settings 
print_freq = max_ep_len * 10               

sac_agent = SAC_Agent(x_dim, u_dim, hidden_dim, num_layers, batch_size, action_min, action_max, lr_actor, lr_critic, gamma, alpha, tau)

policy_target_path = os.path.join(models_dir, policy_filename)

if os.path.exists(policy_target_path):
    sac_agent.load(policy_target_path)
    print("Loaded actor models from file")
sac_agent.policy.eval() 

def run_SAC_policy(time_step):
    x = extract_state(time_step)
    with torch.no_grad():
        u, _ = sac_agent.policy.actor(x.to(device))
        u = sac_agent.policy.actor.squash(u)

        # u,_ = sac_agent.policy.act(x.to(device))

        u = u.cpu().numpy()


        # u = np.random.uniform(action_min, action_max)
        print("action:", u)
        print("reward:", time_step.reward)
        u = np.clip(u, action_min, action_max)
    return u

# Launch the viewer application.
viewer.launch(env, policy=run_SAC_policy)

