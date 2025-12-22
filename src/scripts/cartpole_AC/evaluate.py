from dm_control import suite
from dm_control import viewer
import numpy as np
import torch

from ml.models.AC_models import Actor
from util.model_storage import load_model_from_file
from util.simulation_help import extract_state

# Task configuration (must match ac_cartpole_swingup.py)
domain = "cartpole"
task = "swingup"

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

# Create actor model with same architecture
actor = Actor(x_dim, u_dim, actor_hidden_dim, actor_num_layers, action_min, action_max).float()

# Load the trained policy (file name must match training script)
actor_filename = f"actor_target_{domain}_{task}.pt"
load_model_from_file(actor, actor_filename)
actor.eval()  # Set to evaluation mode


def run_AC_policy(time_step):
    """Deterministic policy used by the viewer."""
    x = extract_state(time_step)
    with torch.no_grad():
        u = actor(x).cpu().numpy()
        # No exploration noise during evaluation
        u = np.clip(u, action_min, action_max)
    return u


# Launch the viewer application.
viewer.launch(env, policy=run_AC_policy)


