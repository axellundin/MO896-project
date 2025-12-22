from dm_control import suite
from dm_control import viewer
import numpy as np

# Environment setup
env = suite.load(domain_name="quadruped", task_name="run")
action_spec = env.action_spec()

# Get the initial time_step to inspect the observation.
time_step = env.reset()

# Print the available observation keys and their shapes.
if hasattr(time_step, 'observation'):
    print("Observation spec keys and shapes:")
    for key, value in time_step.observation.items():
        print(f"  {key}: {value.shape}")
else:
    print("No observation available.")

# For this environment, let's select the main observation (commonly 'observations' or similar).
# You might need to adjust the key based on your environment.
# Print overall observation dimensionality (sum over all sub-keys)
obs_dim_total = 0
for key, value in time_step.observation.items():
    obs_shape = value.shape
    obs_dim = np.prod(obs_shape)
    obs_dim_total += obs_dim
    print(f"Observation '{key}': shape = {obs_shape}, total dims = {obs_dim}")
print(f"Total observation dimensionality: {obs_dim_total}")

# Print action spec info
print("Action Spec:")
print(f"  Shape: {action_spec.shape}")
# You can also access min/max if you wish:
print(f"  Minimum: {action_spec.minimum}")
print(f"  Maximum: {action_spec.maximum}")
print(f"Action dimensionality: {np.prod(action_spec.shape)}")

