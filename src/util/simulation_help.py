import torch
import numpy as np

def extract_state(time_step):
    observations = []
    for key, value in time_step.observation.items():
        observations.append(value.flatten())
    state = np.concatenate(observations)
    return torch.tensor(state, dtype=torch.float32)
