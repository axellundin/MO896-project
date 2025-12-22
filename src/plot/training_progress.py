from util.logger import Logger
from ml.replay_buffer import ReplayBuffer
import matplotlib.pyplot as plt
import numpy as np


# Method
method = "ppo"
# method = "sac"

# Task configuration
# domain = "cartpole"
# task = "swingup"

# domain = "fish"
# task = "swim"

domain = "cheetah"
task = "run"

# domain = "hopper"
# task = "hop"
# task = "stand"

buf_filename = f"sac_er_{domain}_{task}_latest.npz"
buffer = ReplayBuffer(1, 1, 1)
buffer.load(buf_filename)   

r = buffer.r
print(np.sum(r==0), np.sum(r==0) / len(r), np.mean(r==0), np.std(r)) 

# Files
log_filename = f"{method}_{domain}_{task}_latest.npz"
# log_filename = f"{method}_{domain}_{task}.npz"

logger = Logger(log_filename)

results = [(ts, r) for ts, r in zip(logger.time_steps, logger.rewards)]
print("reults:", results)
print("reults:", logger.time_steps)

plt.plot(logger.time_steps, logger.rewards)
plt.show()
