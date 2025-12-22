import numpy as np
import os
from settings import *

class Logger:
    def __init__(self, filename, load=True, best_reward_window_size=3):
        self.best_reward_window_size = best_reward_window_size
        self.last_best_rewards_avg = 0
        self.episode_numbers = []
        self.time_steps = []
        self.rewards = []
        self.reward_stds = []
        self.mean_distances = []
        self.max_distances = []
        self.hyperparams = []
        self.episode_wall_times = []
        self.filepath = os.path.join(logs_dir, filename)
        if load: 
            self.load()

    def log(self, episode_number, time_step, reward, reward_std, distances, episode_wall_time, hyperparams):
        self.episode_numbers.append(episode_number)
        self.time_steps.append(time_step)
        self.rewards.append(reward)
        self.reward_stds.append(reward_std)
        self.mean_distances.append(np.mean(distances))
        self.max_distances.append(np.max(distances))
        self.episode_wall_times.append(episode_wall_time)
        self.hyperparams.append(hyperparams)
        self.last_best_rewards_avg = max(self.last_best_rewards_avg, self.compute_windowed_avg_reward())
        # print(f"after update, {self.last_best_rewards_avg=}")

    def compute_windowed_avg_reward(self):
        recent_rewards = self.rewards[-self.best_reward_window_size:]
        return np.mean(recent_rewards) if recent_rewards else 0

    def get_latest_hyperparams(self) -> dict|None:
        if len(self.hyperparams) == 0:
            return None
        return self.hyperparams[-1]

    def save(self, filename=None):
        dirname = os.path.dirname(self.filepath)
        filepath = self.filepath
        if filename is not None:
            filepath = os.path.join(logs_dir, filename)
            dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        np.savez_compressed(
            filepath,
            last_best_rewards_avg=np.array(self.last_best_rewards_avg),
            best_reward_window_size=np.array(self.best_reward_window_size),
            episode_numbers=np.array(self.episode_numbers),
            time_steps=np.array(self.time_steps),
            rewards=np.array(self.rewards),
            reward_stds=np.array(self.reward_stds),
            mean_distances=np.array(self.mean_distances),
            max_distances=np.array(self.max_distances),
            episode_wall_times=np.array(self.episode_wall_times),
            hyperparams=np.array(self.hyperparams, dtype=object)
        )
    
    def load(self, filename=None):
        filepath = self.filepath
        if filename is not None:
            filepath = os.path.join(logs_dir, filename)
        if os.path.exists(filepath):
            data = np.load(filepath, allow_pickle=True)
            self.last_best_rewards_avg = data['last_best_rewards_avg'].tolist()
            self.best_reward_window_size = data['best_reward_window_size'].tolist()
            self.episode_numbers = data['episode_numbers'].tolist()
            self.time_steps = data['time_steps'].tolist()
            self.rewards = data['rewards'].tolist()
            self.reward_stds = data['reward_stds'].tolist()
            self.mean_distances = data['mean_distances'].tolist()
            self.max_distances = data['max_distances'].tolist()
            self.episode_wall_times = data['episode_wall_times'].tolist()
            self.hyperparams = data['hyperparams'].tolist()