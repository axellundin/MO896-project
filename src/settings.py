import os 
import torch
device = torch.device("mps" if torch.mps.is_available() else "cpu")

base_dir = os.path.dirname(__file__)
results_dir = os.path.join(base_dir, "results")
models_dir = os.path.join(results_dir, "models")
figs_dir = os.path.join(results_dir, "figs")
cache_dir = os.path.join(results_dir, "cache")
logs_dir = os.path.join(results_dir, "logs")