import os
from os import PathLike
import torch
from settings import *
from torch import nn

def save_model_to_file(model:nn.Module, filename: PathLike):
    os.makedirs(models_dir, exist_ok=True)
    full_file_path = os.path.join(models_dir, filename)
    torch.save(model.state_dict(), full_file_path)

def load_model_from_file(model:nn.Module, filename: PathLike):
    full_file_path = os.path.join(models_dir, filename)
    model.load_state_dict(torch.load(full_file_path))
    return model