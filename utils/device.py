"""
Checking the active PyTorch device, with preference for gpu
Casey Shi
"""

import torch

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        print("No CUDA device found. Using CPU instead.")
        return torch.device("cpu")

def is_gpu_device(device: torch.device) -> bool:
    return device.type == "cuda"