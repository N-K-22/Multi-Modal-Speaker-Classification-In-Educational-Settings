"""GPU / reproducibility helpers."""
import os
import random
import subprocess

import numpy as np


def get_freer_gpu():
    """Index of the GPU with the most free memory (None if no NVIDIA GPU is visible).

    Uses nvidia-smi through subprocess (no temporary 'tmp' file like the old version)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        free = [int(x) for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return None
    return free.index(max(free)) if free else None


def set_seed(seed, deterministic=True):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)


def select_device():
    """Pick the freest GPU (or CPU) and make it the current device."""
    import torch
    if not torch.cuda.is_available():
        return torch.device("cpu")
    gpu_id = get_freer_gpu()
    if gpu_id is None or gpu_id >= torch.cuda.device_count():
        gpu_id = 0
    torch.cuda.set_device(gpu_id)
    return torch.device(f"cuda:{gpu_id}")
