"""Kleine Hilfsmittel: Seeding und CUDA-synchronisierter Timer."""
from __future__ import annotations

import random
import time

import numpy as np
import torch


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Timer:
    """Wall-clock-Timer mit CUDA-Synchronisation (sonst wären GPU-Zeiten falsch)."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.elapsed = 0.0

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t0
