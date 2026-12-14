"""Token arrays on disk and random (input, target) batches."""
from __future__ import annotations

import numpy as np
import torch


def open_tokens(path: str) -> np.ndarray:
    """Memory-map a uint16 .npy token file; only the pages that batches touch are read."""
    return np.load(path, mmap_mode="r")


def make_batch(tokens: np.ndarray, starts, context_length: int, device: torch.device | str):
    """For each start s: input tokens[s : s+T], target tokens[s+1 : s+T+1]."""
    rows = np.stack([tokens[s : s + context_length + 1] for s in starts]).astype(np.int64)
    x, y = torch.from_numpy(rows[:, :-1]), torch.from_numpy(rows[:, 1:])
    device = torch.device(device)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def random_starts(n_tokens: int, batch_size: int, context_length: int, rng: np.random.Generator) -> np.ndarray:
    # largest start is n_tokens - context_length - 1, so the last target is still in range
    return rng.integers(0, n_tokens - context_length, size=batch_size)


def sample_batch(tokens: np.ndarray, batch_size: int, context_length: int, device, rng: np.random.Generator):
    return make_batch(tokens, random_starts(len(tokens), batch_size, context_length, rng), context_length, device)


def fixed_batches(tokens: np.ndarray, n_batches: int, batch_size: int, context_length: int, device, seed: int = 1234):
    """The same evaluation batches every time, so validation losses are comparable across runs."""
    rng = np.random.default_rng(seed)
    return [sample_batch(tokens, batch_size, context_length, device, rng) for _ in range(n_batches)]
