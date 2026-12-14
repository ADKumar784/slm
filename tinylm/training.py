"""Loss, optimizer, learning-rate schedule, mixed precision step, evaluation and checkpoints."""
from __future__ import annotations

import contextlib
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


def unwrap(model: nn.Module) -> nn.Module:
    """torch.compile wraps a module; checkpoints always store the original one."""
    return getattr(model, "_orig_mod", model)


# --------------------------------------------------------------------------- loss
def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over all positions, in fp32 even if the logits are fp16."""
    return F.cross_entropy(logits.float().flatten(0, -2), targets.flatten())


# --------------------------------------------------------------------------- optimizer
def make_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.1, betas=(0.9, 0.95), eps: float = 1e-8):
    """AdamW. Matrices (embeddings, projections) are decayed; norm gains (1-D) are not."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=fused or None)


def cosine_lr(step: int, peak: float, floor: float, warmup: int, total: int) -> float:
    """Linear warm-up from 0 to `peak` over `warmup` steps, cosine decay to `floor` at
    step `total`, constant `floor` afterwards."""
    if step < warmup:
        return peak * step / warmup
    if step >= total:
        return floor
    frac = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


def make_scheduler(optimizer, peak: float, floor: float, warmup: int, total: int) -> LambdaLR:
    return LambdaLR(optimizer, lambda s: cosine_lr(s, peak, floor, warmup, total) / peak)


# --------------------------------------------------------------------------- precision
def autocast(device_type: str, precision: str):
    """fp16 autocast on CUDA (runs on T4 GPUs too), otherwise plain fp32."""
    if precision == "fp16" and device_type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(device_type: str, precision: str) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=precision == "fp16" and device_type == "cuda")


# --------------------------------------------------------------------------- steps
def train_step(model, x, y, optimizer, scheduler, scaler, precision: str = "fp16", clip: float = 1.0) -> dict:
    model.train()
    with autocast(x.device.type, precision):
        logits = model(x)
    loss = next_token_loss(logits, y)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)  # clip the real gradients, not the scaled ones
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
    scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    scaler.step(optimizer)  # silently skipped when gradients contain inf / NaN
    scaler.update()
    new_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    scheduler.step()
    return {"loss": loss.item(), "grad_norm": float(grad_norm), "scale": new_scale, "skipped": new_scale < scale}


@torch.no_grad()
def evaluate(model, batches, precision: str = "fp16") -> float:
    model.eval()
    losses = []
    for x, y in batches:
        with autocast(x.device.type, precision):
            losses.append(next_token_loss(model(x), y).item())
    model.train()
    return sum(losses) / max(1, len(losses))


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, optimizer, scheduler, scaler, step: int, rng: np.random.Generator, extra: dict | None = None):
    torch.save(
        {
            "model": unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python": random.getstate(),
                "numpy_batches": rng.bit_generator.state,
            },
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, rng: np.random.Generator | None = None, device="cpu") -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    unwrap(model).load_state_dict(ckpt["model"])
    for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
        if obj is not None:
            obj.load_state_dict(ckpt[key])
    states = ckpt["rng"]
    torch.set_rng_state(states["torch"].cpu())  # must be a CPU tensor even after map_location
    if states["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["cuda"]])
    random.setstate(states["python"])
    if rng is not None:
        rng.bit_generator.state = states["numpy_batches"]
    return ckpt
