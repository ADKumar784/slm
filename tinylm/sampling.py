"""Text generation: temperature, top-k and top-p (nucleus) sampling, with a KV cache."""
from __future__ import annotations

import torch

from .model import TinyLM


def nucleus_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero out everything outside the smallest set of most likely tokens whose total mass
    reaches top_p, then renormalise. The most likely token is always kept."""
    if top_p >= 1.0:
        return probs
    sorted_p, order = probs.sort(dim=-1, descending=True)
    mass_before = sorted_p.cumsum(dim=-1) - sorted_p
    sorted_p = torch.where(mass_before < top_p, sorted_p, torch.zeros_like(sorted_p))
    out = torch.zeros_like(probs).scatter(-1, order, sorted_p)
    return out / out.sum(dim=-1, keepdim=True)


def pick_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """logits: (vocab,). temperature <= 0 means greedy (argmax)."""
    logits = logits.float()
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if 0 < top_k < logits.numel():
        kth = logits.topk(top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = nucleus_filter(logits.softmax(-1), top_p)
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate_ids(
    model: TinyLM,
    prompt: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_id: int | None = None,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> list[int]:
    """Returns the new token ids only (without the stop token).

    Without the cache every step re-runs the last context_length tokens. With the cache only
    the new token is run; when the cache is full it is rebuilt from the last 3/4 of the
    context, so for very long outputs the two modes can differ slightly."""
    model.eval()
    device = next(model.parameters()).device
    ctx = model.cfg.context_length
    tokens = list(prompt) or ([stop_id] if stop_id is not None else [0])
    produced: list[int] = []
    cache, feed = None, None

    for _ in range(max_new_tokens):
        if not use_cache:
            logits = model(torch.tensor([tokens[-ctx:]], device=device))[0, -1]
        else:
            if cache is None or len(cache) + 1 > ctx:
                cache = model.new_cache()
                keep = tokens[-ctx:] if len(tokens) <= ctx else tokens[-(3 * ctx // 4):]
                feed = keep
            logits = model(torch.tensor([feed], device=device), cache=cache)[0, -1]
        nxt = pick_next(logits, temperature, top_k, top_p, generator)
        if stop_id is not None and nxt == stop_id:
            break
        tokens.append(nxt)
        produced.append(nxt)
        feed = [nxt]
    return produced


def generate_text(model: TinyLM, tokenizer, prompt: str, max_new_tokens: int = 256, **kwargs) -> tuple[str, int]:
    """Returns (prompt + generated text, number of generated tokens)."""
    stop_id = tokenizer.special_ids.get("<|endoftext|>")
    prompt_ids = tokenizer.encode(prompt)
    new = generate_ids(model, prompt_ids, max_new_tokens, stop_id=stop_id, **kwargs)
    return tokenizer.decode(prompt_ids + new), len(new)
