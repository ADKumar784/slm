"""Write a story with a trained model (CPU is fine).

  python generate.py --model-dir release --prompt "Once upon a time" --temperature 0.8 --top-p 0.9 --seed 42

--model-dir must contain config.json, model.pt and tokenizer.json.
"""
import argparse
import json
import os
import time

import torch

from tinylm import LMConfig, TinyLM, Tokenizer, generate_text


def load_model(model_dir: str, device: str) -> TinyLM:
    with open(os.path.join(model_dir, "config.json")) as f:
        model = TinyLM(LMConfig.from_dict(json.load(f)))
    weights = torch.load(os.path.join(model_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description="Generate text with a trained TinyLM")
    ap.add_argument("--model-dir", default="release")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-cache", action="store_true", help="recompute the whole context every step")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    model = load_model(args.model_dir, args.device)
    tokenizer = Tokenizer.load(os.path.join(args.model_dir, "tokenizer.json"))

    t0 = time.perf_counter()
    text, n = generate_text(model, tokenizer, args.prompt, args.max_new_tokens, temperature=args.temperature,
                            top_k=args.top_k, top_p=args.top_p, generator=gen, use_cache=not args.no_cache)
    dt = time.perf_counter() - t0
    print(text)
    print(f"\n[{n} tokens in {dt:.2f}s, {n / max(dt, 1e-9):.1f} tokens/s, {args.device}]")


if __name__ == "__main__":
    main()
