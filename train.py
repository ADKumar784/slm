"""Train a TinyLM on pre-encoded token files.

  python train.py --out runs/main --steps 5000 --lr 3e-3 --compile
  python train.py --config configs/main.json            # options from a JSON file (CLI wins)
  python train.py --out runs/main --resume runs/main/last.pt

Writes to --out: config.json (model shape), options.json, log.csv, last.pt (full checkpoint,
for resuming), and at the end model.pt (weights only) and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

from tinylm.data import fixed_batches, open_tokens, sample_batch
from tinylm.model import LMConfig, TinyLM
from tinylm.training import (
    evaluate,
    load_checkpoint,
    make_grad_scaler,
    make_optimizer,
    make_scheduler,
    save_checkpoint,
    train_step,
    unwrap,
)

COLUMNS = ["step", "tokens", "lr", "train_loss", "val_loss", "grad_norm", "loss_scale", "skipped", "seconds"]


def get_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON file with default values for any option below")
    io = ap.add_argument_group("data and output")
    io.add_argument("--train-tokens", default="data/train.npy")
    io.add_argument("--val-tokens", default="data/valid.npy")
    io.add_argument("--out", default="runs/main")
    m = ap.add_argument_group("model")
    m.add_argument("--vocab-size", type=int, default=10_000)
    m.add_argument("--context-length", type=int, default=256)
    m.add_argument("--d-model", type=int, default=512)
    m.add_argument("--n-layers", type=int, default=4)
    m.add_argument("--n-heads", type=int, default=16)
    m.add_argument("--d-ff", type=int, default=1344)
    m.add_argument("--rope-theta", type=float, default=10_000.0)
    m.add_argument("--tie-embeddings", action="store_true")
    o = ap.add_argument_group("optimisation")
    o.add_argument("--batch-size", type=int, default=32)
    o.add_argument("--steps", type=int, default=5000, help="total optimizer steps (the schedule ends here)")
    o.add_argument("--lr", type=float, default=3e-3, help="peak learning rate")
    o.add_argument("--final-lr-frac", type=float, default=0.1, help="final lr = frac * peak")
    o.add_argument("--warmup-frac", type=float, default=0.05)
    o.add_argument("--weight-decay", type=float, default=0.1)
    o.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.95])
    o.add_argument("--clip", type=float, default=1.0)
    o.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    o.add_argument("--compile", action="store_true")
    o.add_argument("--device", default="auto")
    o.add_argument("--seed", type=int, default=0)
    r = ap.add_argument_group("evaluation, logging, checkpoints")
    r.add_argument("--eval-interval", type=int, default=250)
    r.add_argument("--eval-batches", type=int, default=50)
    r.add_argument("--eval-seed", type=int, default=1234)
    r.add_argument("--print-interval", type=int, default=100)
    r.add_argument("--save-interval", type=int, default=1000)
    r.add_argument("--resume", help="checkpoint to continue from")
    r.add_argument("--stop-after", type=int, help="stop at this step without changing the schedule (simulated interruption)")
    r.add_argument("--overfit-one-batch", action="store_true", help="sanity check: train on one fixed batch")

    first, _ = ap.parse_known_args(argv)
    if first.config:
        with open(first.config) as f:
            ap.set_defaults(**{k.replace("-", "_"): v for k, v in json.load(f).items()})
    return ap.parse_args(argv)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class CsvLog:
    def __init__(self, path: str, keep_until: int | None):
        rows = []
        if keep_until is not None and os.path.exists(path):  # drop rows logged after the checkpoint
            with open(path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= keep_until]
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.writer.writerows(rows)
        self.file.flush()

    def write(self, **row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def main(argv=None) -> dict | None:
    args = get_args(argv)
    device = pick_device(args.device)
    if args.precision == "fp16" and device.type != "cuda":
        print("fp16 needs a CUDA GPU; using fp32")
        args.precision = "fp32"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "options.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_tokens, val_tokens = open_tokens(args.train_tokens), open_tokens(args.val_tokens)
    cfg = LMConfig(args.vocab_size, args.context_length, args.d_model, args.n_layers, args.n_heads, args.d_ff,
                   args.rope_theta, tie_embeddings=args.tie_embeddings)
    model = TinyLM(cfg).to(device)
    n_params = model.num_params()
    print(f"{n_params:,} parameters | train {len(train_tokens):,} tokens | val {len(val_tokens):,} tokens | {device} {args.precision}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    optimizer = make_optimizer(model, args.lr, args.weight_decay, tuple(args.betas))
    warmup = round(args.warmup_frac * args.steps)
    scheduler = make_scheduler(optimizer, args.lr, args.lr * args.final_lr_frac, warmup, args.steps - 1)
    scaler = make_grad_scaler(device.type, args.precision)

    step, seconds_before = 0, 0.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, rng, device)
        step, seconds_before = ckpt["step"], ckpt["extra"].get("seconds", 0.0)
        print(f"resumed at step {step}")
    log = CsvLog(os.path.join(args.out, "log.csv"), step if args.resume else None)

    run_model = torch.compile(model) if args.compile else model
    val_batches = fixed_batches(val_tokens, args.eval_batches, args.batch_size, args.context_length, device, args.eval_seed)
    one_batch = (sample_batch(train_tokens, args.batch_size, args.context_length, device, np.random.default_rng(args.seed))
                 if args.overfit_one_batch else None)
    tokens_per_step = args.batch_size * args.context_length
    t0 = time.perf_counter()

    def seconds() -> float:
        return seconds_before + time.perf_counter() - t0

    def checkpoint(at: int) -> None:
        save_checkpoint(os.path.join(args.out, "last.pt"), model, optimizer, scheduler, scaler, at, rng,
                        extra={"seconds": seconds()})

    val_loss = None
    if step == 0:
        val_loss = evaluate(run_model, val_batches, args.precision)
        log.write(step=0, tokens=0, lr=0.0, val_loss=f"{val_loss:.5f}", seconds=0.0)
        print(f"step     0 | val {val_loss:.4f}")

    end = min(args.steps, args.stop_after or args.steps)
    while step < end:
        lr = scheduler.get_last_lr()[0]
        x, y = one_batch if one_batch is not None else sample_batch(train_tokens, args.batch_size, args.context_length, device, rng)
        out = train_step(run_model, x, y, optimizer, scheduler, scaler, args.precision, args.clip)
        step += 1
        row = dict(step=step, tokens=step * tokens_per_step, lr=f"{lr:.6e}", train_loss=f"{out['loss']:.5f}", val_loss="",
                   grad_norm=f"{out['grad_norm']:.5f}", loss_scale=out["scale"], skipped=int(out["skipped"]),
                   seconds=f"{seconds():.2f}")
        if not math.isfinite(out["loss"]):
            log.write(**row)
            print(f"step {step}: loss became {out['loss']}, stopping")
            break
        evaluated = step % args.eval_interval == 0 or step == args.steps
        if evaluated:
            val_loss = evaluate(run_model, val_batches, args.precision)
            row["val_loss"] = f"{val_loss:.5f}"
        log.write(**row)
        if evaluated or step == 1 or step % args.print_interval == 0:
            extra = f" | val {val_loss:.4f}" if evaluated else ""
            print(f"step {step:5d} | loss {out['loss']:.4f}{extra} | lr {lr:.2e} | grad {out['grad_norm']:.3f} | {seconds():.0f}s", flush=True)
        if step % args.save_interval == 0 and step < end:
            checkpoint(step)

    checkpoint(step)
    log.close()
    if step < args.steps:
        return None
    torch.save(unwrap(model).state_dict(), os.path.join(args.out, "model.pt"))
    summary = {
        "steps": step,
        "val_loss": val_loss,
        "val_perplexity": math.exp(val_loss) if val_loss is not None else None,
        "seconds": round(seconds(), 1),
        "tokens": step * tokens_per_step,
        "parameters": n_params,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
