"""Plot train / validation loss (and learning rate) for one or more runs.

  python scripts/plot_runs.py runs/main runs/lr_sweep/lr_0.001 --out report/loss.png
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read(run_dir):
    with open(os.path.join(run_dir, "log.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    train = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    val = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    lr = [(int(r["step"]), float(r["lr"])) for r in rows if r["train_loss"]]
    return train, val, lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="report/loss.png")
    args = ap.parse_args()

    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[3, 1])
    for run in args.runs:
        train, val, lr = read(run)
        name = os.path.basename(os.path.normpath(run))
        line, = ax_loss.plot(*zip(*train), alpha=0.35, linewidth=1)
        if val:
            ax_loss.plot(*zip(*val), color=line.get_color(), marker="o", markersize=3, label=f"{name} (val)")
        ax_lr.plot(*zip(*lr), color=line.get_color())
    ax_loss.set_ylabel("loss")
    ax_loss.set_yscale("log")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("step")
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
