"""Short training runs at several peak learning rates; prints and saves the final losses.

  python scripts/lr_sweep.py --lrs 3e-4 1e-3 3e-3 1e-2 --steps 300 -- --batch-size 32
Anything after "--" is passed straight to train.py.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="runs/lr_sweep")
    args = ap.parse_args(argv)

    results = {}
    for lr in args.lrs:
        run_dir = os.path.join(args.out, f"lr_{lr:g}")
        cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--out", run_dir, "--steps", str(args.steps),
               "--lr", str(lr), "--eval-interval", "50", "--print-interval", "50", "--save-interval", str(10**9),
               *passthrough]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        with open(os.path.join(run_dir, "log.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        val = [float(r["val_loss"]) for r in rows if r["val_loss"]]
        results[f"{lr:g}"] = {
            "steps_done": int(rows[-1]["step"]),
            "final_val_loss": val[-1] if val else None,
            "best_val_loss": min(val) if val else None,
        }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
