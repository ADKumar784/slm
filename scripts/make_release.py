"""Copy a finished run plus its tokenizer into release/ (what generate.py loads).

  python scripts/make_release.py --run runs/main --tokenizer artifacts/tokenizer/tokenizer.json
"""
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="release")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in ("model.pt", "config.json"):
        shutil.copy2(os.path.join(args.run, name), os.path.join(args.out, name))
    shutil.copy2(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    print("release written to", args.out)


if __name__ == "__main__":
    main()
