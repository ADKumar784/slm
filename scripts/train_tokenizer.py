"""Train the BPE tokenizer and save tokenizer.json (+ stats.json).

  python scripts/train_tokenizer.py --input data/TinyStoriesV2-GPT4-train.txt --out artifacts/tokenizer --workers 8
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinylm.bpe import bpe_from_counts, count_file_pretokens  # noqa: E402
from tinylm.tokenizer import EOT, Tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--vocab-size", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit-bytes", type=int, help="train on roughly the first N bytes only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.perf_counter()
    counts = count_file_pretokens(args.input, [EOT], workers=args.workers, limit=args.limit_bytes)
    t1 = time.perf_counter()
    print(f"counted {len(counts):,} distinct pre-tokens in {t1 - t0:.1f}s", flush=True)
    vocab, merges = bpe_from_counts(counts, args.vocab_size, [EOT])
    t2 = time.perf_counter()
    print(f"learned {len(merges):,} merges in {t2 - t1:.1f}s", flush=True)

    Tokenizer(vocab, merges, [EOT]).save(os.path.join(args.out, "tokenizer.json"))
    by_length = sorted(vocab.values(), key=len, reverse=True)
    stats = {
        "input": args.input,
        "limit_bytes": args.limit_bytes,
        "vocab_size": len(vocab),
        "merges": len(merges),
        "distinct_pretokens": len(counts),
        "pretokenize_seconds": round(t1 - t0, 2),
        "merge_seconds": round(t2 - t1, 2),
        "longest_tokens": [t.decode("utf-8", errors="replace") for t in by_length[:10]],
        "first_merges": [(a + b).decode("utf-8", errors="replace") for a, b in merges[:20]],
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
