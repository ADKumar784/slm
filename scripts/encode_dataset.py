"""Encode a text file into a uint16 .npy array of token ids, in parallel.

  python scripts/encode_dataset.py --tokenizer artifacts/tokenizer/tokenizer.json \
      --input data/TinyStoriesV2-GPT4-valid.txt --output data/valid.npy
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinylm.bpe import chunk_offsets  # noqa: E402
from tinylm.tokenizer import EOT, Tokenizer  # noqa: E402

_tokenizer = None


def _setup(path: str) -> None:
    global _tokenizer
    _tokenizer = Tokenizer.load(path)


def _encode(job: tuple[str, int, int]) -> np.ndarray:
    path, start, stop = job
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(stop - start).decode("utf-8")
    ids = np.asarray(_tokenizer.encode(text), dtype=np.int64)
    if ids.size and ids.max() >= 2**16:
        raise ValueError("token id does not fit in uint16")
    return ids.astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="path to tokenizer.json")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit-bytes", type=int, help="encode roughly the first N bytes only (cut at a document end)")
    args = ap.parse_args()

    offsets = chunk_offsets(args.input, max(1, args.workers) * 8, EOT.encode(), args.limit_bytes)
    jobs = [(args.input, a, b) for a, b in zip(offsets, offsets[1:])]
    t0 = time.perf_counter()
    if args.workers <= 1:
        _setup(args.tokenizer)
        parts = [_encode(j) for j in jobs]
    else:
        with ProcessPoolExecutor(args.workers, initializer=_setup, initargs=(args.tokenizer,)) as pool:
            parts = list(pool.map(_encode, jobs))  # map keeps the file order
    ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    seconds = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.save(args.output, ids)
    n_bytes = offsets[-1]
    stats = {
        "input": args.input,
        "tokens": int(ids.size),
        "bytes": n_bytes,
        "bytes_per_token": round(n_bytes / max(1, ids.size), 3),
        "seconds": round(seconds, 1),
        "MB_per_second": round(n_bytes / max(seconds, 1e-9) / 1e6, 2),
    }
    with open(args.output + ".json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
