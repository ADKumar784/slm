"""Byte-level BPE training.

    vocab, merges = train_bpe("stories.txt", vocab_size=10_000, special_tokens=["<|endoftext|>"])

Two stages:
  * count_file_pretokens  - split the text on special tokens, apply the GPT-2 pre-tokenisation
                            regex and count each pre-token (parallel over file chunks).
  * learn_merges          - repeatedly merge the most frequent adjacent pair. A lazy max-heap
                            finds the best pair, and an inverted index (pair -> words) means only
                            words containing that pair are touched after a merge.

Tie-break rule: among pairs with equal frequency the lexicographically greatest pair wins.
"""
from __future__ import annotations

import heapq
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import regex

GPT2_SPLIT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SPLIT_RE = regex.compile(GPT2_SPLIT)

Pair = tuple[bytes, bytes]


# --------------------------------------------------------------------------- pre-tokenisation
def special_token_pattern(special_tokens: list[str], capture: bool = False) -> regex.Pattern | None:
    """Regex matching any special token, longest first so overlapping tokens resolve to the longer one."""
    if not special_tokens:
        return None
    body = "|".join(regex.escape(t) for t in sorted(special_tokens, key=len, reverse=True))
    return regex.compile(f"({body})" if capture else body)


def count_pretokens(text: str, special_tokens: list[str]) -> Counter[str]:
    pattern = special_token_pattern(special_tokens)
    pieces = pattern.split(text) if pattern else [text]
    counts: Counter[str] = Counter()
    for piece in pieces:
        counts.update(SPLIT_RE.findall(piece))
    return counts


def chunk_offsets(path: str, n_chunks: int, delimiter: bytes, limit: int | None = None) -> list[int]:
    """Byte offsets splitting a file into about n_chunks pieces. Every interior offset sits at
    the start of `delimiter`, so no document is split between two chunks.
    `limit` stops reading after roughly that many bytes (rounded up to the next delimiter)."""
    size = os.path.getsize(path)

    def next_delimiter(f, start: int, stop: int) -> int:
        window = 1 << 20
        pos = start
        while pos < stop:
            f.seek(pos)
            data = f.read(window + len(delimiter))
            if not data:
                break
            hit = data.find(delimiter)
            if hit != -1:
                return min(pos + hit, stop)
            pos += window
        return stop

    with open(path, "rb") as f:
        end = size if limit is None or limit >= size else next_delimiter(f, limit, size)
        offsets = [0]
        for k in range(1, n_chunks):
            cut = next_delimiter(f, end * k // n_chunks, end)
            if offsets[-1] < cut < end:
                offsets.append(cut)
        offsets.append(end)
    return offsets


def _count_slice(job: tuple[str, int, int, list[str]]) -> Counter[str]:
    path, start, stop, special_tokens = job
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(stop - start).decode("utf-8", errors="ignore")
    return count_pretokens(text, special_tokens)


def count_file_pretokens(
    path: str, special_tokens: list[str], workers: int = 1, limit: int | None = None
) -> Counter[str]:
    delimiter = (special_tokens[0] if special_tokens else "\n").encode("utf-8")
    offsets = chunk_offsets(path, max(1, workers) * 4, delimiter, limit)
    jobs = [(path, a, b, special_tokens) for a, b in zip(offsets, offsets[1:])]
    total: Counter[str] = Counter()
    if workers <= 1:
        for job in jobs:
            total.update(_count_slice(job))
    else:
        with ProcessPoolExecutor(workers) as pool:
            for part in pool.map(_count_slice, jobs):
                total.update(part)
    return total


# --------------------------------------------------------------------------- merging
class _HeapItem:
    """Heap entry ordered so that heapq (a min-heap) pops the highest count first,
    and among equal counts the lexicographically greatest pair."""

    __slots__ = ("count", "pair")

    def __init__(self, count: int, pair: Pair):
        self.count, self.pair = count, pair

    def __lt__(self, other: "_HeapItem") -> bool:
        return (self.count, self.pair) > (other.count, other.pair)


def _apply_merge(symbols: tuple[bytes, ...], pair: Pair, joined: bytes) -> tuple[bytes, ...]:
    out: list[bytes] = []
    i = 0
    left, right = pair
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
            out.append(joined)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def learn_merges(word_freqs: dict[tuple[bytes, ...], int], n_merges: int) -> list[Pair]:
    words = list(word_freqs)
    freqs = [word_freqs[w] for w in words]
    pair_freq: Counter[Pair] = Counter()
    where: defaultdict[Pair, set[int]] = defaultdict(set)
    for idx, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_freq[pair] += freqs[idx]
            where[pair].add(idx)

    heap = [_HeapItem(c, p) for p, c in pair_freq.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while len(merges) < n_merges and heap:
        item = heapq.heappop(heap)
        if pair_freq.get(item.pair, 0) != item.count or item.count <= 0:
            continue  # stale entry, a newer one with the right count is in the heap
        best = item.pair
        merges.append(best)
        joined = best[0] + best[1]
        touched: set[Pair] = set()
        for idx in where.pop(best, ()):
            old, f = words[idx], freqs[idx]
            new = _apply_merge(old, best, joined)
            for pair in zip(old, old[1:]):
                pair_freq[pair] -= f
                touched.add(pair)
            for pair in zip(new, new[1:]):
                pair_freq[pair] += f
                touched.add(pair)
            for pair in set(zip(old, old[1:])) - set(zip(new, new[1:])):
                if pair in where:
                    where[pair].discard(idx)
            for pair in zip(new, new[1:]):
                where[pair].add(idx)
            words[idx] = new
        pair_freq.pop(best, None)
        for pair in touched:
            c = pair_freq.get(pair, 0)
            if c > 0:
                heapq.heappush(heap, _HeapItem(c, pair))
            else:
                pair_freq.pop(pair, None)
    return merges


# --------------------------------------------------------------------------- public API
def bpe_from_counts(
    pretoken_counts: Counter[str], vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[Pair]]:
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    n_merges = vocab_size - len(vocab)
    if n_merges < 0:
        raise ValueError(f"vocab_size must be at least {len(vocab)}")

    word_freqs: dict[tuple[bytes, ...], int] = defaultdict(int)
    for pretoken, count in pretoken_counts.items():
        word_freqs[tuple(bytes([b]) for b in pretoken.encode("utf-8"))] += count

    merges = learn_merges(dict(word_freqs), n_merges)
    for left, right in merges:
        vocab[len(vocab)] = left + right
    return vocab, merges


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    workers: int = 1,
    limit: int | None = None,
) -> tuple[dict[int, bytes], list[Pair]]:
    """Returns (vocab: id -> token bytes, merges in the order they were learned)."""
    counts = count_file_pretokens(input_path, special_tokens, workers=workers, limit=limit)
    return bpe_from_counts(counts, vocab_size, special_tokens)
