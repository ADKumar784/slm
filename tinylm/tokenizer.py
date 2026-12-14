"""Byte-level BPE tokenizer: encode, encode_stream, decode, save and load.

Everything is stored in one tokenizer.json:
    {"special_tokens": [...], "vocab": {"<id>": "<hex bytes>"}, "merges": [["<hex>", "<hex>"], ...]}
Hex is used because tokens can contain spaces or partial UTF-8 sequences.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from functools import lru_cache

from .bpe import SPLIT_RE, Pair, special_token_pattern

EOT = "<|endoftext|>"


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[Pair], special_tokens: list[str] | None = None):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens or [])
        self.id_of = {tok: i for i, tok in self.vocab.items()}
        for tok in self.special_tokens:  # special tokens missing from the vocab get new ids at the end
            b = tok.encode("utf-8")
            if b not in self.id_of:
                new_id = max(self.vocab, default=-1) + 1
                self.vocab[new_id] = b
                self.id_of[b] = new_id
        self.special_ids = {tok: self.id_of[tok.encode("utf-8")] for tok in self.special_tokens}
        self.rank = {pair: r for r, pair in enumerate(self.merges)}
        self._special_re = special_token_pattern(self.special_tokens, capture=True)
        self._longest_special = max((len(t) for t in self.special_tokens), default=0)
        self._bpe = lru_cache(maxsize=500_000)(self._bpe_uncached)

    # ----------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        data = {
            "special_tokens": self.special_tokens,
            "vocab": {str(i): t.hex() for i, t in sorted(self.vocab.items())},
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        vocab = {int(i): bytes.fromhex(h) for i, h in data["vocab"].items()}
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
        return cls(vocab, merges, data.get("special_tokens", []))

    def __len__(self) -> int:
        return len(self.vocab)

    # ----------------------------------------------------------------- encoding
    def _bpe_uncached(self, pretoken: str) -> tuple[int, ...]:
        """Merge the bytes of one pre-token. Repeatedly applying the lowest-ranked (earliest
        learned) available merge gives the same result as replaying the merge list in order."""
        symbols = [bytes([b]) for b in pretoken.encode("utf-8")]
        while len(symbols) > 1:
            ranked = [(self.rank.get(p, -1), i) for i, p in enumerate(zip(symbols, symbols[1:]))]
            ranked = [(r, i) for r, i in ranked if r >= 0]
            if not ranked:
                break
            best_rank = min(r for r, _ in ranked)
            left, right = self.merges[best_rank]
            merged: list[bytes] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    merged.append(left + right)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return tuple(self.id_of[s] for s in symbols)

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for pretoken in SPLIT_RE.findall(text):
            out.extend(self._bpe(pretoken))
        return out

    def encode(self, text: str) -> list[int]:
        if self._special_re is None:
            return self._encode_plain(text)
        out: list[int] = []
        # with a capturing group, split() puts the special tokens at odd indices
        for i, piece in enumerate(self._special_re.split(text)):
            if i % 2:
                out.append(self.special_ids[piece])
            elif piece:
                out.extend(self._encode_plain(piece))
        return out

    def encode_stream(self, chunks: Iterable[str], flush_chars: int = 1 << 16) -> Iterator[int]:
        """Encode an iterable of strings (for example an open file) with bounded memory.
        Gives exactly the same ids as encode("".join(chunks))."""
        pending = ""
        for chunk in chunks:
            pending += chunk
            # 1. text up to the last complete special token can be encoded right away
            if self._special_re is not None:
                last = None
                for m in self._special_re.finditer(pending):
                    last = m
                if last is not None:
                    yield from self.encode(pending[: last.end()])
                    pending = pending[last.end():]
            # 2. otherwise, once enough text has piled up, encode all but the last two
            #    pre-tokens (they may still change when more text arrives) and keep back
            #    anything that might be the start of a special token
            if len(pending) >= flush_chars:
                limit = len(pending) - max(self._longest_special - 1, 0)
                ends = [m.end() for m in SPLIT_RE.finditer(pending)]
                safe = [e for e in ends[:-2] if e <= limit]
                if safe:
                    cut = safe[-1]
                    yield from self._encode_plain(pending[:cut])
                    pending = pending[cut:]
        if pending:
            yield from self.encode(pending)

    # ----------------------------------------------------------------- decoding
    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
