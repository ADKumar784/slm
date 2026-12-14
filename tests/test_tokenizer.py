import random
from collections import Counter

import pytest

from tinylm.bpe import bpe_from_counts, chunk_offsets, count_pretokens, learn_merges, train_bpe
from tinylm.tokenizer import EOT, Tokenizer

TEXT = (
    "Once upon a time there was a little cat. The cat liked to play. "
    "One day the cat saw a big dog! It's a dog, they'll say.\n\n"
    "Lily and Tom went to the park. They played and played until the sun went down. "
    "Héllo wörld 123 4567 — emoji 🙂 too.\n"
)


def slow_bpe(word_freqs, n_merges):
    """Obviously-correct reference: recount every pair from scratch on every merge."""
    words = dict(word_freqs)
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += f
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        new_words = Counter()
        for w, f in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(w[i] + w[i + 1])
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_words[tuple(out)] += f
        words = new_words
    return merges


def as_words(counts):
    out = Counter()
    for tok, c in counts.items():
        out[tuple(bytes([b]) for b in tok.encode())] += c
    return dict(out)


def test_fast_merges_match_slow_reference():
    counts = count_pretokens(TEXT * 3, [])
    words = as_words(counts)
    assert learn_merges(words, 150) == slow_bpe(words, 150)


def test_fast_merges_match_on_random_text():
    rng = random.Random(0)
    text = " ".join("".join(rng.choice("abcab ") for _ in range(rng.randint(1, 9))) for _ in range(400))
    words = as_words(count_pretokens(text, []))
    assert learn_merges(words, 60) == slow_bpe(words, 60)


def test_tie_break_prefers_lexicographically_greater_pair():
    # ("a","b") and ("c","d") both appear twice; ("c","d") is greater
    words = {(b"a", b"b"): 2, (b"c", b"d"): 2}
    assert learn_merges(words, 1) == [(b"c", b"d")]


def test_special_tokens_are_not_counted_or_merged_across():
    counts = count_pretokens(f"hello{EOT}world", [EOT])
    assert "hello" in counts and "world" in counts
    assert not any("<|" in t for t in counts)


def test_vocab_layout():
    vocab, merges = bpe_from_counts(count_pretokens(TEXT, []), 300, [EOT])
    assert len(vocab) == 300
    assert vocab[256] == EOT.encode()
    assert all(vocab[i] == bytes([i]) for i in range(256))
    assert len(merges) == 300 - 257


@pytest.fixture
def corpus(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_text((TEXT + EOT) * 20, encoding="utf-8")
    return p


def test_parallel_and_serial_training_agree(corpus):
    serial = train_bpe(str(corpus), 400, [EOT], workers=1)
    parallel = train_bpe(str(corpus), 400, [EOT], workers=2)
    assert serial == parallel


def test_chunk_offsets_land_on_delimiter(corpus):
    data = corpus.read_bytes()
    offsets = chunk_offsets(str(corpus), 7, EOT.encode())
    assert offsets[0] == 0 and offsets[-1] == len(data)
    assert offsets == sorted(set(offsets))
    for o in offsets[1:-1]:
        assert data[o:].startswith(EOT.encode())


@pytest.fixture
def tok(corpus):
    vocab, merges = train_bpe(str(corpus), 500, [EOT])
    return Tokenizer(vocab, merges, [EOT])


@pytest.mark.parametrize("text", ["", "a", TEXT, f"{EOT}", f"one{EOT}two{EOT}{EOT}", "  spaces   and\n\n\nnewlines  ", "🙂🙂 ünïcödé"])
def test_roundtrip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_special_token_is_one_id(tok):
    ids = tok.encode(f"cat{EOT}dog")
    assert ids.count(tok.special_ids[EOT]) == 1


def test_overlapping_special_tokens_prefer_longer(corpus):
    vocab, merges = train_bpe(str(corpus), 300, [EOT])
    t = Tokenizer(vocab, merges, [EOT, EOT + EOT])
    ids = t.encode(f"a{EOT}{EOT}b")
    assert t.special_ids[EOT + EOT] in ids and t.special_ids[EOT] not in ids


def test_encode_stream_equals_encode(tok):
    text = (TEXT + EOT + "  trailing   ") * 30
    rng = random.Random(1)
    pieces, i = [], 0
    while i < len(text):  # random cut points, including inside special tokens and whitespace
        j = i + rng.randint(1, 40)
        pieces.append(text[i:j])
        i = j
    assert list(tok.encode_stream(pieces, flush_chars=64)) == tok.encode(text)


def test_save_and_load(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    again = Tokenizer.load(str(path))
    assert again.vocab == tok.vocab and again.merges == tok.merges
    assert again.encode(TEXT + EOT) == tok.encode(TEXT + EOT)
