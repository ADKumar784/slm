import torch

from tinylm.model import LMConfig, RMSNorm, TinyLM, apply_rope, reference_attention, rope_tables
from tinylm.sampling import generate_ids, nucleus_filter, pick_next

SMALL = LMConfig(vocab_size=97, context_length=32, d_model=48, n_layers=2, n_heads=4, d_ff=128)


def make(cfg=SMALL, seed=0):
    torch.manual_seed(seed)
    return TinyLM(cfg).eval()


def test_parameter_count_of_default_config():
    # embedding + head + 4 x (attention + SwiGLU + 2 norms) + final norm
    cfg = LMConfig()
    d, f, v, L = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.n_layers
    expected = 2 * v * d + L * (4 * d * d + 3 * d * f + 2 * d) + d
    assert TinyLM(cfg).num_params() == expected  # about 22.7M


def test_tied_embeddings_share_weight():
    m = TinyLM(LMConfig(**{**SMALL.to_dict(), "tie_embeddings": True}))
    assert m.head.weight is m.embed.weight


def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 16) * 7
    y = RMSNorm(16)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


def test_rope_keeps_norm_and_is_relative():
    cos, sin = rope_tables(8, 64, 10_000.0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    rq = apply_rope(q.expand(1, 1, 64, 8), cos, sin)
    rk = apply_rope(k.expand(1, 1, 64, 8), cos, sin)
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1).expand(1, 1, 64), atol=1e-5)
    # score depends only on the distance between positions
    s1 = (rq[..., 10, :] * rk[..., 7, :]).sum()
    s2 = (rq[..., 40, :] * rk[..., 37, :]).sum()
    assert torch.allclose(s1, s2, atol=1e-4)
    # position 0 is not rotated
    assert torch.allclose(rq[..., 0, :], q[..., 0, :], atol=1e-6)


def test_sdpa_matches_reference_attention():
    q, k, v = (torch.randn(2, 3, 10, 8) for _ in range(3))
    expected = reference_attention(q, k, v)
    got = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(expected, got, atol=1e-5)


def test_model_is_causal():
    m = make()
    a = torch.randint(0, SMALL.vocab_size, (1, 20))
    b = a.clone()
    b[0, 12:] = torch.randint(0, SMALL.vocab_size, (8,))
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[:, :12], lb[:, :12], atol=1e-5)
    assert not torch.allclose(la[:, 12:], lb[:, 12:])


def test_kv_cache_matches_full_forward():
    m = make()
    ids = torch.randint(0, SMALL.vocab_size, (2, 24))
    with torch.no_grad():
        full = m(ids)
        cache = m.new_cache()
        parts = [m(ids[:, :10], cache=cache)]           # prefill
        parts += [m(ids[:, t : t + 1], cache=cache) for t in range(10, 18)]  # one at a time
        parts.append(m(ids[:, 18:], cache=cache))       # several new tokens at once
    assert len(cache) == 24
    assert torch.allclose(full, torch.cat(parts, dim=1), atol=1e-4)


def test_too_long_input_raises():
    m = make()
    try:
        m(torch.zeros(1, SMALL.context_length + 1, dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_nucleus_filter():
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    assert torch.allclose(nucleus_filter(p, 0.7), torch.tensor([0.625, 0.375, 0.0, 0.0]))
    assert torch.allclose(nucleus_filter(p, 0.1), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(nucleus_filter(p, 1.0), p)


def test_greedy_and_top_k():
    logits = torch.tensor([0.1, 3.0, 2.9, -1.0])
    assert pick_next(logits, temperature=0) == 1
    g = torch.Generator().manual_seed(0)
    picks = {pick_next(logits, temperature=1.0, top_k=2, generator=g) for _ in range(200)}
    assert picks <= {1, 2}


def test_generation_cache_equals_no_cache_and_is_seeded():
    m = make()
    prompt = [5, 6, 7]

    def run(use_cache, seed):
        g = torch.Generator().manual_seed(seed)
        return generate_ids(m, prompt, 20, temperature=1.0, generator=g, use_cache=use_cache)

    assert run(True, 3) == run(False, 3)
    assert run(True, 3) == run(True, 3)
    assert len(run(True, 3)) == 20


def test_generation_past_context_length_and_stop_token():
    m = make()
    out = generate_ids(m, [1, 2], 3 * SMALL.context_length, temperature=0)
    assert len(out) == 3 * SMALL.context_length
    first = generate_ids(m, [1, 2], 1, temperature=0)[0]
    assert generate_ids(m, [1, 2], 10, temperature=0, stop_id=first) == []
