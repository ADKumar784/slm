import csv
import math

import numpy as np
import pytest
import torch

import train as train_script
from tinylm.data import fixed_batches, make_batch, sample_batch
from tinylm.model import LMConfig, TinyLM
from tinylm.training import cosine_lr, make_optimizer, make_scheduler, next_token_loss


def test_batches_are_shifted_by_one():
    tokens = np.arange(100, dtype=np.uint16)
    x, y = make_batch(tokens, [0, 50], 8, "cpu")
    assert x.dtype == torch.long
    assert torch.equal(y, x + 1)
    assert x[1, 0] == 50


def test_random_batches_stay_in_range():
    tokens = np.arange(20, dtype=np.uint16)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x, y = sample_batch(tokens, 4, 10, "cpu", rng)
        assert y.max() <= 19


def test_fixed_batches_repeat():
    tokens = np.arange(1000, dtype=np.uint16)
    a = fixed_batches(tokens, 3, 2, 16, "cpu", seed=7)
    b = fixed_batches(tokens, 3, 2, 16, "cpu", seed=7)
    assert all(torch.equal(xa, xb) for (xa, _), (xb, _) in zip(a, b))


def test_loss_of_uniform_logits_is_log_vocab():
    logits = torch.zeros(2, 5, 50)
    targets = torch.randint(0, 50, (2, 5))
    assert math.isclose(next_token_loss(logits, targets).item(), math.log(50), rel_tol=1e-6)


def test_cosine_schedule_shape():
    peak, floor, warm, total = 1.0, 0.1, 10, 110
    assert cosine_lr(0, peak, floor, warm, total) == 0.0
    assert cosine_lr(5, peak, floor, warm, total) == pytest.approx(0.5)
    assert cosine_lr(10, peak, floor, warm, total) == pytest.approx(peak)
    assert cosine_lr(60, peak, floor, warm, total) == pytest.approx((peak + floor) / 2)
    assert cosine_lr(110, peak, floor, warm, total) == pytest.approx(floor)
    assert cosine_lr(500, peak, floor, warm, total) == pytest.approx(floor)


def test_scheduler_drives_optimizer():
    model = TinyLM(LMConfig(vocab_size=11, context_length=8, d_model=16, n_layers=1, n_heads=2, d_ff=32))
    opt = make_optimizer(model, lr=2.0)
    sched = make_scheduler(opt, 2.0, 0.2, 4, 20)
    lrs = []
    for _ in range(25):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == 0.0 and lrs[4] == pytest.approx(2.0) and lrs[24] == pytest.approx(0.2)


def test_norm_weights_not_decayed():
    model = TinyLM(LMConfig(vocab_size=11, context_length=8, d_model=16, n_layers=1, n_heads=2, d_ff=32))
    decay, no_decay = make_optimizer(model, 1e-3, weight_decay=0.1).param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim == 1 for p in no_decay["params"]) and all(p.ndim == 2 for p in decay["params"])


# --------------------------------------------------------------------------- end to end (CPU)
TINY = ["--vocab-size", "64", "--context-length", "16", "--d-model", "32", "--n-layers", "2", "--n-heads", "4",
        "--d-ff", "64", "--batch-size", "8", "--eval-batches", "2", "--eval-interval", "10", "--device", "cpu",
        "--precision", "fp32", "--print-interval", "1000"]


@pytest.fixture
def token_files(tmp_path):
    rng = np.random.default_rng(0)
    pattern = np.tile(np.arange(64, dtype=np.uint16), 200)  # learnable: next token = current + 1
    noise = rng.integers(0, 64, 2000).astype(np.uint16)
    np.save(tmp_path / "train.npy", np.concatenate([pattern, noise]))
    np.save(tmp_path / "valid.npy", pattern[:3000])
    return ["--train-tokens", str(tmp_path / "train.npy"), "--val-tokens", str(tmp_path / "valid.npy")]


def read_log(run_dir):
    with open(run_dir / "log.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_overfits_one_batch(tmp_path, token_files):
    s = train_script.main([*TINY, *token_files, "--out", str(tmp_path / "one"), "--steps", "150", "--lr", "1e-2",
                           "--overfit-one-batch"])
    rows = read_log(tmp_path / "one")
    assert float(rows[-1]["train_loss"]) < 0.2 * float(rows[1]["train_loss"])
    assert s["steps"] == 150 and (tmp_path / "one" / "model.pt").exists()


def test_resume_reproduces_uninterrupted_run(tmp_path, token_files):
    common = [*TINY, *token_files, "--steps", "40", "--lr", "3e-3"]
    full = train_script.main([*common, "--out", str(tmp_path / "full")])
    assert train_script.main([*common, "--out", str(tmp_path / "split"), "--stop-after", "20"]) is None
    split = train_script.main([*common, "--out", str(tmp_path / "split"), "--resume", str(tmp_path / "split" / "last.pt")])
    assert split["val_loss"] == pytest.approx(full["val_loss"], abs=1e-6)
    a, b = read_log(tmp_path / "full"), read_log(tmp_path / "split")
    assert [r["train_loss"] for r in a] == [r["train_loss"] for r in b]
    wa = torch.load(tmp_path / "full" / "model.pt")
    wb = torch.load(tmp_path / "split" / "model.pt")
    assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)


def test_config_file_and_cli_override(tmp_path, token_files):
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"steps": 5, "lr": 0.5, "d-model": 32}')
    args = train_script.get_args(["--config", str(cfg), "--lr", "0.001"])
    assert args.steps == 5 and args.lr == 0.001 and args.d_model == 32
