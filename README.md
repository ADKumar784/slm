# tinytales-lm

A ~22.7M-parameter GPT-style language model trained on TinyStories. Everything is built
from basic PyTorch: a byte-level BPE tokenizer, a Transformer (RoPE, RMSNorm, SwiGLU, causal
attention), a training loop with fp16 mixed precision and exact resume, and a sampler with a
KV cache.

## Quick start: generate a story

```bash
pip install -r requirements.txt
python generate.py --model-dir release --prompt "Once upon a time" --temperature 0.8 --top-p 0.9 --seed 42
```

`release/` needs `config.json`, `model.pt` and `tokenizer.json` (see "Train it" below).

## Train it

The easiest way is **Kaggle**: open [notebooks/kaggle.ipynb](notebooks/kaggle.ipynb), pick the
*GPU T4 x2* accelerator, turn on Internet and run all cells. Or by hand:

```bash
pip install -r requirements-dev.txt
python -m pytest -q

python scripts/train_tokenizer.py --input data/TinyStoriesV2-GPT4-train.txt --out artifacts/tokenizer --limit-bytes 500000000
python scripts/encode_dataset.py --tokenizer artifacts/tokenizer/tokenizer.json --input data/TinyStoriesV2-GPT4-valid.txt --output data/valid.npy
python scripts/encode_dataset.py --tokenizer artifacts/tokenizer/tokenizer.json --input data/TinyStoriesV2-GPT4-train.txt --output data/train.npy --limit-bytes 400000000

python train.py --out runs/one_batch --steps 300 --lr 1e-3 --overfit-one-batch   # sanity check
python scripts/lr_sweep.py --lrs 1e-3 3e-3 1e-2 --steps 300                        # optional
python train.py --config configs/main.json                                        # main run
python train.py --config configs/main.json --resume runs/main/last.pt             # after an interruption

python scripts/plot_runs.py runs/main --out report/loss.png
python scripts/make_release.py --run runs/main --tokenizer artifacts/tokenizer/tokenizer.json
```

Data: `TinyStoriesV2-GPT4-train.txt` / `-valid.txt` from
https://huggingface.co/datasets/roneneldan/TinyStories, placed in `data/`.

## Layout

```
tinylm/
  bpe.py        BPE training: parallel pre-token counting, heap-based merging
  tokenizer.py  Tokenizer: encode, encode_stream (bounded memory), decode, tokenizer.json
  model.py      LMConfig, RMSNorm, RoPE, attention with KV cache, SwiGLU, TinyLM
  sampling.py   temperature / top-k / top-p sampling, cached generation
  data.py       memory-mapped token files, random and fixed batches
  training.py   loss, AdamW groups, warm-up + cosine schedule, fp16 step, eval, checkpoints
train.py        training CLI (JSON config, CSV log, resume, one-batch sanity mode)
generate.py     story generation CLI
scripts/        tokenizer training, dataset encoding, LR sweep, plots, release packaging
tests/          pytest suite (runs on CPU in about a minute)
notebooks/      kaggle.ipynb
configs/        main.json
```

## Model

| setting | value |
|---|---|
| vocab | 10,000 (byte-level BPE + `<\|endoftext\|>`) |
| context | 256 tokens |
| layers / d_model / heads | 4 / 512 / 16 |
| feed-forward | SwiGLU, 1344 hidden |
| positions | RoPE (theta 10,000) |
| parameters | ~22.7M (untied embeddings; `--tie-embeddings` gives ~17.6M) |

Training: AdamW (betas 0.9/0.95, weight decay 0.1 on matrices only), linear warm-up for 5% of
steps, cosine decay to 10% of the peak, gradient clipping at 1.0, fp16 autocast with a
`GradScaler` (gradients are unscaled before clipping). Validation uses the same fixed batches
at every evaluation so curves are comparable.

## Results

_Fill in after your run: final validation loss / perplexity, training time, GPU, sample stories._
