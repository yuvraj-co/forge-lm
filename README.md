# forge-lm

A **decoder-only GPT Transformer language model** implemented from scratch in **pure Python** — zero ML frameworks, zero external dependencies.

Built to make every layer of a modern LLM inspectable: reverse-mode autodiff, Byte Pair Encoding (BPE) tokenization, RMSNorm pre-norm residual blocks, causal multi-head self-attention with KV caching, SiLU feed-forward layers, AdamW optimization, and autoregressive top-k / top-p sampling.

## Architecture

```text
Input token IDs
   │
   ▼
Token + Positional Embeddings ──► RMSNorm
   │
   ▼  (× n_layer Transformer blocks)
┌───────────────────────────────────────────┐
│  RMSNorm → Causal Multi-Head Attention    │  (with KV cache)
│     + Residual Connection                 │
│  RMSNorm → Linear → SiLU → Linear (MLP)   │
│     + Residual Connection                 │
└───────────────────────────────────────────┘
   │
   ▼
Linear LM Head ──► Logits ──► Cross-Entropy / Top-k & Top-p Sampling
```

## Components

- [`forge_lm/autograd.py`](forge_lm/autograd.py) — Reverse-mode scalar autograd engine (`Value` with `__slots__`), fused `linear`, `rms_norm`, numerically stable `softmax`, and `cross_entropy`.
- [`forge_lm/tokenizer.py`](forge_lm/tokenizer.py) — Pure-Python BPE subword tokenizer with `<pad>`, `<bos>`, `<eos>` tokens and JSON persistence.
- [`forge_lm/model.py`](forge_lm/model.py) — `ForgeConfig` and `ForgeLM` Transformer with KV caching, checkpoint serialization, and temperature/top-k/top-p sampling.
- [`forge_lm/optim.py`](forge_lm/optim.py) — `AdamW` optimizer with decoupled weight decay, global L2 gradient clipping, and cosine warmup LR scheduling.
- [`forge_lm/train.py`](forge_lm/train.py) — Training loop with train/validation split, perplexity tracking, JSON logs (`runs/training_log.json`), and sample generation.
- [`cli.py`](cli.py) — CLI for `train`, `generate`, and `inspect`.
- [`tests/test_forge.py`](tests/test_forge.py) — Unit tests including **finite-difference numerical gradient verification**.

## Quickstart

```bash
# Run unit tests & finite-difference gradient checks
python3 -m unittest discover -s tests -v

# Train a small model from scratch on the included corpus
python3 cli.py train --steps 90 --embd 16 --heads 4 --layers 1 --bpe-merges 24

# Inspect the trained checkpoint and tensor shapes
python3 cli.py inspect --checkpoint checkpoints/forge_mini.json

# Generate completions from a prompt
python3 cli.py generate --prompt "attention" --max-tokens 16 --temperature 0.7 --samples 3
```
