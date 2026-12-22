"""Training pipeline for ForgeLM with train/val evaluation and JSON logging."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from .model import ForgeConfig, ForgeLM
from .optim import AdamW, cosine_warmup_lr
from .tokenizer import BPETokenizer


def load_corpus_lines(path: str | Path) -> List[str]:
    text = Path(path).read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Corpus file {path} contains no non-empty lines")
    return lines


def evaluate_loss(model: ForgeLM, sequences: List[List[int]], max_samples: int = 8) -> float:
    subset = sequences[:max_samples]
    if not subset:
        return 0.0
    total = 0.0
    for seq in subset:
        loss = model.sequence_loss(seq)
        total += loss.data
    return total / len(subset)


def train_model(
    corpus_path: str | Path = "data/corpus.txt",
    checkpoint_path: str | Path = "checkpoints/forge_mini.json",
    tokenizer_path: str | Path = "checkpoints/tokenizer.json",
    log_path: str | Path = "runs/training_log.json",
    steps: int = 120,
    lr: float = 0.02,
    n_embd: int = 16,
    n_head: int = 4,
    n_layer: int = 1,
    block_size: int = 24,
    bpe_merges: int = 24,
    seed: int = 42,
    eval_every: int = 20,
) -> Dict:
    """Trains a ForgeLM Transformer from scratch and saves checkpoint & metrics."""
    rng = random.Random(seed)
    lines = load_corpus_lines(corpus_path)
    full_text = "\n".join(lines)

    tokenizer = BPETokenizer()
    tokenizer.train(full_text, num_merges=bpe_merges, min_freq=3)

    encoded = [tokenizer.encode(line, add_bos=True, add_eos=True) for line in lines]
    rng.shuffle(encoded)

    # Hold out ~15% for validation (at least 2 sequences)
    val_count = max(2, len(encoded) // 7)
    val_seqs = encoded[:val_count]
    train_seqs = encoded[val_count:]

    config = ForgeConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        mlp_ratio=2,
        seed=seed,
    )
    model = ForgeLM(config)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01, max_grad_norm=1.0)

    print(
        f"[forge-lm] vocab={tokenizer.vocab_size} params={model.num_parameters():,} "
        f"train={len(train_seqs)} val={len(val_seqs)} steps={steps}"
    )

    history: List[Dict] = []
    start_time = time.time()

    for step in range(steps):
        seq = train_seqs[step % len(train_seqs)]
        step_lr = cosine_warmup_lr(step, steps, peak_lr=lr, min_lr_ratio=0.1, warmup_ratio=0.1)

        loss = model.sequence_loss(seq)
        loss.backward()
        grad_norm = optimizer.step(lr_override=step_lr)

        if step == 0 or (step + 1) % eval_every == 0 or step == steps - 1:
            val_loss = evaluate_loss(model, val_seqs)
            ppl = math.exp(min(20.0, loss.data))
            val_ppl = math.exp(min(20.0, val_loss))
            elapsed = time.time() - start_time
            record = {
                "step": step + 1,
                "train_loss": round(loss.data, 4),
                "val_loss": round(val_loss, 4),
                "train_ppl": round(ppl, 2),
                "val_ppl": round(val_ppl, 2),
                "lr": round(step_lr, 6),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(elapsed, 2),
            }
            history.append(record)
            print(
                f"  step {step + 1:3d}/{steps} | "
                f"train_loss={record['train_loss']:.4f} (ppl {record['train_ppl']:6.2f}) | "
                f"val_loss={record['val_loss']:.4f} | "
                f"lr={record['lr']:.5f} | gnorm={record['grad_norm']:.3f} | "
                f"{elapsed:5.1f}s"
            )

    # Generate a few qualitative sample completions
    samples = {}
    sample_prompts = ["attention", "gradient", "models"]
    sample_rng = random.Random(seed + 99)
    for prompt in sample_prompts:
        prompt_ids = tokenizer.encode(prompt, add_bos=True)
        out_ids = model.generate_tokens(
            prompt_ids,
            max_new_tokens=16,
            temperature=0.65,
            top_k=5,
            eos_id=tokenizer.eos_id,
            rng=sample_rng,
        )
        samples[prompt] = prompt + tokenizer.decode(out_ids, skip_special=True)

    summary = {
        "config": asdict(config),
        "num_parameters": model.num_parameters(),
        "bpe_merges": len(tokenizer.merges),
        "train_sequences": len(train_seqs),
        "val_sequences": len(val_seqs),
        "steps": steps,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "history": history,
        "samples": samples,
    }

    Path(tokenizer_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(tokenizer_path)
    model.save_checkpoint(checkpoint_path, metadata={"summary": summary})

    log_target = Path(log_path)
    log_target.parent.mkdir(parents=True, exist_ok=True)
    log_target.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[forge-lm] saved checkpoint -> {checkpoint_path}")
    print(f"[forge-lm] saved tokenizer  -> {tokenizer_path}")
    print(f"[forge-lm] saved log        -> {log_path}")
    return summary
