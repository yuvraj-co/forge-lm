#!/usr/bin/env python3
"""Command-line interface for training, inspecting, and sampling from ForgeLM."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from forge_lm import BPETokenizer, ForgeLM
from forge_lm.train import train_model


def cmd_train(args: argparse.Namespace) -> None:
    summary = train_model(
        corpus_path=args.corpus,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        log_path=args.log,
        steps=args.steps,
        lr=args.lr,
        n_embd=args.embd,
        n_head=args.heads,
        n_layer=args.layers,
        block_size=args.block_size,
        bpe_merges=args.bpe_merges,
        seed=args.seed,
        eval_every=args.eval_every,
    )
    print("\nSample completions:")
    for prompt, text in summary["samples"].items():
        print(f"  [{prompt}] -> {text}")


def cmd_generate(args: argparse.Namespace) -> None:
    model, _ = ForgeLM.load_checkpoint(args.checkpoint)
    tokenizer = BPETokenizer.load(args.tokenizer)
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    for i in range(args.samples):
        out_ids = model.generate_tokens(
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_id=tokenizer.eos_id,
            rng=rng,
        )
        completion = tokenizer.decode(out_ids, skip_special=True)
        print(f"[{i + 1}] {args.prompt}{completion}")


def cmd_inspect(args: argparse.Namespace) -> None:
    model, meta = ForgeLM.load_checkpoint(args.checkpoint)
    c = model.config
    print("ForgeLM Checkpoint Inspection")
    print("-----------------------------")
    print(f"File       : {args.checkpoint}")
    print(f"Params     : {model.num_parameters():,}")
    print(f"Vocab size : {c.vocab_size}")
    print(f"Block size : {c.block_size}")
    print(f"Layers     : {c.n_layer}")
    print(f"Heads      : {c.n_head} (head_dim={model.head_dim})")
    print(f"Embed dim  : {c.n_embd} (mlp_ratio={c.mlp_ratio})")
    print("\nWeight tensors:")
    for name, mat in model.state_dict.items():
        rows, cols = len(mat), len(mat[0]) if mat else 0
        print(f"  {name:14s} shape=({rows:3d}, {cols:3d})  params={rows * cols:,}")

    summary = meta.get("summary")
    if summary:
        print(f"\nTraining summary: {summary['steps']} steps | "
              f"final_train_loss={summary['final_train_loss']} | "
              f"final_val_loss={summary['final_val_loss']}")

    log_path = Path(args.log)
    if log_path.exists():
        data = json.loads(log_path.read_text(encoding="utf-8"))
        if data.get("samples"):
            print("\nLogged samples:")
            for p, txt in data["samples"].items():
                print(f"  [{p}] -> {txt}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forge-lm",
        description="Train, inspect, and sample from a pure-Python GPT Transformer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a ForgeLM model from scratch")
    p_train.add_argument("--corpus", default="data/corpus.txt")
    p_train.add_argument("--checkpoint", default="checkpoints/forge_mini.json")
    p_train.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p_train.add_argument("--log", default="runs/training_log.json")
    p_train.add_argument("--steps", type=int, default=100)
    p_train.add_argument("--lr", type=float, default=0.025)
    p_train.add_argument("--embd", type=int, default=16)
    p_train.add_argument("--heads", type=int, default=4)
    p_train.add_argument("--layers", type=int, default=1)
    p_train.add_argument("--block-size", type=int, default=24)
    p_train.add_argument("--bpe-merges", type=int, default=24)
    p_train.add_argument("--eval-every", type=int, default=20)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="Generate text from a trained checkpoint")
    p_gen.add_argument("--checkpoint", default="checkpoints/forge_mini.json")
    p_gen.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p_gen.add_argument("--prompt", default="attention")
    p_gen.add_argument("--max-tokens", type=int, default=20)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-k", type=int, default=6)
    p_gen.add_argument("--top-p", type=float, default=0.92)
    p_gen.add_argument("--samples", type=int, default=3)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_info = sub.add_parser("inspect", help="Inspect checkpoint architecture & weights")
    p_info.add_argument("--checkpoint", default="checkpoints/forge_mini.json")
    p_info.add_argument("--log", default="runs/training_log.json")
    p_info.set_defaults(func=cmd_inspect)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
