"""Decoder-only GPT-style Transformer language model (ForgeLM) in pure Python.

Architecture highlights (modern LLM conventions):
  - Token + learned positional embeddings
  - Pre-normalization with RMSNorm
  - Causal Multi-Head Self-Attention with KV caching
  - Gated / SiLU Feed-Forward MLP
  - Residual connections around attention & MLP blocks
  - Weight-tied or separate linear LM head
  - Temperature, top-k, and top-p (nucleus) autoregressive sampling
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .autograd import Value, cross_entropy, linear, rms_norm, softmax, sum_values


@dataclass
class ForgeConfig:
    """Hyperparameters defining a ForgeLM Transformer."""

    vocab_size: int = 64
    block_size: int = 24
    n_embd: int = 24
    n_head: int = 4
    n_layer: int = 2
    mlp_ratio: int = 2
    init_std: float = 0.08
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


def _init_matrix(
    rows: int, cols: int, std: float, rng: random.Random
) -> List[List[Value]]:
    return [[Value(rng.gauss(0.0, std)) for _ in range(cols)] for _ in range(rows)]


class ForgeLM:
    """A compact, transparent GPT-style autoregressive Transformer."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        self.head_dim = config.n_embd // config.n_head
        self.inv_sqrt_hd = 1.0 / math.sqrt(self.head_dim)
        rng = random.Random(config.seed)

        c = config
        h = c.n_embd * c.mlp_ratio

        self.state_dict: Dict[str, List[List[Value]]] = {
            "wte": _init_matrix(c.vocab_size, c.n_embd, c.init_std, rng),
            "wpe": _init_matrix(c.block_size, c.n_embd, c.init_std, rng),
            "lm_head": _init_matrix(c.vocab_size, c.n_embd, c.init_std, rng),
        }

        for layer in range(c.n_layer):
            prefix = f"layer{layer}"
            self.state_dict[f"{prefix}.wq"] = _init_matrix(c.n_embd, c.n_embd, c.init_std, rng)
            self.state_dict[f"{prefix}.wk"] = _init_matrix(c.n_embd, c.n_embd, c.init_std, rng)
            self.state_dict[f"{prefix}.wv"] = _init_matrix(c.n_embd, c.n_embd, c.init_std, rng)
            self.state_dict[f"{prefix}.wo"] = _init_matrix(c.n_embd, c.n_embd, c.init_std * 0.7, rng)
            self.state_dict[f"{prefix}.w1"] = _init_matrix(h, c.n_embd, c.init_std, rng)
            self.state_dict[f"{prefix}.w2"] = _init_matrix(c.n_embd, h, c.init_std * 0.7, rng)

        self._params: List[Value] = [
            p for mat in self.state_dict.values() for row in mat for p in row
        ]

    def parameters(self) -> List[Value]:
        """Returns all trainable scalar Value parameters."""
        return self._params

    def num_parameters(self) -> int:
        return len(self._params)

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = 0.0

    def init_kv_cache(self) -> Tuple[List[List[List[Value]]], List[List[List[Value]]]]:
        """Creates empty per-layer key and value caches."""
        n = self.config.n_layer
        return [[] for _ in range(n)], [[] for _ in range(n)]

    def forward_token(
        self,
        token_id: int,
        pos_id: int,
        keys_cache: List[List[List[Value]]],
        values_cache: List[List[List[Value]]],
    ) -> List[Value]:
        """Runs a single autoregressive step and returns next-token logits."""
        c = self.config
        if pos_id >= c.block_size:
            raise ValueError(f"pos_id {pos_id} exceeds block_size {c.block_size}")

        tok_emb = self.state_dict["wte"][token_id]
        pos_emb = self.state_dict["wpe"][pos_id]
        x = [t + p for t, p in zip(tok_emb, pos_emb)]
        x = rms_norm(x)

        for layer in range(c.n_layer):
            prefix = f"layer{layer}"
            residual = x

            # Pre-norm causal multi-head self-attention
            xn = rms_norm(x)
            q = linear(xn, self.state_dict[f"{prefix}.wq"])
            k = linear(xn, self.state_dict[f"{prefix}.wk"])
            v = linear(xn, self.state_dict[f"{prefix}.wv"])

            keys_cache[layer].append(k)
            values_cache[layer].append(v)

            k_hist = keys_cache[layer]
            v_hist = values_cache[layer]

            attn_out: List[Value] = []
            for head in range(c.n_head):
                hs = head * self.head_dim
                he = hs + self.head_dim
                q_h = q[hs:he]

                # Scaled dot-product attention scores over past & current tokens
                scores: List[Value] = []
                for kt in k_hist:
                    dot = sum_values(
                        [q_h[d] * kt[hs + d] for d in range(self.head_dim)]
                    )
                    scores.append(dot * self.inv_sqrt_hd)

                probs = softmax(scores)

                for d in range(self.head_dim):
                    ctx = sum_values(
                        [probs[t] * v_hist[t][hs + d] for t in range(len(v_hist))]
                    )
                    attn_out.append(ctx)

            proj = linear(attn_out, self.state_dict[f"{prefix}.wo"])
            x = [r + p for r, p in zip(residual, proj)]

            # Pre-norm SiLU MLP block
            residual = x
            xn = rms_norm(x)
            hidden = [h.silu() for h in linear(xn, self.state_dict[f"{prefix}.w1"])]
            mlp_out = linear(hidden, self.state_dict[f"{prefix}.w2"])
            x = [r + m for r, m in zip(residual, mlp_out)]

        return linear(x, self.state_dict["lm_head"])

    def sequence_loss(self, token_ids: Sequence[int]) -> Value:
        """Computes mean next-token cross-entropy loss across a sequence."""
        if len(token_ids) < 2:
            raise ValueError("Sequence must contain at least 2 tokens")

        seq_len = min(self.config.block_size, len(token_ids) - 1)
        keys, values = self.init_kv_cache()
        losses: List[Value] = []
        for pos in range(seq_len):
            logits = self.forward_token(token_ids[pos], pos, keys, values)
            losses.append(cross_entropy(logits, token_ids[pos + 1]))
        return sum_values(losses) * (1.0 / len(losses))

    @staticmethod
    def _sample_from_logits(
        logits: Sequence[float],
        temperature: float = 0.8,
        top_k: int = 8,
        top_p: float = 0.92,
        rng: random.Random | None = None,
    ) -> int:
        r = rng or random
        if temperature <= 1e-6:
            return max(range(len(logits)), key=lambda i: logits[i])

        scaled = [x / temperature for x in logits]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        total = sum(exps)
        probs = [e / total for e in exps]

        # Sort descending by probability for top-k and nucleus (top-p) filtering
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        if top_k > 0:
            order = order[:top_k]

        filtered: List[int] = []
        cum = 0.0
        for idx in order:
            filtered.append(idx)
            cum += probs[idx]
            if cum >= top_p:
                break

        weights = [probs[i] for i in filtered]
        w_sum = sum(weights)
        if w_sum <= 0:
            return filtered[0]
        pick = r.random() * w_sum
        acc = 0.0
        for idx, w in zip(filtered, weights):
            acc += w
            if pick <= acc:
                return idx
        return filtered[-1]

    def generate_tokens(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 40,
        temperature: float = 0.8,
        top_k: int = 8,
        top_p: float = 0.92,
        eos_id: int | None = None,
        rng: random.Random | None = None,
    ) -> List[int]:
        """Autoregressively generates token IDs given a prompt prefix."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        c = self.config
        context = list(prompt_ids[-c.block_size :])
        generated: List[int] = []

        for _ in range(max_new_tokens):
            window = context[-c.block_size :]
            keys, values = self.init_kv_cache()
            logits = None
            for pos, tid in enumerate(window):
                logits = self.forward_token(tid, pos, keys, values)
            raw_logits = [v.data for v in logits]
            next_id = self._sample_from_logits(
                raw_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng=rng,
            )
            generated.append(next_id)
            context.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break

        return generated

    # --- Serialization ---

    def save_checkpoint(self, path: str | Path, metadata: Dict | None = None) -> None:
        """Saves model config, weights, and optional metadata to JSON."""
        payload = {
            "config": asdict(self.config),
            "weights": {
                name: [[round(v.data, 7) for v in row] for row in mat]
                for name, mat in self.state_dict.items()
            },
            "metadata": metadata or {},
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> Tuple["ForgeLM", Dict]:
        """Loads a ForgeLM checkpoint and returns (model, metadata)."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = ForgeConfig(**payload["config"])
        model = cls(cfg)
        for name, mat in payload["weights"].items():
            for r, row in enumerate(mat):
                for c, val in enumerate(row):
                    model.state_dict[name][r][c].data = float(val)
        return model, payload.get("metadata", {})
