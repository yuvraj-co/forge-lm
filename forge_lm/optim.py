"""AdamW optimizer with decoupled weight decay, cosine LR schedule, and grad clipping."""

from __future__ import annotations

import math
from typing import List, Sequence

from .autograd import Value


class AdamW:
    """Adaptive Moment Estimation with decoupled weight decay (Loshchilov & Hutter)."""

    def __init__(
        self,
        params: Sequence[Value],
        lr: float = 0.015,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.params: List[Value] = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.step_count = 0
        self.m: List[float] = [0.0] * len(self.params)
        self.v: List[float] = [0.0] * len(self.params)

    def clip_gradients(self) -> float:
        """Applies global L2 norm gradient clipping and returns the pre-clip norm."""
        sq_sum = sum(p.grad * p.grad for p in self.params)
        norm = math.sqrt(sq_sum)
        if self.max_grad_norm > 0 and norm > self.max_grad_norm:
            scale = self.max_grad_norm / (norm + 1e-12)
            for p in self.params:
                p.grad *= scale
        return norm

    def step(self, lr_override: float | None = None) -> float:
        """Performs a single AdamW parameter update and returns the grad norm."""
        grad_norm = self.clip_gradients()
        self.step_count += 1
        t = self.step_count
        lr = self.lr if lr_override is None else lr_override

        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t

        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay != 0.0:
                p.data -= lr * self.weight_decay * p.data

            m_i = b1 * self.m[i] + (1.0 - b1) * g
            v_i = b2 * self.v[i] + (1.0 - b2) * (g * g)
            self.m[i] = m_i
            self.v[i] = v_i

            m_hat = m_i / bc1
            v_hat = v_i / bc2
            p.data -= lr * m_hat / (math.sqrt(v_hat) + self.eps)
            p.grad = 0.0

        return grad_norm


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.1,
) -> float:
    """Computes learning rate with linear warmup followed by cosine decay."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
