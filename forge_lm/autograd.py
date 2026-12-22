"""Reverse-mode scalar autograd engine optimized with __slots__.

Provides differentiable operations used by the decoder-only Transformer:
addition, multiplication, power, exp, log, tanh, ReLU, RMSNorm, softmax,
and numerically stable cross-entropy loss.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Sequence, Tuple


class Value:
    """A scalar node in a dynamic reverse-mode computation graph."""

    __slots__ = ("data", "grad", "_children", "_local_grads")

    def __init__(
        self,
        data: float,
        _children: Tuple["Value", ...] = (),
        _local_grads: Tuple[float, ...] = (),
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        self._children: Tuple["Value", ...] = _children
        self._local_grads: Tuple[float, ...] = _local_grads

    # --- Elementary arithmetic ---

    def __add__(self, other: "Value | float") -> "Value":
        o = other if isinstance(other, Value) else Value(other)
        return Value(self.data + o.data, (self, o), (1.0, 1.0))

    def __radd__(self, other: "Value | float") -> "Value":
        return self + other

    def __mul__(self, other: "Value | float") -> "Value":
        o = other if isinstance(other, Value) else Value(other)
        return Value(self.data * o.data, (self, o), (o.data, self.data))

    def __rmul__(self, other: "Value | float") -> "Value":
        return self * other

    def __neg__(self) -> "Value":
        return Value(-self.data, (self,), (-1.0,))

    def __sub__(self, other: "Value | float") -> "Value":
        o = other if isinstance(other, Value) else Value(other)
        return Value(self.data - o.data, (self, o), (1.0, -1.0))

    def __rsub__(self, other: "Value | float") -> "Value":
        o = other if isinstance(other, Value) else Value(other)
        return Value(o.data - self.data, (o, self), (1.0, -1.0))

    def __pow__(self, exponent: float) -> "Value":
        if not isinstance(exponent, (int, float)):
            raise TypeError("Exponent must be a real scalar")
        out = self.data ** exponent
        local = exponent * (self.data ** (exponent - 1.0)) if self.data != 0.0 else 0.0
        return Value(out, (self,), (local,))

    def __truediv__(self, other: "Value | float") -> "Value":
        return self * (other ** -1.0)

    def __rtruediv__(self, other: "Value | float") -> "Value":
        o = other if isinstance(other, Value) else Value(other)
        return o * (self ** -1.0)

    # --- Activations & transcendental ops ---

    def exp(self) -> "Value":
        clipped = max(-60.0, min(60.0, self.data))
        val = math.exp(clipped)
        return Value(val, (self,), (val,))

    def log(self) -> "Value":
        safe = max(1e-12, self.data)
        return Value(math.log(safe), (self,), (1.0 / safe,))

    def relu(self) -> "Value":
        return Value(self.data if self.data > 0.0 else 0.0, (self,), (1.0 if self.data > 0.0 else 0.0,))

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        return Value(t, (self,), (1.0 - t * t,))

    def silu(self) -> "Value":
        """SiLU / Swish activation: x * sigmoid(x)."""
        x = max(-60.0, min(60.0, self.data))
        sig = 1.0 / (1.0 + math.exp(-x))
        out = self.data * sig
        grad = sig * (1.0 + self.data * (1.0 - sig))
        return Value(out, (self,), (grad,))

    def sqrt(self) -> "Value":
        safe = max(1e-12, self.data)
        s = math.sqrt(safe)
        return Value(s, (self,), (0.5 / s,))

    # --- Backpropagation ---

    def backward(self) -> None:
        """Computes reverse-mode gradients for all ancestor Value nodes."""
        topo: List[Value] = []
        visited = set()
        stack: List[Tuple[Value, bool]] = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            nid = id(node)
            if nid in visited:
                continue
            visited.add(nid)
            stack.append((node, True))
            for child in node._children:
                if id(child) not in visited:
                    stack.append((child, False))

        self.grad = 1.0
        for node in reversed(topo):
            g = node.grad
            if g == 0.0:
                continue
            for child, local_grad in zip(node._children, node._local_grads):
                child.grad += local_grad * g

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"


# --- Vector / neural building blocks ---


def sum_values(values: Iterable[Value]) -> Value:
    """Sums a sequence of Value nodes into a single graph node."""
    items = list(values)
    total = sum(v.data for v in items)
    return Value(total, tuple(items), (1.0,) * len(items))


def linear(x: Sequence[Value], weight: Sequence[Sequence[Value]]) -> List[Value]:
    """Computes y = W @ x for weight shape [out_dim, in_dim]."""
    out: List[Value] = []
    for row in weight:
        acc = 0.0
        for wi, xi in zip(row, x):
            acc += wi.data * xi.data
        children = tuple(row) + tuple(x)
        grads = tuple(xi.data for xi in x) + tuple(wi.data for wi in row)
        out.append(Value(acc, children, grads))
    return out


def rms_norm(x: Sequence[Value], eps: float = 1e-5) -> List[Value]:
    """Root Mean Square Layer Normalization (used in modern LLMs like Llama/Qwen)."""
    n = len(x)
    ms = sum_values([xi * xi for xi in x]) * (1.0 / n)
    scale = (ms + eps) ** -0.5
    return [xi * scale for xi in x]


def softmax(logits: Sequence[Value]) -> List[Value]:
    """Numerically stable differentiable softmax."""
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum_values(exps)
    inv = total ** -1.0
    return [e * inv for e in exps]


def cross_entropy(logits: Sequence[Value], target_idx: int) -> Value:
    """Differentiable cross-entropy loss: -log(softmax(logits)[target])."""
    max_val = max(v.data for v in logits)
    shifted = [v - max_val for v in logits]
    exps = [s.exp() for s in shifted]
    denom = sum_values(exps)
    return denom.log() - shifted[target_idx]
