"""Unit tests and numerical finite-difference gradient checks for forge-lm."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from forge_lm import AdamW, BPETokenizer, ForgeConfig, ForgeLM, Value, cross_entropy, rms_norm
from forge_lm.autograd import linear, softmax


def finite_diff(fn, params, eps: float = 1e-5):
    grads = []
    for p in params:
        orig = p.data
        p.data = orig + eps
        pos = fn()
        p.data = orig - eps
        neg = fn()
        p.data = orig
        grads.append((pos - neg) / (2 * eps))
    return grads


class TestAutograd(unittest.TestCase):
    def test_scalar_ops_match_finite_diff(self) -> None:
        a = Value(1.7)
        b = Value(-0.8)
        c = Value(2.3)

        def forward():
            return ((a * b + c.exp()).silu() + (a ** 2).sqrt() - b.tanh()).log()

        out = forward()
        out.backward()
        analytical = [a.grad, b.grad, c.grad]
        numerical = finite_diff(lambda: forward().data, [a, b, c])

        for got, exp in zip(analytical, numerical):
            self.assertAlmostEqual(got, exp, places=5)

    def test_linear_rmsnorm_cross_entropy_grads(self) -> None:
        x = [Value(0.3), Value(-0.7), Value(1.1)]
        w = [
            [Value(0.2), Value(-0.4), Value(0.5)],
            [Value(-0.3), Value(0.6), Value(0.1)],
            [Value(0.8), Value(0.2), Value(-0.5)],
        ]
        params = x + [v for row in w for v in row]

        def forward():
            h = rms_norm(linear(x, w))
            return cross_entropy(h, target_idx=1)

        loss = forward()
        loss.backward()
        analytical = [p.grad for p in params]
        numerical = finite_diff(lambda: forward().data, params)

        for got, exp in zip(analytical, numerical):
            self.assertAlmostEqual(got, exp, places=4)

    def test_softmax_sums_to_one(self) -> None:
        probs = softmax([Value(1.0), Value(2.0), Value(3.0)])
        self.assertAlmostEqual(sum(p.data for p in probs), 1.0, places=6)


class TestTokenizer(unittest.TestCase):
    def test_train_roundtrip_and_persistence(self) -> None:
        corpus = "attention learns patterns. attention guides weights. attention scales."
        tok = BPETokenizer()
        tok.train(corpus, num_merges=12, min_freq=2)
        self.assertGreater(len(tok.merges), 0)

        ids = tok.encode("attention learns", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.bos_id)
        self.assertEqual(ids[-1], tok.eos_id)
        self.assertEqual(tok.decode(ids), "attention learns")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tok.json"
            tok.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(loaded.encode("attention learns"), tok.encode("attention learns"))


class TestForgeLM(unittest.TestCase):
    def test_overfit_single_sequence_reduces_loss(self) -> None:
        cfg = ForgeConfig(vocab_size=16, block_size=8, n_embd=8, n_head=2, n_layer=1, seed=7)
        model = ForgeLM(cfg)
        opt = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
        seq = [1, 3, 5, 2, 4, 6, 2]

        initial_loss = model.sequence_loss(seq).data
        model.zero_grad()
        for _ in range(18):
            loss = model.sequence_loss(seq)
            loss.backward()
            opt.step()
        final_loss = model.sequence_loss(seq).data

        self.assertTrue(math.isfinite(final_loss))
        self.assertLess(final_loss, initial_loss * 0.5)

    def test_checkpoint_roundtrip_and_generation(self) -> None:
        cfg = ForgeConfig(vocab_size=12, block_size=8, n_embd=8, n_head=2, n_layer=1, seed=3)
        model = ForgeLM(cfg)
        seq = [1, 2, 3, 4]
        before = model.sequence_loss(seq).data

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.json"
            model.save_checkpoint(ckpt, metadata={"tag": "unit-test"})
            restored, meta = ForgeLM.load_checkpoint(ckpt)
            self.assertEqual(meta["tag"], "unit-test")
            after = restored.sequence_loss(seq).data
            self.assertAlmostEqual(before, after, places=5)

            gen = restored.generate_tokens([1, 2], max_new_tokens=5, temperature=0.0)
            self.assertEqual(len(gen), 5)


if __name__ == "__main__":
    unittest.main()
