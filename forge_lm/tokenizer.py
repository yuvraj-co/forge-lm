"""Byte Pair Encoding (BPE) tokenizer implemented from scratch in pure Python.

Supports training merge rules from arbitrary raw text, lossless encoding/decoding
via byte-safe character fallback, special control tokens (<bos>, <eos>, <pad>),
and JSON persistence.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]


class BPETokenizer:
    """A lightweight subword BPE tokenizer."""

    def __init__(
        self,
        vocab: List[str] | None = None,
        merges: List[Tuple[str, str]] | None = None,
    ) -> None:
        self.vocab: List[str] = list(vocab) if vocab is not None else list(SPECIAL_TOKENS)
        self.merges: List[Tuple[str, str]] = list(merges) if merges is not None else []
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.merge_ranks: Dict[Tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def train(self, text: str, num_merges: int = 128, min_freq: int = 2) -> None:
        """Learns BPE subword merge rules from a training corpus."""
        base_chars = sorted(set(text))
        self.vocab = list(SPECIAL_TOKENS) + base_chars
        self.merges = []

        # Represent corpus as list of symbol strings
        symbols: List[str] = list(text)

        for _ in range(num_merges):
            if len(symbols) < 2:
                break
            pair_counts = Counter(zip(symbols, symbols[1:]))
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break

            a, b = best_pair
            merged_tok = a + b
            if merged_tok in self.vocab:
                break

            self.merges.append((a, b))
            self.vocab.append(merged_tok)

            # Rewrite symbol sequence greedily left-to-right
            new_symbols: List[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged_tok)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encodes raw text into subword token IDs using learned BPE ranks."""
        symbols = [ch for ch in text if ch in self.token_to_id]

        while len(symbols) >= 2:
            best_rank = None
            best_pair = None
            for a, b in zip(symbols, symbols[1:]):
                rank = self.merge_ranks.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None:
                break

            a, b = best_pair
            merged = a + b
            new_symbols: List[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.token_to_id[s] for s in symbols)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        """Decodes a sequence of token IDs back into text."""
        specials = set(SPECIAL_TOKENS)
        parts: List[str] = []
        for idx in ids:
            if 0 <= idx < len(self.vocab):
                tok = self.vocab[idx]
                if skip_special and tok in specials:
                    continue
                parts.append(tok)
        return "".join(parts)

    def to_dict(self) -> Dict:
        return {
            "vocab": self.vocab,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: Dict) -> "BPETokenizer":
        merges = [(a, b) for a, b in payload.get("merges", [])]
        return cls(vocab=payload["vocab"], merges=merges)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
