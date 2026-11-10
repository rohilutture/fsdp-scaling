"""Synthetic token data, deterministic in (seed, step), identical on every rank.

Every rank builds the SAME global batch and takes its own slice, so a data-parallel run over N ranks sees exactly the
tokens a single process would see with the full batch. That makes the numerical-equivalence tests meaningful.

The task is learnable (next token of an arithmetic progression modulo the vocabulary, with a random start and step
per sequence), so loss visibly falls during a correctness run; its compute cost is identical to real text.
"""
from __future__ import annotations

import torch


def global_batch(step: int, global_bs: int, seq_len: int, vocab: int, seed: int = 0) -> torch.Tensor:
    """[global_bs, seq_len + 1] int64 tokens."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    start = torch.randint(0, vocab, (global_bs, 1), generator=g)
    stride = torch.randint(1, 8, (global_bs, 1), generator=g)
    t = torch.arange(seq_len + 1).unsqueeze(0)
    return (start + stride * t) % vocab


def rank_slice(batch: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    assert batch.shape[0] % world == 0, f"global batch {batch.shape[0]} not divisible by world size {world}"
    n = batch.shape[0] // world
    return batch[rank * n:(rank + 1) * n]


def split_xy(tokens: torch.Tensor):
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
