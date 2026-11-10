"""Analytic per-GPU memory model for planning (what fits where). The persistent-state part is exact and is checked against
measured shard sizes in the tests; the activation part is a coarse estimate and is NOT validated here.

Persistent state per parameter, fp32 master weights with AdamW: weights 4 B + gradients 4 B + Adam m 4 B + Adam v 4 B
= 16 B. Sharded strategies divide it by the shard group size; DDP/single replicate all of it. With bf16 mixed
precision FSDP2 additionally keeps a bf16 copy of the CURRENT block's gathered weights transiently (not counted here).
"""
from __future__ import annotations

from .model import GPTConfig, count_params

BYTES_PER_PARAM_STATE = 16  # fp32 weights + fp32 grads + 2 fp32 Adam moments


def state_bytes_per_rank(n_params: int, strategy: str, world: int, shard_size: int | None = None) -> float:
    if strategy in ("single", "ddp") or world == 1:
        return float(BYTES_PER_PARAM_STATE * n_params)
    if strategy in ("fsdp", "fsdp_grad_op"):
        return BYTES_PER_PARAM_STATE * n_params / world
    if strategy == "hsdp":
        return BYTES_PER_PARAM_STATE * n_params / (shard_size or max(1, world // 2))
    raise ValueError(strategy)


def activation_bytes_per_rank(cfg: GPTConfig, micro_batch: int, bf16: bool, checkpointing: bool) -> float:
    """Very rough: ~34 * B * T * d bytes per layer in bf16 without recomputation (Korthikanti et al. 2022 for a
    standard transformer layer with fused attention), ~2 * B * T * d per layer saved with full checkpointing,
    plus the logits (B * T * vocab * 4 B in fp32)."""
    per_layer = (2 if checkpointing else 34) * micro_batch * cfg.seq_len * cfg.d_model
    per_layer *= 1.0 if bf16 else 2.0
    return per_layer * cfg.n_layer + micro_batch * cfg.seq_len * cfg.vocab_size * 4.0


def fits(cfg: GPTConfig, strategy: str, world: int, micro_batch: int, gpu_gb: float, bf16=True, checkpointing=False,
         shard_size=None, headroom: float = 0.85) -> tuple[bool, float]:
    """(fits?, estimated GiB per rank). `headroom` leaves room for the allocator, NCCL buffers and the transient
    all-gathered block."""
    n = count_params(cfg)["total"]
    total = state_bytes_per_rank(n, strategy, world, shard_size) + activation_bytes_per_rank(cfg, micro_batch, bf16, checkpointing)
    gib = total / 2**30
    return gib <= gpu_gb * headroom, gib
