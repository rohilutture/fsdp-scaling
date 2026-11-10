"""Parallelism strategies, all behind one `wrap()`:

  single        no data parallelism (the baseline)
  ddp           DistributedDataParallel: every rank holds full params, grads, optimizer state; all-reduce grads
  fsdp          FSDP2 fully_shard: params, grads AND optimizer state sharded 1/N; all-gather per block in forward and
                backward, reduce-scatter grads (ZeRO-3)
  fsdp_grad_op  FSDP2 with reshard_after_forward=False: params stay gathered between forward and backward, so less
                communication but more memory (ZeRO-2 style)
  hsdp          hybrid sharded data parallel on a 2-D mesh: shard within groups of `shard_size`, replicate across groups
                (keeps the expensive all-gathers inside a node, the cheap grad all-reduce across nodes)

Mixed precision: bf16 compute with fp32 gradient reduction and fp32 master weights/optimizer state. For single/ddp it
is implemented with autocast; for FSDP2 with MixedPrecisionPolicy (params are cast when gathered).
"""
from __future__ import annotations

import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn

STRATEGIES = ("single", "ddp", "fsdp", "fsdp_grad_op", "hsdp")


def setup_dist(backend: str | None = None):
    """Initialize from torchrun-style env vars (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR/PORT).
    Returns (rank, world, device). Backend: nccl for CUDA, gloo otherwise."""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available() and os.environ.get("FSDP_LAB_DEVICE", "auto") != "cpu"
    backend = backend or ("nccl" if use_cuda else "gloo")
    if use_cuda:
        torch.cuda.set_device(local)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend, rank=rank, world_size=world)
    device = torch.device(f"cuda:{local}" if use_cuda else "cpu")
    return rank, world, device


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def set_activation_checkpointing(model: nn.Module, enabled: bool, every: int = 1):
    for i, b in enumerate(model.blocks):
        b.checkpoint = bool(enabled) and (i % every == 0)


def wrap(model: nn.Module, strategy: str, device: torch.device, mixed_precision: bool = False, shard_size: int | None = None):
    """Returns (wrapped_model, autocast_context_factory)."""
    assert strategy in STRATEGIES, strategy
    world = dist.get_world_size() if dist.is_initialized() else 1
    autocast = lambda: nullcontext()  # noqa: E731
    if strategy in ("single", "ddp"):
        model = model.to(device)
        if mixed_precision:
            dev = device.type
            autocast = lambda: torch.autocast(dev, dtype=torch.bfloat16)  # noqa: E731
        if strategy == "ddp":
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
        return model, autocast

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if mixed_precision else None
    kw = {"mp_policy": mp} if mp is not None else {}
    if strategy == "fsdp_grad_op":
        kw["reshard_after_forward"] = False
    if strategy == "hsdp":
        shard = shard_size or max(1, world // 2)
        assert world % shard == 0, f"world {world} not divisible by shard_size {shard}"
        kw["mesh"] = init_device_mesh(device.type, (world // shard, shard), mesh_dim_names=("replicate", "shard"))
    if next(model.parameters()).device.type != "meta":  # a meta-device model is materialized after sharding by the caller
        model = model.to(device)
    for block in model.blocks:  # one communication unit per transformer block, so all-gathers overlap with compute
        fully_shard(block, **kw)
    fully_shard(model, **kw)  # root: embeddings, final norm, head
    return model, autocast


def local_param_numel(model: nn.Module) -> int:
    """Number of parameter elements THIS rank stores (the shard for FSDP, everything for single/ddp)."""
    n = 0
    for p in model.parameters():
        n += p.to_local().numel() if hasattr(p, "to_local") else p.numel()
    return n


def total_param_numel(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())  # DTensor.numel() is the global (unsharded) size


def local_optimizer_state_numel(opt: torch.optim.Optimizer) -> int:
    n = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v) and v.dim() > 0:
                n += v.to_local().numel() if hasattr(v, "to_local") else v.numel()
    return n
