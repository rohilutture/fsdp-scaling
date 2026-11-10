"""Training / benchmark loop for the scaling study.

    torchrun --nproc_per_node=4 -m fsdp_lab.train --model small --strategy fsdp --global-batch 32 --steps 30 \
        --mixed-precision --out results/small_fsdp_4.json

`run(cfg)` is the same code path the tests drive (on CPU with gloo), so what is verified is what is benchmarked.
Every rank builds the same global batch and trains on its slice, so N ranks see exactly the tokens one process
would see with the full batch.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import ckpt
from .data import global_batch, rank_slice, split_xy
from .model import GPT, PRESETS, GPTConfig, count_params, flops_per_token
from .parallel import (cleanup, local_optimizer_state_numel, local_param_numel, set_activation_checkpointing, setup_dist,
                       total_param_numel, wrap)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(cfg: dict) -> dict | None:
    """Train and measure. Returns the result dict on rank 0 (None elsewhere)."""
    rank, world, device = setup_dist()
    try:
        return _run(cfg, rank, world, device)
    finally:
        cleanup()


def _run(cfg: dict, rank: int, world: int, device: torch.device):
    mcfg = PRESETS[cfg["model"]] if isinstance(cfg["model"], str) else GPTConfig(**cfg["model"])
    if cfg.get("seq_len"):
        mcfg = dataclasses.replace(mcfg, seq_len=cfg["seq_len"])
    requested = cfg.get("strategy", "fsdp")
    # With one rank there is nothing to communicate (and no process group), so the 1-GPU point of every series is the plain
    # single-device run: exactly the no-communication baseline that scaling efficiency should be measured against.
    strategy = "single" if world == 1 else requested
    mp, accum = cfg.get("mixed_precision", False), cfg.get("accum", 1)
    gbs, steps, warmup = cfg["global_batch"], cfg["steps"], cfg.get("warmup", 2)
    start = cfg.get("start_step", 0)
    assert gbs % (world * accum) == 0, f"global batch {gbs} must be divisible by world*accum = {world * accum}"

    torch.manual_seed(cfg.get("seed", 0))  # the same initialization on every rank
    sharded = strategy in ("fsdp", "fsdp_grad_op", "hsdp")
    meta = bool(cfg.get("meta_init")) and sharded
    if meta:
        with torch.device("meta"):
            model = GPT(mcfg)
    else:
        model = GPT(mcfg)
    set_activation_checkpointing(model, cfg.get("activation_checkpointing", False))
    model, autocast = wrap(model, strategy, device, mp, cfg.get("shard_size"))
    if meta:
        model.to_empty(device=device)
        model.init_weights()  # note: sharded random init differs from the single-process init (fine for training)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), betas=(0.9, 0.95), weight_decay=0.0)
    if cfg.get("load_ckpt"):
        ckpt.load(model, opt, cfg["load_ckpt"], model_only=cfg.get("load_model_only", False))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, losses = [], []
    for i in range(steps):
        step = start + i
        t0 = time.perf_counter()
        tokens = rank_slice(global_batch(step, gbs, mcfg.seq_len, mcfg.vocab_size, cfg.get("seed", 0)), rank, world)
        step_loss = torch.zeros((), device=device)
        model.train()
        for j, mb in enumerate(tokens.chunk(accum)):
            x, y = (t.to(device) for t in split_xy(mb))
            last = j == accum - 1
            if hasattr(model, "set_requires_gradient_sync"):      # FSDP2: skip the reduce-scatter until the last micro-batch
                model.set_requires_gradient_sync(last)
            ctx = model.no_sync() if (strategy == "ddp" and not last) else _null()
            with ctx, autocast():
                loss = model(x, y) / accum
                loss.backward()
            step_loss += loss.detach()
        if cfg.get("grad_clip", 1.0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if world > 1:
            dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
        losses.append(float(step_loss))  # .item() also synchronizes the device
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)

    local_numel = local_param_numel(model)
    result = {
        "model": cfg["model"] if isinstance(cfg["model"], str) else "custom", "strategy": requested,
        "strategy_effective": strategy, "world": world,
        "global_batch": gbs, "seq_len": mcfg.seq_len, "accum": accum, "mixed_precision": mp,
        "activation_checkpointing": cfg.get("activation_checkpointing", False), "device": device.type,
        "params": count_params(mcfg)["total"], "local_param_numel": local_numel,
        "total_param_numel": total_param_numel(model), "local_opt_state_numel": local_optimizer_state_numel(opt),
        "losses": losses,
    }
    if times:
        tokens_per_step = gbs * mcfg.seq_len
        med = statistics.median(times)
        result.update(step_time_s=med, step_time_min_s=min(times), step_time_max_s=max(times),
                      tokens_per_s=tokens_per_step / med, tokens_per_s_per_device=tokens_per_step / med / world)
        if cfg.get("peak_tflops"):
            result["mfu"] = flops_per_token(mcfg) * tokens_per_step / med / (world * cfg["peak_tflops"] * 1e12)
    if device.type == "cuda":
        peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30], device=device)
        if world > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        result["peak_mem_gb"] = float(peak)
    if cfg.get("save_ckpt"):
        ckpt.save(model, opt, cfg["save_ckpt"])
    if cfg.get("dump_state"):
        sd = ckpt.full_state_dict(model)
        if rank == 0:
            torch.save(sd, cfg["dump_state"])
        ckpt.barrier()
    if rank == 0:
        if cfg.get("out"):
            Path(cfg["out"]).parent.mkdir(parents=True, exist_ok=True)
            Path(cfg["out"]).write_text(json.dumps(result, indent=1))
        return result
    return None


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--strategy", default="fsdp", choices=["single", "ddp", "fsdp", "fsdp_grad_op", "hsdp"])
    ap.add_argument("--global-batch", type=int, required=True)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--activation-checkpointing", action="store_true")
    ap.add_argument("--meta-init", action="store_true", help="build on the meta device and materialize after sharding")
    ap.add_argument("--shard-size", type=int, help="HSDP: ranks per shard group")
    ap.add_argument("--peak-tflops", type=float, help="per-device peak bf16 TFLOP/s, for MFU (look it up for YOUR GPU)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = {"model": a.model, "strategy": a.strategy, "global_batch": a.global_batch, "seq_len": a.seq_len, "accum": a.accum,
           "steps": a.steps, "warmup": a.warmup, "mixed_precision": a.mixed_precision,
           "activation_checkpointing": a.activation_checkpointing, "meta_init": a.meta_init, "shard_size": a.shard_size,
           "peak_tflops": a.peak_tflops, "lr": a.lr, "out": a.out}
    r = run(cfg)
    if r:
        print(json.dumps({k: v for k, v in r.items() if k != "losses"}, indent=1))


if __name__ == "__main__":
    main()
