"""Checkpointing with torch.distributed.checkpoint (DCP): each rank writes only its shard, and a checkpoint saved with
one world size can be loaded with another (resharding)."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict, get_state_dict,
                                                     set_state_dict)


def unwrap(model):
    return getattr(model, "module", model)  # DDP keeps the real model in .module


def save(model, optimizer, path: str):
    msd, osd = get_state_dict(unwrap(model), optimizer)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=path)


def load(model, optimizer, path: str, model_only: bool = False):
    """Restore a checkpoint, resharding to the current world size. model_only=True restores the weights and leaves
    the optimizer fresh (used as a negative control: resuming without optimizer state changes training)."""
    if model_only:
        from torch.distributed.checkpoint.state_dict import set_model_state_dict

        msd = get_model_state_dict(unwrap(model))
        state = {"model": msd}
        dcp.load(state, checkpoint_id=path)
        set_model_state_dict(unwrap(model), state["model"])
        return
    msd, osd = get_state_dict(unwrap(model), optimizer)
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(unwrap(model), optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])


def full_state_dict(model) -> dict:
    """The complete (unsharded) parameters as CPU tensors. For sharded models only rank 0 receives them
    (other ranks get an empty dict); for single/ddp every rank has them."""
    m = unwrap(model)
    if any(hasattr(p, "to_local") for p in m.parameters()):
        return get_model_state_dict(m, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def barrier():
    if dist.is_initialized():
        dist.barrier()
