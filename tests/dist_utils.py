"""Run fsdp_lab.train.run across several CPU processes (gloo) and return rank 0's result."""
from __future__ import annotations

import json
import os
import socket
import tempfile

import torch
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, cfg: dict):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), FSDP_LAB_DEVICE="cpu", GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="2")
    torch.set_num_threads(2)
    from fsdp_lab.train import run

    run(cfg)


def run_dist(cfg: dict, world: int, workdir: str | None = None) -> dict:
    workdir = workdir or tempfile.mkdtemp()
    cfg = dict(cfg, out=os.path.join(workdir, "result.json"))
    mp.spawn(_worker, args=(world, _free_port(), cfg), nprocs=world)
    with open(cfg["out"]) as f:
        return json.load(f)


def dump_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name + ".pt")
