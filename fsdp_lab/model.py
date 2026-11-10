"""A small GPT-style decoder (pure PyTorch, no tied weights so every parameter belongs to exactly one module) used to
study data-parallel scaling. Activation checkpointing is a per-block flag so parameter names never change."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 512
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    seq_len: int = 1024
    mlp_ratio: int = 4


PRESETS = {
    "tiny": GPTConfig(vocab_size=256, n_layer=2, n_head=4, d_model=64, seq_len=32),          # tests
    "small": GPTConfig(vocab_size=512, n_layer=12, n_head=12, d_model=768, seq_len=1024),     # ~87M
    "medium": GPTConfig(vocab_size=512, n_layer=24, n_head=16, d_model=1024, seq_len=1024),   # ~300M
    "large": GPTConfig(vocab_size=512, n_layer=24, n_head=16, d_model=2048, seq_len=1024),    # ~1.2B
    "xl": GPTConfig(vocab_size=512, n_layer=32, n_head=32, d_model=2560, seq_len=1024),       # ~2.5B
}


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d = cfg.d_model
        self.n_head = cfg.n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, cfg.mlp_ratio * d, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_ratio * d, d, bias=False)
        self.checkpoint = False  # activation checkpointing for this block (set by the training harness)

    def _forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))

    def forward(self, x):
        if self.checkpoint and self.training:
            return checkpoint(self._forward, x, use_reentrant=False)  # recompute activations in backward
        return self._forward(x)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        """Also used after meta-device construction (to_empty), so it must (re)initialize every parameter."""
        std = 0.02
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for b in self.blocks:  # scale residual-branch output projections (GPT-2 style)
            nn.init.normal_(b.proj.weight, mean=0.0, std=std / math.sqrt(2 * self.cfg.n_layer))
            nn.init.normal_(b.fc2.weight, mean=0.0, std=std / math.sqrt(2 * self.cfg.n_layer))

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))


def count_params(cfg: GPTConfig) -> dict:
    """Closed-form parameter counts (verified against the real module in the tests)."""
    d, L, V, T, r = cfg.d_model, cfg.n_layer, cfg.vocab_size, cfg.seq_len, cfg.mlp_ratio
    per_block = 4 * d * d + 2 * r * d * d + 4 * d  # qkv+proj, mlp, two LayerNorms (weight+bias)
    emb = V * d + T * d
    head = d * V
    total = L * per_block + emb + 2 * d + head
    return {"total": total, "blocks": L * per_block, "embeddings": emb, "matmul_params": L * (4 + 2 * r) * d * d + head}


def flops_per_token(cfg: GPTConfig) -> float:
    """Training FLOPs per token, forward+backward = 6 * (matmul parameters) + 12 * L * d * T for attention scores
    (the usual PaLM-style estimate; embedding lookups are not matmuls, the output head is). Recomputation from
    activation checkpointing is NOT counted, so MFU is reported against useful model FLOPs only."""
    p = count_params(cfg)["matmul_params"]
    return 6.0 * p + 12.0 * cfg.n_layer * cfg.d_model * cfg.seq_len
