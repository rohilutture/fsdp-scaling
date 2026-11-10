import dataclasses

import pytest
import torch

from fsdp_lab.data import global_batch, rank_slice, split_xy
from fsdp_lab.estimate import BYTES_PER_PARAM_STATE, fits, state_bytes_per_rank
from fsdp_lab.model import GPT, PRESETS, GPTConfig, count_params, flops_per_token
from fsdp_lab.parallel import set_activation_checkpointing


@pytest.mark.parametrize("cfg", [PRESETS["tiny"], GPTConfig(vocab_size=100, n_layer=3, n_head=2, d_model=48, seq_len=20, mlp_ratio=2)])
def test_param_count_formula_matches_the_real_module(cfg):
    n = sum(p.numel() for p in GPT(cfg).parameters())
    assert count_params(cfg)["total"] == n


def test_flops_per_token_components():
    cfg = PRESETS["small"]
    p = count_params(cfg)
    # 12 layers x d=768 is GPT-2-small's body (85M); GPT-2's 124M includes a 50K-vocab embedding, this preset uses vocab 512
    assert p["total"] == pytest.approx(86.5e6, rel=0.01)
    f = flops_per_token(cfg)
    attn = 12 * cfg.n_layer * cfg.d_model * cfg.seq_len
    assert f == pytest.approx(6 * p["matmul_params"] + attn)
    assert 6 * p["matmul_params"] < f < 6 * p["total"] * 1.3  # embeddings excluded, attention added: same ballpark


def test_model_is_causal_and_loss_is_finite():
    torch.manual_seed(0)
    m = GPT(PRESETS["tiny"]).eval()
    x = torch.randint(0, 256, (2, 32))
    a = m(x)
    x2 = x.clone()
    x2[:, 20:] = torch.randint(0, 256, (2, 12))  # change only the FUTURE tokens
    b = m(x2)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6) and not torch.allclose(a[:, 20:], b[:, 20:])
    loss = m(x, x)
    assert loss.dim() == 0 and torch.isfinite(loss) and 4.0 < float(loss) < 8.0  # about ln(256) = 5.5 at init


def test_activation_checkpointing_gives_identical_gradients():
    def grads(ac):
        torch.manual_seed(0)
        m = GPT(PRESETS["tiny"]).train()
        set_activation_checkpointing(m, ac)
        x = torch.randint(0, 256, (4, 32))
        m(x, x).backward()
        return {n: p.grad.clone() for n, p in m.named_parameters()}

    plain, ckpt = grads(False), grads(True)
    assert plain.keys() == ckpt.keys()  # parameter names are unchanged by checkpointing
    for n in plain:
        assert torch.allclose(plain[n], ckpt[n], atol=1e-6), n


def test_single_process_training_learns_the_synthetic_task():
    torch.manual_seed(0)
    cfg = PRESETS["tiny"]
    m = GPT(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for step in range(60):
        x, y = split_xy(global_batch(step, 16, cfg.seq_len, cfg.vocab_size))
        loss = m(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.6 * losses[0], (losses[0], losses[-1])


# ---------------------------------------------------------------- data
def test_global_batch_is_deterministic_and_rank_slices_partition_it():
    a, b = global_batch(5, 8, 16, 100, seed=1), global_batch(5, 8, 16, 100, seed=1)
    assert torch.equal(a, b) and not torch.equal(a, global_batch(6, 8, 16, 100, seed=1))
    for world in (1, 2, 4, 8):
        parts = [rank_slice(a, r, world) for r in range(world)]
        assert torch.equal(torch.cat(parts), a)
    with pytest.raises(AssertionError):
        rank_slice(a, 0, 3)  # 8 not divisible by 3: refuse silently dropping data


def test_synthetic_sequences_are_arithmetic_progressions():
    t = global_batch(0, 6, 12, 50)
    d = (t[:, 1:] - t[:, :-1]) % 50
    assert (d == d[:, :1]).all() and (d >= 1).all() and (d < 8).all()


# ---------------------------------------------------------------- analytic memory model
def test_memory_model_state_bytes_and_fit_logic():
    n = 1_000_000_000
    assert state_bytes_per_rank(n, "ddp", 8) == BYTES_PER_PARAM_STATE * n
    assert state_bytes_per_rank(n, "fsdp", 8) == BYTES_PER_PARAM_STATE * n / 8
    assert state_bytes_per_rank(n, "hsdp", 8, shard_size=4) == BYTES_PER_PARAM_STATE * n / 4
    assert state_bytes_per_rank(n, "fsdp", 1) == BYTES_PER_PARAM_STATE * n  # world 1 shards nothing
    cfg = PRESETS["xl"]  # ~2.5B params: 16 B/param = ~37 GiB of replicated state
    assert not fits(cfg, "ddp", 8, 4, gpu_gb=24, checkpointing=True)[0]   # replicated state alone exceeds a 24 GB card
    assert fits(cfg, "fsdp", 8, 4, gpu_gb=24, checkpointing=True)[0]      # sharded 8 ways it fits easily (~5 GiB state)
    assert fits(PRESETS["large"], "ddp", 8, 4, gpu_gb=24, checkpointing=True)[0]  # 1.2B (~18 GiB state) still fits, tightly
    cfg = PRESETS["large"]
    g_small = fits(cfg, "fsdp", 8, 4, 80, checkpointing=False)[1]
    g_ckpt = fits(cfg, "fsdp", 8, 4, 80, checkpointing=True)[1]
    assert g_ckpt < g_small                                               # checkpointing reduces the estimate
