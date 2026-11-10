import pytest
import torch
from dist_utils import dump_path, run_dist

from fsdp_lab.estimate import BYTES_PER_PARAM_STATE, state_bytes_per_rank
from fsdp_lab.model import PRESETS, count_params
from fsdp_lab.report import efficiency, group_key, load_results, markdown, scaling_rows

BASE = {"model": "tiny", "global_batch": 8, "steps": 3, "warmup": 0, "lr": 3e-3, "seed": 0}


# ---------------------------------------------------------------- sharding is real, and matches the memory model
@pytest.mark.parametrize("strategy,world,extra,shards", [
    ("single", 1, {}, 1),
    ("ddp", 2, {}, 1),            # replicated: every rank stores everything
    ("fsdp", 2, {}, 2),
    ("fsdp", 4, {}, 4),
    ("fsdp_grad_op", 4, {}, 4),
    ("hsdp", 4, {"shard_size": 2}, 2),   # sharded within a group of 2, replicated across the 2 groups
])
def test_each_rank_stores_only_its_shard(tmp_path, strategy, world, extra, shards):
    r = run_dist(dict(BASE, strategy=strategy, **extra), world=world, workdir=str(tmp_path))
    total = count_params(PRESETS["tiny"])["total"]
    assert r["total_param_numel"] == total
    assert r["local_param_numel"] == total // shards
    # AdamW keeps two moment tensors per parameter element: the optimizer state is sharded exactly like the parameters
    assert r["local_opt_state_numel"] == 2 * r["local_param_numel"]


def test_measured_state_matches_the_analytic_memory_model(tmp_path):
    """persistent state per rank = (params + grads + Adam m + Adam v) in fp32 = 16 B/param / shard group size."""
    total = count_params(PRESETS["tiny"])["total"]
    for strategy, world, extra, kwargs in [("fsdp", 4, {}, {}), ("hsdp", 4, {"shard_size": 2}, {"shard_size": 2}), ("ddp", 2, {}, {})]:
        r = run_dist(dict(BASE, strategy=strategy, **extra), world=world, workdir=str(tmp_path))
        measured = 4 * r["local_param_numel"] + 4 * r["local_param_numel"] + 4 * r["local_opt_state_numel"]  # w + g + (m+v), fp32
        assert measured == state_bytes_per_rank(total, strategy, world, **kwargs)
    assert BYTES_PER_PARAM_STATE == 16


# ---------------------------------------------------------------- checkpoints reshard across world sizes
def test_checkpoint_saved_on_2_ranks_resumes_identically_on_4_and_on_1(tmp_path):
    """Train 4 steps on 2 ranks, saving after step 3 (model AND optimizer), and record the weights after step 4.
    Then restore that checkpoint on a different world size and take step 4 there: the weights must match, which only
    works if both the parameters and the Adam moments were resharded correctly."""
    ck = str(tmp_path / "ckpt")
    d = str(tmp_path / "a"); (tmp_path / "a").mkdir()
    # reference: 2 ranks, 3 steps then save, then one more step
    run_dist(dict(BASE, strategy="fsdp", steps=3, save_ckpt=ck, dump_state=dump_path(d, "at3")), world=2, workdir=d)
    run_dist(dict(BASE, strategy="fsdp", steps=1, start_step=3, load_ckpt=ck, dump_state=dump_path(d, "ref4")), world=2, workdir=d)
    ref = torch.load(dump_path(d, "ref4"))
    for world in (4, 1):
        dd = str(tmp_path / f"w{world}"); (tmp_path / f"w{world}").mkdir()
        strat = "fsdp" if world > 1 else "single"
        run_dist(dict(BASE, strategy=strat, steps=1, start_step=3, load_ckpt=ck, dump_state=dump_path(dd, "s")), world=world, workdir=dd)
        got = torch.load(dump_path(dd, "s"))
        diff = max(float((got[k] - ref[k]).abs().max()) for k in ref)
        assert diff < 1e-4, (world, diff)
    # and the step really changed the weights (the comparison is not between two identical untouched states)
    at3 = torch.load(dump_path(d, "at3"))
    assert max(float((at3[k] - ref[k]).abs().max()) for k in ref) > 1e-4


def test_loading_without_the_optimizer_state_would_give_different_weights(tmp_path):
    """Negative control: restart from the saved weights but with a FRESH optimizer. Step 4 must differ from the
    correct resume, proving the test above is sensitive to optimizer-state restoration."""
    ck = str(tmp_path / "ckpt"); d = str(tmp_path)
    run_dist(dict(BASE, strategy="fsdp", steps=3, save_ckpt=ck), world=2, workdir=d)
    run_dist(dict(BASE, strategy="fsdp", steps=1, start_step=3, load_ckpt=ck, dump_state=dump_path(d, "good")), world=2, workdir=d)
    run_dist(dict(BASE, strategy="fsdp", steps=1, start_step=3, load_ckpt=ck, load_model_only=True,
                  dump_state=dump_path(d, "fresh")), world=2, workdir=d)
    good, fresh = torch.load(dump_path(d, "good")), torch.load(dump_path(d, "fresh"))
    diff = max(float((good[k] - fresh[k]).abs().max()) for k in good)
    # a cold Adam step moves every weight by ~lr (3e-3), a warm one by less: the correct resume is far from the control,
    # and far above the 1e-4 tolerance the resharding test uses
    assert diff > 5e-4, diff


# ---------------------------------------------------------------- scaling report math
def fake(world, tps, gb=64, **kw):
    d = {"model": "small", "strategy": "fsdp", "mixed_precision": True, "activation_checkpointing": False, "device": "cuda",
         "global_batch": gb, "world": world, "tokens_per_s": tps, "tokens_per_s_per_device": tps / world, "step_time_s": 1.0,
         "mfu": 0.4, "peak_mem_gb": 20.0}
    d.update(kw)
    return d


def test_efficiency_definition():
    e = efficiency({1: 100.0, 2: 190.0, 4: 340.0, 8: 560.0})
    assert e[1] == 1.0 and e[2] == pytest.approx(0.95) and e[4] == pytest.approx(0.85) and e[8] == pytest.approx(0.70)
    e2 = efficiency({2: 100.0, 4: 180.0})  # relative to the smallest N, not to 1
    assert e2[4] == pytest.approx(0.9)


def test_strong_and_weak_grouping():
    strong = [fake(1, 100, gb=64), fake(2, 190, gb=64), fake(4, 340, gb=64)]
    rows = scaling_rows(strong, "strong")
    assert [r["gpus"] for r in rows] == [1, 2, 4] and rows[2]["efficiency"] == pytest.approx(0.85)
    # weak scaling: the global batch grows with N (16 per GPU); strong-mode grouping would NOT put these together
    weak = [fake(1, 100, gb=16), fake(2, 190, gb=32), fake(4, 340, gb=64)]
    assert len(scaling_rows(weak, "strong")) == 0
    wr = scaling_rows(weak, "weak")
    assert [r["gpus"] for r in wr] == [1, 2, 4] and wr[1]["efficiency"] == pytest.approx(0.95)
    # different strategies are separate series
    mixed = [fake(1, 100), fake(2, 150), fake(1, 100, strategy="ddp"), fake(2, 190, strategy="ddp")]
    eff = {(r["strategy"], r["gpus"]): r["efficiency"] for r in scaling_rows(mixed, "strong")}
    assert eff[("fsdp", 2)] == pytest.approx(0.75) and eff[("ddp", 2)] == pytest.approx(0.95)
    assert group_key(fake(2, 1), "weak") != group_key(fake(2, 1, gb=128), "weak")


def test_markdown_and_loading(tmp_path):
    import json

    for i, (n, t) in enumerate([(1, 100.0), (2, 180.0)]):
        (tmp_path / f"r{i}.json").write_text(json.dumps(fake(n, t)))
    (tmp_path / "junk.json").write_text(json.dumps({"no": "tokens_per_s"}))   # incomplete results are skipped
    rs = load_results(tmp_path)
    assert len(rs) == 2
    md = markdown(scaling_rows(rs, "strong"), "strong")
    assert "| fsdp |" in md and "90%" in md and "40.0" in md
