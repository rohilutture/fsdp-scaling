"""Multi-process (CPU, gloo) tests that distributed training does what single-process training does.

The strongest check available without a GPU cluster: the same global batches, the same init, the same optimizer, so
DDP / FSDP / HSDP over 2 or 4 processes must reproduce the single-process losses and final weights (fp32, so only
floating-point summation-order noise is allowed).
"""
import pytest
import torch
from dist_utils import dump_path, run_dist

BASE = {"model": "tiny", "global_batch": 8, "steps": 5, "warmup": 0, "lr": 3e-3, "seed": 0}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("base"))
    r = run_dist(dict(BASE, strategy="single", dump_state=dump_path(d, "state")), world=1, workdir=d)
    return r, torch.load(dump_path(d, "state"))


def max_diff(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


@pytest.mark.parametrize("strategy,world,extra", [
    ("ddp", 2, {}),
    ("fsdp", 2, {}),
    ("fsdp", 4, {}),
    ("fsdp_grad_op", 2, {}),
    ("hsdp", 4, {"shard_size": 2}),
    ("fsdp", 2, {"accum": 2}),                              # gradient accumulation across micro-batches
    ("fsdp", 2, {"activation_checkpointing": True}),
])
def test_matches_single_process(baseline, tmp_path, strategy, world, extra):
    ref, ref_state = baseline
    d = str(tmp_path)
    r = run_dist(dict(BASE, strategy=strategy, dump_state=dump_path(d, "s"), **extra), world=world, workdir=d)
    assert r["world"] == world and r["strategy"] == strategy
    losses_diff = max(abs(a - b) for a, b in zip(r["losses"], ref["losses"]))
    state_diff = max_diff(torch.load(dump_path(d, "s")), ref_state)
    # Measured: honest distributed runs differ from the baseline by <= 1.4e-6 (loss) and <= 6e-6 (weights), which is
    # summation-order noise that Adam carries into the weights. A real bug (training on half the data) differs by
    # 0.15 (loss) and 2.9e-2 (weights). The 1e-4 tolerances sit ~20x above the noise and 290-1500x below a real bug.
    assert losses_diff < 1e-4, (strategy, world, extra, losses_diff, r["losses"], ref["losses"])
    assert state_diff < 1e-4, (strategy, world, extra, state_diff)
    assert r["losses"][-1] < r["losses"][0]


@pytest.mark.parametrize("strategy", ["ddp", "fsdp", "hsdp"])
def test_single_rank_runs_of_distributed_strategies_work_and_report_the_requested_name(baseline, tmp_path, strategy):
    """Every scaling series needs a 1-GPU point; torchrun --nproc_per_node=1 must not crash for ddp/fsdp/hsdp."""
    ref, _ = baseline
    r = run_dist(dict(BASE, strategy=strategy), world=1, workdir=str(tmp_path))
    assert r["strategy"] == strategy and r["strategy_effective"] == "single" and r["world"] == 1
    assert max(abs(a - b) for a, b in zip(r["losses"], ref["losses"])) < 1e-5


def test_baseline_actually_trains_so_the_equivalence_is_not_vacuous(baseline):
    ref, ref_state = baseline
    assert ref["losses"][-1] < ref["losses"][0] - 0.05
    assert any(float(v.abs().sum()) > 0 for v in ref_state.values())


def test_wrong_strategy_would_be_caught():
    """Sanity check on the check: a different seed (different init AND data) must NOT match the baseline."""
    import tempfile

    d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    a = run_dist(dict(BASE, strategy="single", dump_state=dump_path(d1, "s")), world=1, workdir=d1)
    b = run_dist(dict(BASE, strategy="single", seed=1, dump_state=dump_path(d2, "s")), world=1, workdir=d2)
    assert max_diff(torch.load(dump_path(d1, "s")), torch.load(dump_path(d2, "s"))) > 1e-3
    assert abs(a["losses"][0] - b["losses"][0]) > 1e-4 or abs(a["losses"][-1] - b["losses"][-1]) > 1e-4


def test_bf16_mixed_precision_fsdp_trains_and_stays_close_to_fp32(baseline, tmp_path):
    ref, _ = baseline
    r = run_dist(dict(BASE, strategy="fsdp", mixed_precision=True), world=2, workdir=str(tmp_path))
    assert all(map(lambda v: v == v, r["losses"]))                      # finite
    assert r["losses"][-1] < r["losses"][0]
    assert abs(r["losses"][0] - ref["losses"][0]) < 0.05               # bf16 forward is close to fp32 at the first step


def test_meta_device_init_trains_and_shards(tmp_path):
    r = run_dist(dict(BASE, strategy="fsdp", meta_init=True, steps=30, warmup=0), world=2, workdir=str(tmp_path))
    assert r["local_param_numel"] * 2 == r["total_param_numel"]
    assert r["losses"][-1] < 0.8 * r["losses"][0]
