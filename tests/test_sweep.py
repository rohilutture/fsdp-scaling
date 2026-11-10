import pytest

from fsdp_lab.sweep import gpu_counts, plan, to_bash, to_command


def test_gpu_counts():
    assert gpu_counts(1) == [1] and gpu_counts(8) == [1, 2, 4, 8] and gpu_counts(6) == [1, 2, 4]


def make(**kw):
    base = dict(max_gpus=8, model="medium", strong_batch=64, per_gpu_batch=8, steps=30, warmup=8, peak_tflops=500.0,
                memory_models=["large", "xl"], memory_micro_batch=2)
    base.update(kw)
    return plan(**base)


def test_plan_covers_every_experiment_and_names_are_unique():
    cmds = make()
    names = [c["name"] for c in cmds]
    assert len(names) == len(set(names))
    assert sum(n.startswith("strong_") for n in names) == 4 * 4 + 2        # 4 variants x 4 GPU counts + 2 HSDP shard sizes
    assert sum(n.startswith("weak_") for n in names) == 4 * 4
    assert sum(n.startswith("memory_") for n in names) == 2 * 2            # 2 models x {ddp, fsdp}
    assert {c["n"] for c in cmds if c["name"].startswith("strong_medium_fsdp_bf16_ckpt")} == {1, 2, 4, 8}


def test_strong_scaling_keeps_the_global_batch_fixed_and_weak_scaling_keeps_the_per_gpu_batch_fixed():
    cmds = {c["name"]: c for c in make()}
    assert {cmds[f"strong_medium_fsdp_{n}gpu"]["args"]["global_batch"] for n in (1, 2, 4, 8)} == {64}
    assert [cmds[f"weak_medium_fsdp_{n}gpu"]["args"]["global_batch"] // n for n in (1, 2, 4, 8)] == [8, 8, 8, 8]


def test_indivisible_strong_batch_is_rejected_up_front():
    with pytest.raises(ValueError, match="not divisible"):
        make(strong_batch=60)  # 60 % 8 != 0: would silently drop data


def test_command_rendering_and_oom_handling():
    cmds = {c["name"]: c for c in make()}
    c = to_command(cmds["strong_medium_fsdp_bf16_ckpt_4gpu"])
    assert c.startswith("torchrun --standalone --nproc_per_node=4 -m fsdp_lab.train")
    assert "--strategy=fsdp" in c and "--mixed-precision" in c and "--activation-checkpointing" in c
    assert "--peak-tflops=500.0" in c and "--out=results/strong_medium_fsdp_bf16_ckpt_4gpu.json" in c
    assert "--meta-init" in to_command(cmds["memory_large_fsdp_bf16_ckpt_8gpu"])
    assert "--meta-init" not in to_command(cmds["memory_large_ddp_bf16_ckpt_8gpu"])
    sh = to_bash(make())
    assert sh.startswith("#!/usr/bin/env bash")
    # OOM cases are recorded, scaling cases just log a failure; and no command is left without error handling
    assert ".failed" in sh and sh.count("||") == len(make())
