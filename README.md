# FSDP scaling study: data-parallel training from 1 to N GPUs

Status: **the training harness is built and its correctness is verified (40 tests, multi-process, CPU). No GPU
scaling numbers exist yet: the GPU was busy and this machine has one GPU, and the interesting measurements need a
multi-GPU Linux box.** Do not quote any throughput, efficiency, MFU, or memory-per-GPU figure from this project.

## Single-GPU baseline (measured, one RTX 5090, bf16 autocast, batch 8 x 1024 tokens, 15 timed steps)

| Model | Params | Tokens/s | Step time (median) | Peak memory | MFU* |
|---|---|---|---|---|---|
| small | 86.5M | 191k | 42.8 ms | 3.8 GB | 57% |
| medium | 304M | 61k | 133 ms | 10.9 GB | 62% |

\*MFU assumes a 209.5 TFLOP/s dense bf16 peak that I took from memory of the spec sheet and have not verified;
treat the MFU column as provisional until the peak is confirmed. Step-time spread was under 2% (min to max). This is
the 1-GPU anchor only: multi-GPU scaling is still unmeasured.

## What it does

A small GPT-style decoder (`fsdp_lab/model.py`, presets from 87M to 2.5B parameters) trained on synthetic token data
under five strategies (`fsdp_lab/parallel.py`):

| Strategy | What each rank stores | Communication |
|---|---|---|
| `single` | everything | none |
| `ddp` | everything (params, grads, Adam state) | all-reduce gradients |
| `fsdp` | 1/N of params, grads and Adam state (ZeRO-3) | all-gather per block (forward and backward), reduce-scatter grads |
| `fsdp_grad_op` | 1/N of state, but params stay gathered after forward (ZeRO-2 style) | less all-gather, more memory |
| `hsdp` | shard within a group, replicate across groups | all-gathers stay inside the group |

Options: bf16 mixed precision (fp32 master weights and fp32 gradient reduction), per-block activation checkpointing,
gradient accumulation, meta-device initialization for models too large to build unsharded, and DCP checkpointing that
reshards across world sizes. `fsdp_lab/train.py` is both the test target and the benchmark;
`fsdp_lab/sweep.py` generates the `torchrun` sweep for a GPU box and `fsdp_lab/report.py` turns results into scaling
tables with explicit definitions (strong vs weak scaling, efficiency, MFU).

## What is verified (40 tests, CPU, gloo, 2 to 4 processes)

- **Distributed training is numerically the same as single-process training.** With identical init and the same global
  batches, DDP, FSDP (2 and 4 ranks), the ZeRO-2 variant, HSDP on a 2x2 mesh, gradient accumulation and activation
  checkpointing all reproduce the single-process losses and final weights. Measured differences: at most 1.4e-6 in loss
  and 6e-6 in weights (summation-order noise that Adam carries along). A controlled bug (training on half the data)
  differs by 0.15 in loss and 2.9e-2 in weights, about 5,000x above the noise; the test tolerances (1e-4) sit about
  20x above noise and 290x below a real bug. A different seed does not match, so the check is not vacuous.
- **Sharding is real.** Each rank stores exactly 1/N of the parameters (1/shard-group for HSDP, all of them for DDP),
  and the AdamW state is sharded identically (exactly 2 elements per parameter element). The measured persistent
  state per rank matches the analytic memory model (`fsdp_lab/estimate.py`, 16 bytes per parameter in fp32) exactly.
- **Checkpoints reshard.** Training 3 steps on 2 ranks and saving, then resuming on 4 ranks and on 1 rank, reproduces
  the 2-rank result; a negative control that restores weights but not the optimizer state gives different weights,
  so the test is sensitive to optimizer-state resharding.
- bf16 FSDP trains and stays close to fp32; meta-device initialization trains and shards; the model is causal;
  parameter-count and FLOP formulas match the real module; activation checkpointing gives identical gradients; the
  report's efficiency/grouping math and the sweep planner (including rejecting a batch that does not divide evenly) are tested.

Bugs the tests found in the harness: with `torchrun --nproc_per_node=1`, `ddp`/`fsdp`/`hsdp` would have crashed (no
process group at world size 1), which would have left every scaling series without its 1-GPU anchor; the 1-GPU point
is now the plain single-device run (the no-communication baseline) and keeps the requested strategy name so it joins
the right series. Test-side: a 1e-5 tolerance only 1.6x above measured noise (flaky), a wrong parameter-count
expectation, and a poorly built negative control.

## Why the tests run in WSL, not on Windows

FSDP2's backward pass (a reduce-scatter) **crashes natively** (access violation) under PyTorch's gloo backend on
Windows, while the forward all-gather works; on Linux the same code runs cleanly. NCCL, which real multi-GPU training
uses, does not exist on Windows at all. Run the tests with:

```bash
bash scripts/setup_wsl.sh                                  # CPU-only PyTorch in a WSL venv (~200 MB)
bash scripts/wsl_run.sh python -m pytest -q                # 40 tests, about 90 s
```

## What needs a multi-GPU Linux machine (not done)

```bash
pip install -r requirements-gpu.txt                          # torch >= 2.6 for FSDP2
python -m fsdp_lab.sweep --gpus 8 --model medium --peak-tflops <dense bf16 peak of YOUR GPU> > scripts/run_sweep.sh
bash scripts/run_sweep.sh
python -m fsdp_lab.report results/ --mode strong --out results/strong.md --plot results/strong.png
python -m fsdp_lab.report results/ --mode weak   --out results/weak.md
```

The sweep covers strong scaling (fixed global batch), weak scaling (fixed per-GPU batch), HSDP shard sizes, and a
memory-frontier probe in which an out-of-memory failure is recorded as a result. Renting GPUs costs real money:
decide the budget first (a 4 to 8 GPU box for an hour or two is typically enough for this sweep; check current prices),
and shut it down afterwards. A single-GPU baseline can also be taken locally once the GPU is free:
`python -m fsdp_lab.train --strategy single --model small --global-batch 8 --mixed-precision` in the Windows venv.

## What to measure and what to be careful about

- **Hypotheses to test, not results:** FSDP's efficiency should fall below DDP's for small models (all-gather overhead
  is not hidden by compute) and approach it as the model grows; FSDP should fit models DDP cannot; activation
  checkpointing should cost roughly a third more compute for much less activation memory; HSDP should help once the
  job spans nodes. On consumer GPUs without NVLink the interconnect (PCIe) will dominate. Any of these can be wrong.
- Efficiency is `(tput(N) / tput(N0)) / (N / N0)`; **strong** scaling holds the global batch fixed and weak scaling
  holds the per-GPU batch fixed; never mix them in one table. Throughput is the median step time over measured steps
  after warmup.
- MFU counts useful model FLOPs only (6 x matmul params + attention; recomputation from checkpointing is not counted)
  against the peak you supply; it is meaningless without a correct peak.
- Synthetic data means loss values say nothing about model quality; this project measures systems behaviour.
- Single runs; repeat before quoting small differences.

## Phrasing rules

- Safe now: "built an FSDP2/DDP/HSDP training harness and verified it numerically against single-process training,
  verified sharding of parameters and optimizer state, and checkpoint resharding across world sizes (multi-process
  CPU tests)". Do not claim scaling efficiency or throughput until the GPU sweep has run, and name the hardware and
  interconnect when it has.
