"""Turn a directory of result JSONs (from fsdp_lab.train) into scaling tables and plots.

    python -m fsdp_lab.report results/ --out results/scaling.md

Definitions (stated explicitly because they are easy to get subtly wrong):
  throughput      = global tokens per second (median step time over the measured steps)
  strong scaling  = FIXED global batch, more GPUs;  efficiency(N) = (tput(N) / tput(N0)) / (N / N0)   (N0 = smallest N)
  weak scaling    = FIXED per-GPU batch (global batch grows with N); same formula
  MFU             = useful model FLOPs per second / (N * peak FLOP/s), only when --peak-tflops was supplied
Rows are grouped by (model, strategy, mixed_precision, activation_checkpointing, device, global batch per GPU or total).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_results(path: str | Path) -> list[dict]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.json"))
    out = []
    for f in files:
        d = json.loads(f.read_text())
        if "tokens_per_s" in d:
            out.append(d)
    return out


def efficiency(tputs: dict[int, float]) -> dict[int, float]:
    """tputs: {n_gpus: tokens/s} -> {n_gpus: efficiency vs the smallest n}."""
    n0 = min(tputs)
    return {n: (t / tputs[n0]) / (n / n0) for n, t in sorted(tputs.items())}


def group_key(r: dict, mode: str) -> tuple:
    batch = r["global_batch"] if mode == "strong" else r["global_batch"] // r["world"]
    return (r["model"], r["strategy"], r["mixed_precision"], r["activation_checkpointing"], r["device"], batch)


def scaling_rows(results: list[dict], mode: str = "strong") -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        groups[group_key(r, mode)].append(r)
    rows = []
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        by_n = {r["world"]: r for r in rs}
        if len(by_n) < 2:
            continue
        eff = efficiency({n: r["tokens_per_s"] for n, r in by_n.items()})
        for n in sorted(by_n):
            r = by_n[n]
            rows.append({"model": key[0], "strategy": key[1], "mp": key[2], "ac": key[3], "device": key[4],
                         "batch": key[5], "gpus": n, "tokens_per_s": r["tokens_per_s"], "per_gpu": r["tokens_per_s_per_device"],
                         "efficiency": eff[n], "mfu": r.get("mfu"), "peak_mem_gb": r.get("peak_mem_gb"),
                         "step_time_s": r["step_time_s"]})
    return rows


def markdown(rows: list[dict], mode: str) -> str:
    lines = [f"### {mode} scaling", "", "| model | strategy | bf16 | ckpt | batch | GPUs | tokens/s | per GPU | efficiency | MFU | peak mem GiB |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    f = lambda v, fmt: "-" if v is None else format(v, fmt)  # noqa: E731
    for r in rows:
        lines.append(f"| {r['model']} | {r['strategy']} | {r['mp']} | {r['ac']} | {r['batch']} | {r['gpus']} | {r['tokens_per_s']:.0f} | "
                     f"{r['per_gpu']:.0f} | {r['efficiency'] * 100:.0f}% | {f(r['mfu'] and r['mfu'] * 100, '.1f')} | {f(r['peak_mem_gb'], '.1f')} |")
    return "\n".join(lines)


def plot(rows: list[dict], path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4))
    series = defaultdict(list)
    for r in rows:
        series[(r["model"], r["strategy"], r["mp"], r["ac"])].append((r["gpus"], r["efficiency"] * 100))
    for k, pts in series.items():
        pts.sort()
        ax.plot(*zip(*pts), marker="o", label=f"{k[1]}{' +bf16' if k[2] else ''}{' +ckpt' if k[3] else ''}")
    ax.axhline(100, color="k", lw=0.8, ls="--")
    ax.set_xlabel("GPUs"); ax.set_ylabel("scaling efficiency (%)"); ax.set_xscale("log", base=2); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--mode", choices=["strong", "weak"], default="strong")
    ap.add_argument("--out")
    ap.add_argument("--plot")
    a = ap.parse_args()
    rows = scaling_rows(load_results(a.results), a.mode)
    md = markdown(rows, a.mode)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")
    if a.plot and rows:
        plot(rows, a.plot)


if __name__ == "__main__":
    main()
