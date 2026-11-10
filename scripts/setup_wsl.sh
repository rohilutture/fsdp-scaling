#!/usr/bin/env bash
# Linux environment for the CPU/gloo correctness tests (FSDP2's backward reduce-scatter crashes on gloo under Windows,
# and the real multi-GPU target is Linux anyway). CPU-only PyTorch: ~200 MB, no GPU needed.
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/.../10-fsdp-scaling/scripts/setup_wsl.sh
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/local/bin
VENV=/root/fsdp-venv
if [ ! -d "$VENV" ]; then
  apt-get install -y -qq python3-venv >/dev/null 2>&1 || true
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install --quiet numpy pytest matplotlib pandas
"$VENV/bin/python" -c "import torch, torch.distributed as d; print('torch', torch.__version__, '| distributed', d.is_available(), '| gloo', d.is_gloo_available())"
