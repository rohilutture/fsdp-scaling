#!/usr/bin/env bash
# Run a command inside the WSL venv from the project root.   bash scripts/wsl_run.sh python3 scratch_probe.py fsdp
export PATH=/root/fsdp-venv/bin:/usr/bin:/bin:/usr/local/bin
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH=.
export GLOO_SOCKET_IFNAME=lo
exec "$@"
