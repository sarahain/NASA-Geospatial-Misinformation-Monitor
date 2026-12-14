#!/bin/bash
# STATUS: UNVERIFIED on the university HPC. Run locally on macOS only (see hpc/README.md).
#
# Create the Python environment on a login node or workstation.
#   bash hpc/setup_env.sh            # CPU environment
#   bash hpc/setup_env.sh --gpu      # adds PyTorch + transformers (set TORCH_INDEX_URL for the site's CUDA build)
#
# Site settings come from hpc/cluster.env (MODULES, VENV_DIR, PROJECT_DIR). Nothing
# is assumed about module names: if MODULES is empty, the python3 on PATH is used.
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HPC_DIR/cluster.env" ]; then set -a; . "$HPC_DIR/cluster.env"; set +a; fi
PROJECT_DIR="${PROJECT_DIR:-$(dirname "$HPC_DIR")}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
GPU=0
for arg in "$@"; do case "$arg" in --gpu) GPU=1;; *) echo "unknown option $arg"; exit 2;; esac; done
cd "$PROJECT_DIR"

if [ -n "${MODULES:-}" ] && command -v module >/dev/null 2>&1; then
  for m in $MODULES; do module load "$m"; done
fi
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is required"'
[ -d "$VENV_DIR" ] || "$PY" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel
"$VENV_DIR/bin/python" -m pip install -r hpc/requirements-hpc-cpu.txt
"$VENV_DIR/bin/python" -m spacy download en_core_web_sm
if [ "$GPU" = 1 ]; then
  # The CUDA build must match the node's driver. Ask the administrators, then e.g.
  #   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 bash hpc/setup_env.sh --gpu
  if [ -n "${TORCH_INDEX_URL:-}" ]; then
    "$VENV_DIR/bin/python" -m pip install torch --index-url "$TORCH_INDEX_URL"
  else
    "$VENV_DIR/bin/python" -m pip install torch
  fi
  "$VENV_DIR/bin/python" -m pip install -r hpc/requirements-hpc-gpu.txt
fi
"$VENV_DIR/bin/python" -m pip freeze > "$PROJECT_DIR/requirements-lock-$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m).txt"
mkdir -p logs data/cache data/processed results
if [ ! -f .env ]; then cp .env.example .env; chmod 600 .env; echo "Created .env (mode 600). Add API keys there; never on a command line."; fi
chmod 600 .env
"$VENV_DIR/bin/python" hpc/verify_env.py --offline || true
echo "Environment ready: $VENV_DIR"
