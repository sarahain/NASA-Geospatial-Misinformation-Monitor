#!/usr/bin/env bash
# Create a CPU-only Python environment on a Linux VM, login node or workstation.
# Usage: bash deploy/linux/setup_env.sh [--gpu] [--venv PATH]
# Does not need root. On clusters with environment modules, load a Python >= 3.10
# first (e.g. `module load python/3.11` -- the module name at Kean is UNKNOWN).
set -euo pipefail
cd "$(dirname "$0")/../.."
VENV=.venv; GPU=0
while [[ $# -gt 0 ]]; do case "$1" in --gpu) GPU=1;; --venv) VENV="$2"; shift;; esac; shift; done
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip wheel
"$VENV/bin/pip" install -r requirements-core.txt
"$VENV/bin/python" -m spacy download en_core_web_sm
if [[ $GPU == 1 ]]; then
  "$VENV/bin/pip" install -r requirements-gpu.txt
else
  "$VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu || echo "torch (CPU) optional - skipped"
  "$VENV/bin/pip" install transformers || true
fi
"$VENV/bin/pip" freeze > requirements-lock.txt
mkdir -p logs data/cache data/live
[[ -f .env ]] || { cp .env.example .env; chmod 600 .env; echo "Created .env (chmod 600) - fill in keys."; }
"$VENV/bin/python" src/healthcheck.py --offline || true
echo "Done. Activate with: source $VENV/bin/activate"
