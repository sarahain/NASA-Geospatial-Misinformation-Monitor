#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
# Sourced by every job script: site settings, software environment, directories.
# Works without cluster.env (laptop / VM) by falling back to defaults.
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HPC_DIR/cluster.env" ]; then set -a; . "$HPC_DIR/cluster.env"; set +a; fi

PROJECT_DIR="${PROJECT_DIR:-$(dirname "$HPC_DIR")}"
export MONITOR_DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
export MONITOR_SCRATCH_DIR="${SCRATCH_DIR:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}}"
export MONITOR_OUTPUT_DIR="${MONITOR_OUTPUT_DIR:-$PROJECT_DIR}"
export HF_HOME="${HF_HOME:-$MONITOR_DATA_DIR/cache/hf}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
mkdir -p "$LOG_DIR" "$MONITOR_SCRATCH_DIR"
cd "$PROJECT_DIR"

# Compute nodes are assumed to have no internet: models and API responses must
# already be cached (hpc/download_data.sh). Set MONITOR_ONLINE=1 to override.
if [ "${MONITOR_ONLINE:-0}" != "1" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

if [ -n "${MODULES:-}" ] && command -v module >/dev/null 2>&1; then
  for m in $MODULES; do module load "$m"; done
fi
if [ -n "${MONITOR_SIF:-}" ]; then
  GPU_FLAG=""; if command -v nvidia-smi >/dev/null 2>&1; then GPU_FLAG="--nv"; fi
  PY=(apptainer exec $GPU_FLAG --bind "$PROJECT_DIR:/work" --pwd /work "$MONITOR_SIF" python)
else
  VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
  if [ -f "$VENV_DIR/bin/activate" ]; then . "$VENV_DIR/bin/activate"; fi
  PY=(python)
fi
echo "[common] host=$(hostname) job=${SLURM_JOB_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-n/a} data=$MONITOR_DATA_DIR scratch=$MONITOR_SCRATCH_DIR"
