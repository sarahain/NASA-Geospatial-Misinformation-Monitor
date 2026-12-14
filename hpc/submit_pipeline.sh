#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
# Submit the full pipeline as dependent Slurm jobs:
#
#   validate -> cpu smoke -> [nlp batch (GPU)] -> fusion array -> aggregate -> evaluate
#
#   bash hpc/submit_pipeline.sh --dry-run     # print the sbatch commands only
#   bash hpc/submit_pipeline.sh               # submit (needs hpc/cluster.env)
#   bash hpc/submit_pipeline.sh --with-gpu    # include the GPU NLP job
#
# Run hpc/download_data.sh first on a node with internet.
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY=0; GPU=0
for arg in "$@"; do case "$arg" in --dry-run) DRY=1;; --with-gpu) GPU=1;; *) echo "unknown option $arg"; exit 2;; esac; done
if [ -f "$HPC_DIR/cluster.env" ]; then set -a; . "$HPC_DIR/cluster.env"; set +a
elif [ "$DRY" = 0 ]; then echo "hpc/cluster.env not found: copy hpc/cluster.env.example and fill it in"; exit 2; fi
PROJECT_DIR="${PROJECT_DIR:-$(dirname "$HPC_DIR")}"; LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
cd "$PROJECT_DIR"; mkdir -p "$LOG_DIR"

COMMON=(--chdir="$PROJECT_DIR" --export=ALL,HPC_DIR="$HPC_DIR")
[ -n "${SLURM_ACCOUNT:-}" ] && COMMON+=(--account="$SLURM_ACCOUNT")
[ -n "${SLURM_QOS:-}" ] && COMMON+=(--qos="$SLURM_QOS")
CPU=("${COMMON[@]}" --cpus-per-task="${CPUS:-4}" --mem="${MEM:-8G}" --time="${TIME:-02:00:00}")
[ -n "${SLURM_PARTITION:-}" ] && CPU+=(--partition="$SLURM_PARTITION")
GPUOPT=("${COMMON[@]}" --cpus-per-task="${GPU_CPUS:-4}" --mem="${GPU_MEM:-16G}" --time="${GPU_TIME:-01:00:00}")
[ -n "${SLURM_GPU_PARTITION:-}" ] && GPUOPT+=(--partition="$SLURM_GPU_PARTITION")
[ -n "${GPU_REQUEST:-}" ] && GPUOPT+=($GPU_REQUEST)
N="${ARRAY_TASKS:-8}"

submit() {  # submit <dependency-or-empty> <sbatch args...>; prints the job id
  local dep="$1"; shift
  local cmd=(sbatch --parsable)
  [ -n "$dep" ] && cmd+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  cmd+=("$@")
  if [ "$DRY" = 1 ]; then echo "${cmd[*]}" >&2; basename "${cmd[${#cmd[@]}-1]}" .sbatch | sed 's/^/<jobid:/; s/$/>/'
  else "${cmd[@]}" | cut -d';' -f1; fi
}
export ARRAY_TASKS="$N"
J=$(submit "" "${CPU[@]}" --output="$LOG_DIR/%x_%j.out" hpc/00_validate_env.sbatch)
J=$(submit "$J" "${CPU[@]}" --output="$LOG_DIR/%x_%j.out" hpc/01_cpu_smoke.sbatch)
if [ "$GPU" = 1 ]; then
  J=$(submit "$J" "${GPUOPT[@]}" --output="$LOG_DIR/%x_%j.out" hpc/10_nlp_batch.sbatch)
fi
J=$(submit "$J" "${CPU[@]}" --array="0-$((N - 1))%${ARRAY_CONCURRENCY:-4}" \
      --output="$LOG_DIR/%x_%A_%a.out" hpc/20_fusion_array.sbatch)
J=$(submit "$J" "${CPU[@]}" --output="$LOG_DIR/%x_%j.out" hpc/30_aggregate.sbatch)
J=$(submit "$J" "${CPU[@]}" --output="$LOG_DIR/%x_%j.out" hpc/40_evaluate.sbatch)
echo "last job: $J   (watch with: squeue -u \$USER)"
