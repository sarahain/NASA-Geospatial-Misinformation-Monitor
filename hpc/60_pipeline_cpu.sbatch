#!/bin/bash
#SBATCH --job-name=monitor-pipeline
#SBATCH --output=logs/%x_%j.out
#SBATCH --requeue
# STATUS: UNVERIFIED. Prepared without access to the university cluster; never submitted.
# Partition, account, CPUs, memory and time are passed on the sbatch command line
# (hpc/submit_pipeline.sh builds them from hpc/cluster.env), e.g.
#   sbatch --partition=<ASK> --account=<ASK> --cpus-per-task=8 --mem=8G --time=01:00:00 hpc/60_pipeline_cpu.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Unified pipeline on CPU. Offline: uses cached geocodes and stored historical evidence.
# Requeue-safe: finished records are skipped on restart.
"${PY[@]}" hpc/verify_env.py --offline
"${PY[@]}" src/pipeline.py --profile "${PROFILE:-research}" --workers "${SLURM_CPUS_PER_TASK:-4}" --device cpu "$@"
