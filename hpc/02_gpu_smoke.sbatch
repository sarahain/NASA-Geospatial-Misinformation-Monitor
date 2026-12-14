#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-gpu-smoke
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/02_gpu_smoke.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# GPU smoke test: fails loudly if no CUDA device is visible to PyTorch.
nvidia-smi
"${PY[@]}" src/smoke_test.py --workers 2 --device cuda
"${PY[@]}" benchmarks/run_benchmarks.py --quick --only embedding --label "gpu-smoke-${SLURM_JOB_ID:-local}"
