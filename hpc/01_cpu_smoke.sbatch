#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-cpu-smoke
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/01_cpu_smoke.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Offline end-to-end smoke test on synthetic fixtures (about 10 s on a laptop).
"${PY[@]}" src/smoke_test.py --workers "${SLURM_CPUS_PER_TASK:-2}" --device cpu
