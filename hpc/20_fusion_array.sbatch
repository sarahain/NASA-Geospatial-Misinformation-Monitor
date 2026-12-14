#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-fusion
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --requeue
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/20_fusion_array.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Evidence fusion as an array job: task i processes partition i and writes only
# data/processed/fusion_parts/part-000i.jsonl. Offline; restartable (finished records are skipped).
N="${ARRAY_TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
"${PY[@]}" src/evidence_fusion.py --partitions "$N" --partition-index "${SLURM_ARRAY_TASK_ID:-0}"
