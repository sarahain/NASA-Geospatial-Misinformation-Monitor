#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-evaluate
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/40_evaluate.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Ablation experiments A-G, holdout splits and reviewer agreement. Offline.
"${PY[@]}" src/scientific_eval.py experiments
"${PY[@]}" src/scientific_eval.py splits
"${PY[@]}" src/scientific_eval.py agreement
"${PY[@]}" src/manifest.py
