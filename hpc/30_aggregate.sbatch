#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-aggregate
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/30_aggregate.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Merge the array outputs (duplicate ids dropped, atomic write), then build the evidence graph.
"${PY[@]}" src/evidence_fusion.py --aggregate-only
"${PY[@]}" src/evidence_graph.py
"${PY[@]}" src/privacy.py export
