#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-benchmark
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/50_benchmark.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# CPU scaling benchmark (and GPU throughput when the job has a GPU). Results: benchmarks/results/.
"${PY[@]}" benchmarks/run_benchmarks.py --label "${BENCH_LABEL:-hpc-${SLURM_JOB_PARTITION:-node}}" --workers 1 2 4 8 16 32 "$@"
