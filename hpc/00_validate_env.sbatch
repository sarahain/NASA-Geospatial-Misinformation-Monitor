#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-validate
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/00_validate_env.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Environment validation: imports, spaCy model, writable directories, devices. No network.
"${PY[@]}" src/healthcheck.py --offline
"${PY[@]}" -c "import sys; sys.path.insert(0, \"src\"); import device, json; print(json.dumps(device.hardware_summary(), indent=2))"
