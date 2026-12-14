#!/bin/bash
# STATUS: UNVERIFIED on the university HPC. Executed locally on macOS (see hpc/README.md).
#
# CPU run of the unified pipeline without a scheduler (login node test, workstation, laptop).
#   bash hpc/run_cpu.sh                         # demo profile
#   PROFILE=research WORKERS=8 bash hpc/run_cpu.sh
# Resumable: re-running continues from the checkpoints in $DATA_DIR/processed/pipeline/<profile>/.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
PROFILE="${PROFILE:-demo}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-2}}"
"${PY[@]}" hpc/verify_env.py --offline
"${PY[@]}" src/pipeline.py --profile "$PROFILE" --workers "$WORKERS" --device cpu "$@" \
  2> >(tee -a "$LOG_DIR/pipeline_${PROFILE}_cpu.log" >&2)
