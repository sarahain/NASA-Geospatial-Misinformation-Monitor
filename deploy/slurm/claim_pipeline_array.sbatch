#!/bin/bash
# Claim verification as a Slurm job array (CPU only). Each task processes one
# shard and appends to its own JSONL, so tasks never write the same file and a
# requeued/killed task resumes from its last checkpointed record.
#   sbatch deploy/slurm/claim_pipeline_array.sbatch [extra claim_pipeline.py args, e.g. --input FILE]
#   cat data/processed/claim_verification.shard*.jsonl > data/processed/claim_verification.jsonl
# Partition/account/QoS names at Kean are UNKNOWN: fill them in or remove the lines.
#SBATCH --job-name=claim-verify
#SBATCH --array=0-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --requeue
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# Python comes from the repo .venv, or from an Apptainer image when MONITOR_SIF is set:
#   MONITOR_SIF=$PWD/monitor.sif sbatch ...   (build: deploy/apptainer/monitor.def)
if [ -n "${MONITOR_SIF:-}" ]; then
  module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true   # module name UNKNOWN at Kean
  PY=(apptainer exec --bind "$PWD:/work" --pwd /work "$MONITOR_SIF" python)
else
  module load python 2>/dev/null || true          # module name UNKNOWN at Kean
  source .venv/bin/activate
  PY=(python)
fi
export NLP_DEVICE=cpu OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
N=${SLURM_ARRAY_TASK_COUNT:-4}; I=${SLURM_ARRAY_TASK_ID:-0}
"${PY[@]}" src/healthcheck.py --offline
# Compute nodes often lack outbound internet: USGS/FIRMS calls then fail and the
# pipeline records "Insufficient evidence" (never "Contradicted"). Prefer running
# ingestion on a node with internet first.
# All array tasks share one USGS quota (1,000 requests/hour per key or IP). On an
# exhausted quota the task exits (--no-wait-on-quota) instead of idling on an
# allocation; resubmit later and every shard resumes from its checkpoint.
/usr/bin/time -v "${PY[@]}" src/claim_pipeline.py --shard "$I" --num-shards "$N" \
    --output "data/processed/claim_verification.shard${I}.jsonl" --no-wait-on-quota "$@"
