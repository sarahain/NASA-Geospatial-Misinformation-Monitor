#!/bin/bash
# Claim verification as a Slurm job array (CPU only). Each task processes one
# shard and appends to its own JSONL, so tasks never write the same file and a
# requeued/killed task resumes from its last checkpointed record.
#   sbatch deploy/slurm/claim_pipeline_array.sbatch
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
module load python 2>/dev/null || true          # module name UNKNOWN at Kean
source .venv/bin/activate
export NLP_DEVICE=cpu OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
N=${SLURM_ARRAY_TASK_COUNT:-4}; I=${SLURM_ARRAY_TASK_ID:-0}
python src/healthcheck.py --offline
# Compute nodes often lack outbound internet: USGS/FIRMS calls then fail and the
# pipeline records "Insufficient evidence" with source_status=network_error
# (never "Contradicted"). Prefer running ingestion on a node with internet first.
/usr/bin/time -v python src/claim_pipeline.py --shard "$I" --num-shards "$N" \
    --output "data/processed/claim_verification.shard${I}.jsonl"
