#!/bin/bash
# One-shot USGS + FIRMS ingestion. Needs outbound HTTPS (api.waterdata.usgs.gov,
# firms.modaps.eosdis.nasa.gov). If compute nodes have no internet, run the same
# commands on a login/data-transfer node or a VM cron instead (policy UNKNOWN).
# Schedule recurring runs with scrontab if the site enables it, e.g.:
#   */30 * * * * sbatch deploy/slurm/ingest_usgs.sbatch
#SBATCH --job-name=ingest-usgs
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=CHANGE_ME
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
for R in "New Jersey" "New York City area"; do
  "${PY[@]}" src/ingest_jobs.py usgs-continuous --region "$R" || true
done
"${PY[@]}" src/ingest_jobs.py firms --region California --days 1 || true
"${PY[@]}" src/ingest_jobs.py status
