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
source .venv/bin/activate
for R in "New Jersey" "New York City area"; do
  python src/ingest_jobs.py usgs-continuous --region "$R" || true
done
python src/ingest_jobs.py firms --region California --days 1 || true
python src/ingest_jobs.py status
