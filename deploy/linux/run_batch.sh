#!/usr/bin/env bash
# Restartable batch run for a VM / cron / interactive node. Every step is
# idempotent: re-running continues where it stopped (checkpoint = output files).
#   bash deploy/linux/run_batch.sh [--limit N] [--region "New Jersey"]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}; LIMIT=""; REGION="New Jersey"
while [[ $# -gt 0 ]]; do case "$1" in --limit) LIMIT="--limit $2"; shift;; --region) REGION="$2"; shift;; esac; shift; done
mkdir -p logs
LOG="logs/batch_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  echo "== healthcheck"; $PY src/healthcheck.py --offline
  echo "== USGS stations/continuous/daily ($REGION)"
  $PY src/ingest_jobs.py usgs-stations --region "$REGION" || true
  $PY src/ingest_jobs.py usgs-continuous --region "$REGION" || true
  $PY src/ingest_jobs.py usgs-daily --region "$REGION" || true
  echo "== FIRMS (skipped automatically without FIRMS_MAP_KEY)"
  $PY src/ingest_jobs.py firms --region California --days 1 || true
  echo "== claim verification"
  /usr/bin/time -v $PY src/claim_pipeline.py $LIMIT 2>&1 || $PY src/claim_pipeline.py $LIMIT
  if [[ -n "${DATABASE_URL:-}" ]]; then echo "== PostGIS"; $PY src/db_store.py migrate; $PY src/db_store.py load-live; $PY src/db_store.py load-verification; fi
} 2>&1 | tee "$LOG"
echo "log: $LOG"
