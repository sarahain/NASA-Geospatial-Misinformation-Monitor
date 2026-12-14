#!/bin/bash
# STATUS: UNVERIFIED. Never run against the university cluster.
#
# Copy the private research data to the cluster over SSH. Run on the laptop, connected to the
# university VPN, after the administrators confirm the login host and the project directory.
#   HPC_USER=<your id> HPC_HOST=<login host> HPC_PROJECT_DIR=<path on cluster> bash hpc/transfer_data.sh          # dry run
#   HPC_USER=... HPC_HOST=... HPC_PROJECT_DIR=... bash hpc/transfer_data.sh --go                                   # copy
#
# Uses your normal SSH authentication (password, key or two-factor prompt). It does not store
# credentials and does not copy .env: create .env on the cluster by hand (chmod 600).
set -euo pipefail
: "${HPC_USER:?set HPC_USER (university account id)}"
: "${HPC_HOST:?set HPC_HOST (login or data-transfer node; ask the HPC administrators)}"
: "${HPC_PROJECT_DIR:?set HPC_PROJECT_DIR (repository path on the cluster)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLAGS=(-av --partial --human-readable --exclude ".DS_Store" --exclude "processed copy*" --exclude "live/")
if [ "${1:-}" != "--go" ]; then FLAGS+=(--dry-run); echo "DRY RUN (add --go to copy)"; fi
# data/processed: posts and stored evidence (private). data/evidence + caches: public observations
# already retrieved, so compute nodes without internet can run. data/raw: HumAID (licence: do not share).
for dir in processed evidence cache raw annotations; do
  [ -d "$ROOT/data/$dir" ] || continue
  rsync "${FLAGS[@]}" "$ROOT/data/$dir/" "$HPC_USER@$HPC_HOST:$HPC_PROJECT_DIR/data/$dir/"
done
rsync "${FLAGS[@]}" "$ROOT/data/geocode_cache.json" "$HPC_USER@$HPC_HOST:$HPC_PROJECT_DIR/data/"
echo "Then on the cluster: chmod -R go-rwx $HPC_PROJECT_DIR/data"
