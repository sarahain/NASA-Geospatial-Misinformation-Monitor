#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
# Run on a node WITH internet (login or data-transfer node), never inside a
# compute job: caches model weights and retrieves live evidence so that every
# compute job can run offline. Light on CPU; safe to re-run (everything resumes).
export MONITOR_ONLINE=1
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
"${PY[@]}" src/healthcheck.py || true
"${PY[@]}" - <<'PY'
import sys
sys.path.insert(0, "src")
import nlp_batch
for key in ("minilm", "distilbert_ner", "bert_base_ner"):
    nlp_batch.Runner(key, device="cpu")
    print("cached", nlp_batch.MODELS[key]["name"])
PY
"${PY[@]}" src/evidence_enrich.py
