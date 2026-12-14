#!/bin/bash
# STATUS: UNVERIFIED on the university HPC. Executed locally on macOS (see hpc/README.md).
# CPU benchmark: fusion scaling over worker counts, distance computation, spaCy NER, storage.
#   bash hpc/benchmark_cpu.sh            # quick
#   FULL=1 WORKER_LIST="1 2 4 8 16" bash hpc/benchmark_cpu.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
LABEL="${BENCH_LABEL:-cpu-$(hostname -s 2>/dev/null || echo node)}"
ARGS=(--label "$LABEL")
[ "${FULL:-0}" = "1" ] || ARGS+=(--quick)
[ -n "${WORKER_LIST:-}" ] && ARGS+=(--workers $WORKER_LIST)
for part in fusion distance spacy storage; do
  NLP_DEVICE=cpu "${PY[@]}" benchmarks/run_benchmarks.py "${ARGS[@]}" --only "$part" --label "$LABEL-$part"
done
