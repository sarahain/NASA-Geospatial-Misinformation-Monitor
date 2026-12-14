#!/bin/bash
# STATUS: UNVERIFIED on the university HPC and on any CUDA device. The MPS path was executed
# locally on Apple Silicon (see hpc/README.md).
# Accelerator benchmark: sentence-embedding throughput on every device PyTorch can see.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
LABEL="${BENCH_LABEL:-gpu-$(hostname -s 2>/dev/null || echo node)}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || echo "[benchmark_gpu] nvidia-smi not found"
ARGS=(--only embedding --label "$LABEL")
[ "${FULL:-0}" = "1" ] || ARGS+=(--quick)
"${PY[@]}" benchmarks/run_benchmarks.py "${ARGS[@]}"
