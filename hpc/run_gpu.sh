#!/bin/bash
# STATUS: UNVERIFIED on the university HPC and on any CUDA device. The MPS path was executed
# locally on Apple Silicon (see hpc/README.md).
#
# Accelerated run: transformer NER on the selected device, everything else on CPU.
#   bash hpc/run_gpu.sh                              # device auto: CUDA, else MPS, else CPU
#   DEVICE=cuda REQUIRE_GPU=1 bash hpc/run_gpu.sh    # fail instead of falling back
# Model weights must already be cached (hpc/download_data.sh) when the node has no internet.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
PROFILE="${PROFILE:-demo}"
DEVICE="${DEVICE:-auto}"
NER_MODEL="${NER_MODEL:-bert_base_ner}"
if [ "${REQUIRE_GPU:-0}" = "1" ]; then "${PY[@]}" hpc/verify_env.py --offline --require-gpu; else "${PY[@]}" hpc/verify_env.py --offline; fi
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || echo "[run_gpu] nvidia-smi not found (no NVIDIA GPU visible)"
"${PY[@]}" src/pipeline.py --profile "$PROFILE" --device "$DEVICE" --ner-model "$NER_MODEL" \
  --workers "${WORKERS:-${SLURM_CPUS_PER_TASK:-2}}" "$@" 2> >(tee -a "$LOG_DIR/pipeline_${PROFILE}_gpu.log" >&2)
