#!/bin/bash
#SBATCH --job-name=monitor-pipeline-gpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --requeue
# STATUS: UNVERIFIED. Prepared without access to the university cluster; never submitted;
# no CUDA device has run this project.
# The GPU request syntax differs between sites (--gres=gpu:1, --gpus=1, a GPU partition...).
# Pass it on the command line once the administrators confirm it, e.g.
#   sbatch --partition=<ASK> <GPU_REQUEST> --cpus-per-task=4 --mem=16G --time=01:00:00 hpc/61_pipeline_gpu.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Transformer NER on CUDA, the rest of the pipeline on CPU. Fails loudly if no GPU is visible.
"${PY[@]}" hpc/verify_env.py --offline --require-gpu
nvidia-smi
"${PY[@]}" src/pipeline.py --profile "${PROFILE:-research}" --device cuda --ner-model "${NER_MODEL:-bert_base_ner}" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" "$@"
