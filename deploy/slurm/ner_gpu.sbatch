#!/bin/bash
# OPTIONAL: transformer NER (dslim/bert-base-NER) evaluation on a GPU node.
# The model is small (~110M params); a CPU run of the Week 3 evaluation finishes
# in minutes, so request a GPU only for large re-annotation batches.
# GPU type / gres syntax at Kean is UNKNOWN (e.g. --gres=gpu:1 or --gpus=1).
#SBATCH --job-name=ner-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=CHANGE_ME_GPU
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
nvidia-smi || true
export NLP_DEVICE=cuda
# Model weights must be pre-downloaded if compute nodes are offline:
#   HF_HOME=$PWD/data/cache/hf python -c "from transformers import pipeline; pipeline('ner', model='dslim/bert-base-NER')"
export HF_HOME=${HF_HOME:-$PWD/data/cache/hf} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
/usr/bin/time -v python src/week3_evaluation.py
