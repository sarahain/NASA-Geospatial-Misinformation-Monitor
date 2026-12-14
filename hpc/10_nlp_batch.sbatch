#!/bin/bash
# STATUS: UNVERIFIED on the university HPC (never submitted there). See hpc/README.md for what was run locally.
#SBATCH --job-name=monitor-nlp
#SBATCH --output=logs/%x_%j.out
# Resources, partition and account are passed by hpc/submit_pipeline.sh from
# hpc/cluster.env; to submit by hand: sbatch --partition=... --account=... hpc/10_nlp_batch.sbatch
. "${HPC_DIR:-${SLURM_SUBMIT_DIR:-.}/hpc}/common.sh"
# Transformer inference on a GPU: sentence embeddings and location NER for every post.
# Extra arguments are forwarded, e.g.: sbatch ... hpc/10_nlp_batch.sbatch --limit 1000
"${PY[@]}" src/nlp_batch.py embed --model minilm --device "${NLP_DEVICE:-cuda}" --batch-size "${BATCH_SIZE:-128}" "$@"
"${PY[@]}" src/nlp_batch.py ner --model bert_base_ner --device "${NLP_DEVICE:-cuda}" --batch-size "${BATCH_SIZE:-64}" "$@"
