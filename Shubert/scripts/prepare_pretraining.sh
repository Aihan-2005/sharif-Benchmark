#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
INDEX_CSV="${INDEX_CSV:-${PROJECT_ROOT}/data/video_index.csv}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
PRETRAIN_DIR="${PRETRAIN_DIR:-${PROJECT_ROOT}/data/shubert_pretrain}"
KMEANS_DIR="${KMEANS_DIR:-${PROJECT_ROOT}/artifacts/shubert/kmeans}"
N_CLUSTERS="${N_CLUSTERS:-256}"
python -m shubert_data.prepare_windows --index-csv "${INDEX_CSV}" --data-root "${DATA_ROOT}" --output-dir "${PRETRAIN_DIR}" --split train --window-size "${WINDOW_SIZE:-1024}" --stride "${STRIDE:-896}" --min-tail 256
python -m shubert_data.train_kmeans --index-csv "${INDEX_CSV}" --data-root "${DATA_ROOT}" --output-dir "${KMEANS_DIR}" --split train --n-clusters "${N_CLUSTERS}" --sample-fraction "${SAMPLE_FRACTION:-0.10}" --seed 42
python -m shubert_data.dump_kmeans_labels --manifest "${PRETRAIN_DIR}/pretrain.tsv" --kmeans-dir "${KMEANS_DIR}" --output-dir "${PRETRAIN_DIR}/labels" --n-clusters "${N_CLUSTERS}"
python -m shubert_data.validate_pretrain --manifest "${PRETRAIN_DIR}/pretrain.tsv" --labels-dir "${PRETRAIN_DIR}/labels" --n-clusters "${N_CLUSTERS}"
echo "Pretraining data is ready: ${PRETRAIN_DIR}"
