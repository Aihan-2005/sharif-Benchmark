#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export SHUBERT_RUN_DIR="${SHUBERT_RUN_DIR:-${PROJECT_ROOT}/runs/smoke}"
bash "${SCRIPT_DIR}/train_pretraining.sh" pretrain_smoke
