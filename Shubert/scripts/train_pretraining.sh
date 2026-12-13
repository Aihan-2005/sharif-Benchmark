#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHUBERT_REPO="${SHUBERT_REPO:-${PROJECT_ROOT}/third_party/SHuBERT}"
CONFIG_NAME="${1:-pretrain_local}"
MANIFEST="${SHUBERT_MANIFEST:-${PROJECT_ROOT}/data/shubert_pretrain/pretrain.tsv}"
LABEL_DIR="${SHUBERT_LABEL_DIR:-${PROJECT_ROOT}/data/shubert_pretrain/labels}"
RUN_DIR="${SHUBERT_RUN_DIR:-${PROJECT_ROOT}/runs/${CONFIG_NAME}}"
WORLD_SIZE="${WORLD_SIZE:-1}"
[[ -d "${SHUBERT_REPO}/fairseq" ]] || { echo "ERROR: upstream SHuBERT missing; run bootstrap_official.sh" >&2; exit 1; }
[[ -f "${MANIFEST}" ]] || { echo "ERROR: manifest missing: ${MANIFEST}" >&2; exit 1; }
for label in face_256.km lhand_256.km rhand_256.km body_256.km; do [[ -f "${LABEL_DIR}/${label}" ]] || { echo "ERROR: missing ${LABEL_DIR}/${label}" >&2; exit 1; }; done
command -v fairseq-hydra-train >/dev/null 2>&1 || { echo "ERROR: activate shubert_train_env and install Fairseq" >&2; exit 1; }
mkdir -p "${RUN_DIR}/checkpoints" "${RUN_DIR}/tensorboard"
export PYTHONPATH="${SHUBERT_REPO}/fairseq:${SHUBERT_REPO}/fairseq/examples:${PYTHONPATH:-}"
cd "${SHUBERT_REPO}/fairseq"
CMD=(fairseq-hydra-train --config-dir "${PROJECT_ROOT}/configs" --config-name "${CONFIG_NAME}"
  "common.user_dir=${SHUBERT_REPO}/fairseq/examples/shubert"
  "task.data=${MANIFEST}"
  "task.kmeans_label_paths.face=${LABEL_DIR}/face_256.km"
  "task.kmeans_label_paths.left_hand=${LABEL_DIR}/lhand_256.km"
  "task.kmeans_label_paths.right_hand=${LABEL_DIR}/rhand_256.km"
  "task.kmeans_label_paths.body_posture=${LABEL_DIR}/body_256.km"
  "checkpoint.save_dir=${RUN_DIR}/checkpoints"
  "common.log_file=${RUN_DIR}/train.log"
  "common.tensorboard_logdir=${RUN_DIR}/tensorboard"
  "distributed_training.distributed_world_size=${WORLD_SIZE}")
if [[ -n "${SHUBERT_RESTORE_FILE:-}" ]]; then
  [[ -f "${SHUBERT_RESTORE_FILE}" ]] || { echo "ERROR: restore checkpoint missing" >&2; exit 1; }
  CMD+=("checkpoint.restore_file=${SHUBERT_RESTORE_FILE}" "checkpoint.reset_optimizer=true" "checkpoint.reset_lr_scheduler=true" "checkpoint.reset_meters=true" "checkpoint.reset_dataloader=true")
fi
printf 'Launching:'; printf ' %q' "${CMD[@]}"; printf '\n'
"${CMD[@]}"
