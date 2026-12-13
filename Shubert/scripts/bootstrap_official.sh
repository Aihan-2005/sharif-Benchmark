#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="${PROJECT_ROOT}/third_party/SHuBERT"
UPSTREAM_URL="https://github.com/ShesterG/SHuBERT.git"
UPSTREAM_COMMIT="cc1929326075bfbad7ad73159b2acf84356059bb"
command -v conda >/dev/null 2>&1 || { echo "ERROR: install Conda first" >&2; exit 1; }
mkdir -p "${PROJECT_ROOT}/third_party"
if [[ ! -d "${UPSTREAM_DIR}/.git" ]]; then git clone "${UPSTREAM_URL}" "${UPSTREAM_DIR}"; fi
git -C "${UPSTREAM_DIR}" fetch origin
git -C "${UPSTREAM_DIR}" checkout "${UPSTREAM_COMMIT}"
if ! conda env list | awk '{print $1}' | grep -qx "shubert_train_env"; then
  conda env create -f "${UPSTREAM_DIR}/environment_shubert.yml"
else
  echo "Conda env shubert_train_env already exists; skipping environment creation."
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate shubert_train_env
python -m pip install -e "${UPSTREAM_DIR}/fairseq"
echo
echo "Upstream SHuBERT and Fairseq are installed in shubert_train_env."
