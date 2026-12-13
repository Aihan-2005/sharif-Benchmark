#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${PROJECT_ROOT}/artifacts/shubert/official"
URL="https://drive.google.com/drive/folders/1aOZEkENp2B-5sRq5F67dYsirnHwsFjKV"
python -m pip install -q gdown
mkdir -p "${DEST}"
gdown --folder "${URL}" -O "${DEST}"
echo "Downloaded files:"
find "${DEST}" -type f -printf '%p (%s bytes)\n' | sort
echo "Inspect exact checkpoint names/format before using as a Fairseq restore file."
