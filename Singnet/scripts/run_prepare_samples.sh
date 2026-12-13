#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m phase1.build_samples --manifest metadata/videos.csv --pose-dir data/poses_raw --out data/samples.jsonl
python -m phase1.split_samples --samples data/samples.jsonl --signer-splits configs/signer_splits.json --out-dir data/splits --group-by signer
