#!/usr/bin/env bash
set -euo pipefail
python scripts/check_persian_manifest.py --manifest data/manifest.csv --video_root .
python scripts/extract_persian_features.py --manifest data/manifest.csv --video_root . --feature_root data/features --device "${DEVICE:-cuda:0}"
python scripts/check_persian_features.py --manifest data/manifest.csv --feature_root data/features
python main.py -c configs/finetune_persian.yaml -e bleu
