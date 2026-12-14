#!/usr/bin/env bash
set -euo pipefail
: "${CHECKPOINT:?Set CHECKPOINT=/path/to/model.ckpt}"
python main.py -c configs/finetune_persian.yaml --train False --test True --ckpt "$CHECKPOINT"
