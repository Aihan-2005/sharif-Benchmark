#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m phase1.extract_pose \
  --manifest metadata/videos.csv --video-id video_001 \
  --pose-config /PATH/TO/MMPOSE/rtmpose-l_8xb32-270e_coco-wholebody-384x288.py \
  --pose-checkpoint /PATH/TO/rtmpose-l-wholebody.pth \
  --target-fps 15 --device cuda --out-dir data/poses_raw
python -m phase1.validate_pose --pose-dir data/poses_raw
