#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
RUN_ROOT=$(mktemp -d "$PWD/.toy-XXXXXX")
export RUN_ROOT RUN_NAME=toy
trap 'rm -rf -- "$RUN_ROOT"' EXIT
export SLT_DATA_ROOT="$RUN_ROOT/data" SLT_PERSIAN_MBART="$RUN_ROOT/bundle" SLT_MBART_SOURCE="$RUN_ROOT/source"
export HF_HUB_OFFLINE=1 DATASET=PERSIAN CPU=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
export SLT_WINDOW_SECONDS=${TOY_WINDOW:-4} SLT_FPS=15 SLT_WINDOWS_PER_VIDEO=1 D_MODEL=64 QUERIES=4 MAX_EVENTS=3 TOKENS=16 WINDOW_TOKENS=32
export B1=2 B2=1 ACCUM=1 E1=1 E2=1 SMOKE_STEPS=1 THRESHOLD=0
unset RESUME
python tests/tiny_fixture.py "$RUN_ROOT"
bash first_run.sh trim
bash first_run.sh train
bash first_run.sh val
python - "$RUN_ROOT" <<'PY'
from pathlib import Path
import json,sys,torch
from safetensors.torch import load_file
r=Path(sys.argv[1])
assert (r/'toy/pred-val/v2.vtt').read_text().startswith('WEBVTT')
assert json.loads((r/'toy/metrics-val.json').read_text())['iou_0.5']['references']==2
s=load_file(r/'source/model.safetensors')
for i in [1,2]:
    ck=torch.load(r/f'toy/stage{i}/mode{i}_final/pytorch_model.bin',map_location='cpu',weights_only=True)
    assert all(torch.isfinite(t).all() for t in ck.values())
    if i==1:
        assert torch.equal(ck['caption_head.0.mbart_decoder.model.decoder.embed_tokens.weight'],s['model.shared.weight'][json.loads((r/'bundle/compact_vocab.json').read_text())])
        w=ck['caption_head.0.mbart_decoder.model.decoder.layers.0.self_attn.k_proj.weight']
        assert torch.equal(w,s['model.decoder.layers.0.self_attn.k_proj.weight'])
    else:
        assert not torch.equal(w,ck['caption_head.0.mbart_decoder.model.decoder.layers.0.self_attn.k_proj.weight'])
print('PASS: two training stages, weights, inference, VTT and validation (synthetic only)')
PY
