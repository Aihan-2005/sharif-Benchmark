import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, CLIPVisionModel, VideoMAEImageProcessor, VideoMAEModel

try:
    from utils.s2wrapper import forward as multiscale_forward
except Exception as exc:
    multiscale_forward = None
    _S2_IMPORT_ERROR = exc
else:
    _S2_IMPORT_ERROR = None


def canonical_split(value):
    value = str(value).strip().lower()
    return "dev" if value in {"val", "valid", "validation"} else value


def read_manifest(path):
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_video(path, frame_stride=1, max_frames=512):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    frames, index = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % max(1, frame_stride) == 0:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded: {path}")
    if max_frames > 0 and len(frames) > max_frames:
        ids = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in ids]
    return frames


def make_windows(frames, window=16, overlap=8):
    if len(frames) < window:
        return [frames + [frames[-1]] * (window - len(frames))]
    step = max(1, window - overlap)
    chunks = []
    for start in range(0, len(frames), step):
        chunk = frames[start:start + window]
        if len(chunk) < window:
            chunk = chunk + [chunk[-1]] * (window - len(chunk))
        chunks.append(chunk)
    return chunks


class PersianFeatureExtractor:
    def __init__(self, device, clip_model, mae_model, cache_dir, scales):
        self.device = torch.device(device)
        if multiscale_forward is None:
            raise RuntimeError(f"Could not import SpaMo S2 wrapper: {_S2_IMPORT_ERROR}")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.clip_processor = AutoImageProcessor.from_pretrained(clip_model, cache_dir=cache_dir)
        self.clip = CLIPVisionModel.from_pretrained(
            clip_model, output_hidden_states=True, cache_dir=cache_dir, torch_dtype=dtype
        ).to(self.device).eval()
        self.mae_processor = VideoMAEImageProcessor.from_pretrained(mae_model, cache_dir=cache_dir)
        self.mae = VideoMAEModel.from_pretrained(
            mae_model, cache_dir=cache_dir, torch_dtype=dtype
        ).to(self.device).eval()
        self.scales = scales

    @torch.inference_mode()
    def spatial(self, frames, batch_size):
        outputs = []
        for start in range(0, len(frames), batch_size):
            images = frames[start:start + batch_size]
            pixel_values = self.clip_processor(images=images, return_tensors="pt").pixel_values.to(self.device)

            def forward_features(x):
                return self.clip(x, output_hidden_states=True).hidden_states[-1]

            features = multiscale_forward(
                forward_features, pixel_values, scales=self.scales, num_prefix_token=1
            )
            outputs.append(features[:, 0].float().cpu().numpy())
        result = np.concatenate(outputs, axis=0).astype(np.float32)
        if result.shape[-1] != 2048:
            raise ValueError(
                f"SpaMo expects 2048-D CLIP S2 features, got {result.shape}. "
                "Use the default CLIP ViT-L/14 model and scales 1 2."
            )
        return result

    @torch.inference_mode()
    def temporal(self, frames, batch_size, overlap):
        chunks = make_windows(frames, window=16, overlap=overlap)
        outputs = []
        for start in range(0, len(chunks), batch_size):
            video_batch = chunks[start:start + batch_size]
            inputs = self.mae_processor(images=video_batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            hidden = self.mae(**inputs, output_hidden_states=True).hidden_states[-1]
            outputs.append(hidden[:, 0].float().cpu().numpy())
        result = np.concatenate(outputs, axis=0).astype(np.float32)
        if result.shape[-1] != 1024:
            raise ValueError(f"SpaMo expects 1024-D VideoMAE features, got {result.shape}")
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--video_root", default=".")
    p.add_argument("--feature_root", default="./data/features")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    p.add_argument("--mae_model", default="MCG-NJU/videomae-large")
    p.add_argument("--cache_dir", default="./models")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--frame_stride", type=int, default=2)
    p.add_argument("--max_frames", type=int, default=512)
    p.add_argument("--overlap", type=int, default=8)
    p.add_argument("--scales", nargs="+", type=int, default=[1, 2])
    args = p.parse_args()

    rows = read_manifest(args.manifest)
    if not rows:
        raise ValueError("Manifest is empty.")
    extractor = PersianFeatureExtractor(
        args.device, args.clip_model, args.mae_model, args.cache_dir, args.scales
    )
    video_root = Path(args.video_root)
    out_root = Path(args.feature_root)

    for index, row in enumerate(rows, 1):
        sid = str(row.get("id", "")).strip()
        if not sid or Path(sid).name != sid:
            raise ValueError(f"Unsafe or empty sample id at row {index}: {sid!r}")
        split = canonical_split(row.get("split", ""))
        if split not in {"train", "dev", "test"}:
            raise ValueError(f"Invalid split at row {index}: {split!r}")
        video_path = Path(str(row.get("video_path", "")).strip())
        if not video_path.is_absolute():
            video_path = video_root / video_path
        frames = read_video(video_path, args.frame_stride, args.max_frames)
        spatial = extractor.spatial(frames, args.batch_size)
        temporal = extractor.temporal(frames, args.batch_size, args.overlap)

        spatial_dir = out_root / "spatial" / split
        temporal_dir = out_root / "temporal" / split
        spatial_dir.mkdir(parents=True, exist_ok=True)
        temporal_dir.mkdir(parents=True, exist_ok=True)
        np.save(spatial_dir / f"{sid}.npy", spatial)
        np.save(temporal_dir / f"{sid}.npy", temporal)
        print(f"[{index}/{len(rows)}] {sid}: spatial={spatial.shape}, temporal={temporal.shape}")


if __name__ == "__main__":
    main()
