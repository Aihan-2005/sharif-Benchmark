from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

FEATURE_COLUMNS = {
    "face": ("face_path", 384),
    "left_hand": ("left_hand_path", 384),
    "right_hand": ("right_hand_path", 384),
    "body_pose": ("body_pose_path", 14),
}

def read_index_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"video_id", "signer_id", "split", *[v[0] for v in FEATURE_COLUMNS.values()]}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"video_index.csv missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    ids = [r["video_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("video_id values must be unique in video_index.csv")
    return rows

def resolve_path(value: str, data_root: str | Path) -> Path:
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = Path(data_root) / p
    return p.resolve()

def load_feature(path: str | Path, expected_dim: int, mmap: bool = False) -> np.ndarray:
    arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected [T,D], got shape {arr.shape}")
    if arr.shape[1] != expected_dim:
        raise ValueError(f"{path}: expected D={expected_dim}, got D={arr.shape[1]}")
    if arr.shape[0] < 1:
        raise ValueError(f"{path}: empty feature sequence")
    return arr

def ensure_same_length(arrays: dict[str, np.ndarray], video_id: str) -> int:
    lengths = {name: int(arr.shape[0]) for name, arr in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{video_id}: stream length mismatch: {lengths}")
    return next(iter(lengths.values()))

def window_starts(total_frames: int, window_size: int, stride: int, min_tail: int) -> list[tuple[int, int]]:
    if min(total_frames, window_size, stride, min_tail) <= 0:
        raise ValueError("frame counts, window_size, stride and min_tail must be positive")
    if min_tail > window_size:
        raise ValueError("min_tail cannot exceed window_size")
    result = []
    start = 0
    while start < total_frames:
        end = min(start + window_size, total_frames)
        if end - start >= min_tail:
            result.append((start, end))
        if end == total_frames:
            break
        start += stride
    return result
