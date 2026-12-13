from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .common import FEATURE_COLUMNS
LABEL_FILES = {"face": "face", "left_hand": "lhand", "right_hand": "rhand", "body_pose": "body"}
def main():
    p = argparse.ArgumentParser(description="Validate SHuBERT manifest, four feature arrays and four K-means label files.")
    p.add_argument("--manifest", required=True); p.add_argument("--labels-dir", required=True); p.add_argument("--n-clusters", type=int, default=256); p.add_argument("--max-examples", type=int, default=0)
    args = p.parse_args(); manifest = Path(args.manifest); labels_dir = Path(args.labels_dir); rows = []
    with manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5: raise ValueError(f"{manifest}:{line_no}: expected exactly 5 columns, got {len(fields)}")
            rows.append(fields)
    if not rows: raise ValueError("Manifest is empty")
    label_lines = {}
    for part, label_name in LABEL_FILES.items():
        path = labels_dir / f"{label_name}_{args.n_clusters}.km"
        if not path.is_file(): raise FileNotFoundError(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != len(rows): raise ValueError(f"{path}: {len(lines)} lines, manifest has {len(rows)} rows")
        label_lines[part] = lines
    count = len(rows) if args.max_examples <= 0 else min(len(rows), args.max_examples)
    cols = {"face": 0, "left_hand": 1, "right_hand": 2, "body_pose": 3}
    for i, fields in enumerate(rows[:count]):
        length = int(fields[4])
        if length <= 0: raise ValueError(f"row {i}: invalid length {length}")
        for part, (_, dim) in FEATURE_COLUMNS.items():
            arr = np.load(fields[cols[part]], mmap_mode="r", allow_pickle=False)
            if arr.shape != (length, dim): raise ValueError(f"row {i} {part}: expected {(length, dim)}, got {arr.shape}")
            if not np.all(np.isfinite(arr)): raise ValueError(f"row {i} {part}: NaN/Inf found")
            tokens = label_lines[part][i].split()
            if len(tokens) != length: raise ValueError(f"row {i} {part}: {len(tokens)} labels for {length} frames")
            ids = np.asarray([int(x) for x in tokens], dtype=np.int64)
            if ids.min() < 0 or ids.max() >= args.n_clusters: raise ValueError(f"row {i} {part}: label outside [0,{args.n_clusters-1}]")
    print(f"OK: validated {count}/{len(rows)} manifest samples and all four label streams.")
if __name__ == "__main__": main()
