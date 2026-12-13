from __future__ import annotations
import argparse
from pathlib import Path
import joblib, numpy as np
from tqdm import tqdm
from .common import FEATURE_COLUMNS
PARTS = {"face": (0, "face"), "lhand": (1, "left_hand"), "rhand": (2, "right_hand"), "body": (3, "body_pose")}

def main():
    p = argparse.ArgumentParser(description="Apply K-means and write one pseudo-label line per TSV sample.")
    p.add_argument("--manifest", required=True); p.add_argument("--kmeans-dir", required=True); p.add_argument("--output-dir", required=True); p.add_argument("--n-clusters", type=int, default=256)
    args = p.parse_args(); manifest = Path(args.manifest); km_dir = Path(args.kmeans_dir); out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5: raise ValueError(f"{manifest}:{line_no}: expected 5 tab-separated fields")
            rows.append(fields)
    if not rows: raise ValueError("Manifest is empty")
    for part, (column, feature_key) in PARTS.items():
        model_path = km_dir / f"{part}_kmeans_{args.n_clusters}.pkl"
        if not model_path.is_file(): raise FileNotFoundError(model_path)
        model = joblib.load(model_path); label_path = out_dir / f"{part}_{args.n_clusters}.km"
        with label_path.open("w", encoding="utf-8") as out:
            for fields in tqdm(rows, desc=f"Labeling {part}"):
                feature_path = Path(fields[column]); length = int(fields[4]); dim = FEATURE_COLUMNS[feature_key][1]
                arr = np.load(feature_path, mmap_mode="r", allow_pickle=False)
                if arr.shape != (length, dim): raise ValueError(f"{feature_path}: expected [{length},{dim}], got {arr.shape}")
                labels = model.predict(np.asarray(arr, dtype=np.float32))
                out.write(" ".join(str(int(x)) for x in labels.tolist()) + "\n")
        print(f"Saved {label_path}")
if __name__ == "__main__": main()
