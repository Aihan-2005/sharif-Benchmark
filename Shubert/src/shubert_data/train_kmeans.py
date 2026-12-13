from __future__ import annotations
import argparse
from pathlib import Path
import joblib, numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from .common import FEATURE_COLUMNS, load_feature, read_index_csv, resolve_path
PARTS = {"face": ("face_path", "face"), "lhand": ("left_hand_path", "left_hand"), "rhand": ("right_hand_path", "right_hand"), "body": ("body_pose_path", "body_pose")}

def train_one(rows, data_root, feature_name, column, dim, args, output_path):
    rng = np.random.default_rng(args.seed); samples = []; total = 0
    for row in tqdm(rows, desc=f"Sampling {feature_name}"):
        arr = load_feature(resolve_path(row[column], data_root), dim, mmap=True); n = len(arr)
        take = min(n, max(1, int(round(n * args.sample_fraction))))
        if args.max_samples_per_video > 0: take = min(take, args.max_samples_per_video)
        idx = rng.choice(n, size=take, replace=False); samples.append(np.asarray(arr[idx], dtype=np.float32)); total += take
    if not samples: raise RuntimeError(f"No training videos for {feature_name}")
    x = np.concatenate(samples, axis=0)
    if len(x) < args.n_clusters: raise ValueError(f"{feature_name}: only {len(x)} sampled vectors for {args.n_clusters} clusters")
    if not np.all(np.isfinite(x)): raise ValueError(f"{feature_name}: sampled vectors contain NaN/Inf")
    model = MiniBatchKMeans(n_clusters=args.n_clusters, init="k-means++", max_iter=args.max_iter, batch_size=args.batch_size, n_init=args.n_init, reassignment_ratio=0.0, random_state=args.seed, compute_labels=False, verbose=args.verbose)
    model.fit(x); output_path.parent.mkdir(parents=True, exist_ok=True); joblib.dump(model, output_path)
    print(f"{feature_name}: sampled={total}, centers={model.cluster_centers_.shape}, saved={output_path}")

def main():
    p = argparse.ArgumentParser(description="Fit four SHuBERT stream K-means models on TRAIN videos only.")
    p.add_argument("--index-csv", required=True); p.add_argument("--data-root", default="data"); p.add_argument("--output-dir", required=True)
    p.add_argument("--split", choices=["train"], default="train"); p.add_argument("--n-clusters", type=int, default=256); p.add_argument("--sample-fraction", type=float, default=0.10)
    p.add_argument("--max-samples-per-video", type=int, default=0); p.add_argument("--seed", type=int, default=42); p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=10000); p.add_argument("--n-init", type=int, default=10); p.add_argument("--verbose", type=int, default=0)
    args = p.parse_args()
    if not 0 < args.sample_fraction <= 1: p.error("--sample-fraction must be in (0,1]")
    rows = [r for r in read_index_csv(args.index_csv) if r["split"].strip().lower() == args.split]
    if not rows: raise RuntimeError("No rows with split=train in index CSV")
    out_dir = Path(args.output_dir)
    for part, (column, feature_name) in PARTS.items():
        dim = FEATURE_COLUMNS[feature_name][1]
        train_one(rows, args.data_root, feature_name, column, dim, args, out_dir / f"{part}_kmeans_{args.n_clusters}.pkl")
if __name__ == "__main__": main()
