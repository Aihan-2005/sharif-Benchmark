from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from .common import FEATURE_COLUMNS, ensure_same_length, load_feature, read_index_csv, resolve_path, window_starts

def prepare(args):
    rows = read_index_csv(args.index_csv)
    out_root = Path(args.output_dir).resolve()
    windows_root = out_root / "windows"
    windows_root.mkdir(parents=True, exist_ok=True)
    manifest_path, index_path = out_root / "pretrain.tsv", out_root / "windows.csv"
    n_written = n_videos = 0
    with manifest_path.open("w", encoding="utf-8") as mf, index_path.open("w", encoding="utf-8", newline="") as wf:
        fields = ["window_id", "video_id", "signer_id", "split", "start_frame", "end_frame", "face_path", "left_hand_path", "right_hand_path", "body_pose_path", "length"]
        writer = csv.DictWriter(wf, fieldnames=fields); writer.writeheader()
        for row in rows:
            if row["split"].strip().lower() != args.split: continue
            video_id = row["video_id"].strip(); arrays = {}
            for name, (column, dim) in FEATURE_COLUMNS.items():
                path = resolve_path(row[column], args.data_root)
                if not path.is_file(): raise FileNotFoundError(f"{video_id}: missing {name} feature: {path}")
                arrays[name] = load_feature(path, dim, mmap=True)
            total_frames = ensure_same_length(arrays, video_id)
            ts_value = row.get("timestamps_path", "").strip()
            if ts_value:
                ts_path = resolve_path(ts_value, args.data_root)
                if not ts_path.is_file(): raise FileNotFoundError(ts_path)
                ts = np.load(ts_path, mmap_mode="r", allow_pickle=False)
                if ts.ndim != 1 or len(ts) != total_frames: raise ValueError(f"{video_id}: timestamps must have shape [{total_frames}]")
                if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0): raise ValueError(f"{video_id}: timestamps must be finite and strictly increasing")
            for start, end in window_starts(total_frames, args.window_size, args.stride, args.min_tail):
                window_id = f"{video_id}_{start:08d}_{end:08d}"; window_dir = windows_root / window_id
                window_dir.mkdir(parents=True, exist_ok=True); out_paths = {}
                for name, arr in arrays.items():
                    target = window_dir / f"{name}.npy"
                    np.save(target, np.asarray(arr[start:end], dtype=np.float32)); out_paths[name] = target.resolve()
                length = end - start
                mf.write("\t".join([str(out_paths["face"]), str(out_paths["left_hand"]), str(out_paths["right_hand"]), str(out_paths["body_pose"]), str(length)]) + "\n")
                writer.writerow({"window_id": window_id, "video_id": video_id, "signer_id": row["signer_id"], "split": args.split, "start_frame": start, "end_frame": end, "face_path": out_paths["face"], "left_hand_path": out_paths["left_hand"], "right_hand_path": out_paths["right_hand"], "body_pose_path": out_paths["body_pose"], "length": length})
                n_written += 1
            n_videos += 1
    summary = {"split": args.split, "videos": n_videos, "windows": n_written, "window_size": args.window_size, "stride": args.stride, "min_tail": args.min_tail, "manifest": str(manifest_path)}
    (out_root / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if n_written == 0: raise RuntimeError(f"No windows were created for split={args.split}")

def main():
    p = argparse.ArgumentParser(description="Create SHuBERT five-column TSV from four-stream frame features.")
    p.add_argument("--index-csv", required=True); p.add_argument("--data-root", default="data"); p.add_argument("--output-dir", required=True)
    p.add_argument("--split", choices=["train", "valid", "test"], default="train")
    p.add_argument("--window-size", type=int, default=1024); p.add_argument("--stride", type=int, default=896); p.add_argument("--min-tail", type=int, default=256)
    prepare(p.parse_args())
if __name__ == "__main__": main()
