import argparse, json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from phase1.common import read_csv

def flatten_predictions(result):
    preds = result.get("predictions", [])
    while isinstance(preds, list) and len(preds) == 1 and isinstance(preds[0], list):
        preds = preds[0]
    flat = []
    for item in preds if isinstance(preds, list) else []:
        if isinstance(item, list): flat.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict): flat.append(item)
    return flat

def parse_instance(item):
    k = np.asarray(item.get("keypoints", []), dtype=np.float32)
    s = np.asarray(item.get("keypoint_scores", item.get("keypoints_visible", [])), dtype=np.float32)
    while k.ndim > 2: k = k[0]
    while s.ndim > 1: s = s[0]
    if k.ndim != 2 or k.shape[0] != 133 or k.shape[1] < 2:
        return None
    if s.size != 133:
        if k.shape[1] >= 3:
            s, k = k[:, 2], k[:, :2]
        else:
            return None
    k = np.nan_to_num(k[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    s = np.clip(np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    bbox = item.get("bbox", item.get("bboxes"))
    if bbox is not None:
        bbox = np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]
    if bbox is None or bbox.size < 4:
        valid = s > 0.2
        xy = k[valid]
        bbox = np.array([xy[:,0].min(), xy[:,1].min(), xy[:,0].max(), xy[:,1].max()], np.float32) if len(xy) >= 2 else np.array([0,0,1,1], np.float32)
    bbox = np.asarray(bbox, dtype=np.float32)
    if bbox[2] < bbox[0]: bbox[[0,2]] = bbox[[2,0]]
    if bbox[3] < bbox[1]: bbox[[1,3]] = bbox[[3,1]]
    return np.concatenate([k, s[:,None]], axis=1).astype(np.float32), bbox, float(s.mean())

def iou(a, b):
    x1, y1 = max(a[0],b[0]), max(a[1],b[1])
    x2, y2 = min(a[2],b[2]), min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    aa = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    ab = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter / max(aa+ab-inter, 1e-6)

def choose_person(instances, previous_bbox):
    if not instances: return None, False
    if previous_bbox is None:
        best = max(instances, key=lambda x: max(0,x[1][2]-x[1][0])*max(0,x[1][3]-x[1][1]))
        return best, False
    scored = [(iou(previous_bbox, x[1]), x) for x in instances]
    best_iou, best = max(scored, key=lambda z:z[0])
    if best_iou >= 0.03: return best, False
    return max(instances, key=lambda x:x[2]), True

def build_inferencer(args):
    try:
        from mmpose.apis import MMPoseInferencer
    except Exception as exc:
        raise RuntimeError("MMPoseInferencer import failed. Install MMPose/MMCV/MMEngine per README_FA.md.") from exc
    kw = {"pose2d": args.pose_config, "device": args.device, "det_model": args.det_model}
    if args.pose_checkpoint: kw["pose2d_weights"] = args.pose_checkpoint
    if args.det_checkpoint: kw["det_weights"] = args.det_checkpoint
    return MMPoseInferencer(**kw)

def process_video(inferencer, row, args):
    vp = Path(row["video_path"]).expanduser()
    if not vp.exists(): raise FileNotFoundError(vp)
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {vp}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if not np.isfinite(src_fps) or src_fps <= 0: src_fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    poses, times, prev_bbox = [], [], None
    frame_i, next_t, no_person, switches = 0, 0.0, 0, 0
    pbar = tqdm(total=total if total > 0 else None, desc=row["video_id"])
    while True:
        ok, frame = cap.read()
        if not ok: break
        t = frame_i / src_fps
        if t + 1e-8 >= next_t:
            result = next(iter(inferencer(frame, return_vis=False)))
            candidates = []
            for item in flatten_predictions(result):
                parsed = parse_instance(item)
                if parsed is not None: candidates.append(parsed)
            selected, switched = choose_person(candidates, prev_bbox)
            if selected is None:
                pose = np.zeros((133,3), dtype=np.float32); no_person += 1
            else:
                pose, prev_bbox, _ = selected
                switches += int(switched)
            poses.append(pose); times.append(t)
            next_t += 1.0 / args.target_fps
        frame_i += 1; pbar.update(1)
    pbar.close(); cap.release()
    if not poses: raise RuntimeError(f"No frames sampled: {vp}")

    pose_arr = np.stack(poses).astype(np.float32)
    time_arr = np.asarray(times, dtype=np.float32)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    vid = row["video_id"]
    np.save(out / f"{vid}.npy", pose_arr)
    np.save(out / f"{vid}.times.npy", time_arr)
    meta = {
        "video_id": vid, "video_path": str(vp.resolve()),
        "source_fps": src_fps, "target_fps": args.target_fps,
        "source_frame_count": total, "sampled_frames": len(time_arr),
        "keypoint_shape": [133,3], "format": "COCO-WholeBody x,y,confidence",
        "frames_without_person": no_person,
        "possible_identity_switch_fallbacks": switches,
        "timestamp_note": "source-video timestamps; no VTT lag correction"
    }
    (out / f"{vid}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {vid}: {pose_arr.shape}; no-person={no_person}; tracking-fallbacks={switches}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--video-id", default=None)
    ap.add_argument("--pose-config", default="wholebody", help="MMPose alias or config path")
    ap.add_argument("--pose-checkpoint", default=None)
    ap.add_argument("--det-model", default="human")
    ap.add_argument("--det-checkpoint", default=None)
    ap.add_argument("--target-fps", type=float, default=15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="data/poses_raw")
    args = ap.parse_args()
    if args.target_fps <= 0: raise ValueError("target-fps must be positive")
    rows = read_csv(args.manifest)
    if args.video_id:
        rows = [r for r in rows if r["video_id"] == args.video_id]
        if not rows: raise ValueError(f"video_id not found: {args.video_id}")
    inferencer = build_inferencer(args)
    for row in rows: process_video(inferencer, row, args)

if __name__ == "__main__":
    main()
