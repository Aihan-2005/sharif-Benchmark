"""Prepare single-signer, clip-relative MP4/WebVTT for the Persian CoSign baseline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unicodedata

import numpy as np
import webvtt

SPLITS = ("train", "val", "test")
FIELDS = "video_id,video_path,vtt_path,source_id,signer_id,split".split(",")


def seconds(value):
    h, m, s = value.split(":")
    return int(h)*3600 + int(m)*60 + float(s)


def read_vtt(path):
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.startswith("WEBVTT"):
        raise ValueError(f"{path}: missing WEBVTT header")
    captions = list(webvtt.from_string(raw))
    if len(captions) != sum("-->" in line for line in raw.splitlines()):
        raise ValueError(f"{path}: unparsed timestamp or invalid cue; check blank lines")
    rows = []
    for cue in captions:
        a, b = seconds(cue.start), seconds(cue.end)
        text = " ".join(unicodedata.normalize("NFC", cue.text).split()).translate(
            str.maketrans({"ي": "ی", "ك": "ک", "\u200f": "", "\u200e": ""})).strip()
        if not text or (text.startswith("[") and text.endswith("]")):
            continue
        if not 0 <= a < b:
            raise ValueError(f"{path}: invalid interval {a}, {b}")
        rows.append(dict(start=a, end=b, text=text, duration=b-a))
    return sorted(rows, key=lambda r: r["start"])


def stamp(t):
    s, ms = divmod(round(1000*t), 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def atomic(path, text):
    tmp = path.with_name(path.name+".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_vtt(path, cues):
    lines = ["WEBVTT\n\n"]
    for c in cues:
        text = " ".join(c["text"].split()).replace("-->", "→")
        lines.append(f"{stamp(c['start'])} --> {stamp(c['end'])}\n{text}\n\n")
    atomic(Path(path), "".join(lines))


def make_detector(device, mode):
    import onnxruntime as ort
    if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("No CUDA provider for ONNX Runtime. Use CPU or install the GPU runtime.")
    from rtmlib import Wholebody
    model = Wholebody(to_openpose=False, backend="onnxruntime", device=device, mode=mode)
    if device == "cuda" and any("CUDAExecutionProvider" not in m.session.get_providers()
                                for m in (model.det_model, model.pose_model)):
        raise RuntimeError("ONNX fell back to CPU. Check CUDA/cuDNN or select POSE_DEVICE=cpu.")
    return model


def resample(video, output, fps):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(video),
                    "-map", "0:v:0", "-vf", f"fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                    "-pix_fmt", "yuv420p", str(output)], check=True)


def extract_cfr(video, detector):
    import cv2
    cap = cv2.VideoCapture(str(video))
    frames, missing, multi = [], 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            # Wholebody.__call__ may run full-frame pose when detection is empty.
            boxes = detector.det_model(frame)
            out = np.zeros((133, 3), np.float32)
            if len(boxes):
                xy, scores = detector.pose_model(frame, bboxes=boxes)
                if xy.shape[1:] != (133, 2) or scores.shape != xy.shape[:2]:
                    raise ValueError("Expected COCO-WholeBody (133 joints)")
                multi += int(len(xy) > 1)
                i = int(scores[:, :11].mean(axis=1).argmax())
                if np.isfinite(xy[i]).all() and np.isfinite(scores[i]).all() and scores[i, :11].max() >= .5:
                    out[:, :2] = xy[i] / [w, h]
                    out[:, 2] = scores[i].clip(0, 1)
            if not out[:, 2].any():
                missing += 1
            frames.append(out)
    finally:
        cap.release()
    n = len(frames)
    if not n or missing > .1*n:
        raise ValueError(f"{video}: {missing}/{n} missing; check crop and detector")
    if multi > .05*n:
        raise ValueError(f"{multi}/{n} frames have multiple people. Crop to the signer first.")
    return np.stack(frames), dict(frames=n, missing=missing, multiple_people=multi)


def stream_pose(pose):
    result = pose.astype(np.float32, copy=True)
    result[:, :, :2] *= 512
    return result


def scan(folder, suffix):
    result = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() != suffix:
            continue
        if p.stem in result:
            raise ValueError(f"Duplicate basename: {p.stem}; use unique names or manual CSV")
        result[p.stem] = p.resolve()
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def index(a):
    v, t = scan(a.videos, ".mp4"), scan(a.vtt, ".vtt")
    if not v or set(v) != set(t):
        raise ValueError(f"Expected matching MP4/VTT stems; mismatches: {sorted(set(v)^set(t))[:20]}")
    write_csv(a.manifest, (dict(video_id=k, video_path=v[k], vtt_path=t[k]) for k in v))
    print(len(v), "pairs. Fill source_id (original recording) and split, or use split command.")


def unique_ids(ids):
    if not ids or len(set(ids)) != len(ids) or any(not x or x in (".", "..") or "/" in x or "\\" in x for x in ids):
        raise ValueError("Empty, duplicate or invalid video_id")


def manifest(a):
    with a.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [{k: r[k].strip() for k in FIELDS} for r in csv.DictReader(f)]
    unique_ids([r["video_id"] for r in rows])
    if any(not r["source_id"] or (a.signer_disjoint and not r["signer_id"]) for r in rows):
        raise ValueError("Fill source_id; signer_id also required with --signer-disjoint")
    if a.action == "split":
        if any(r["split"] for r in rows):
            raise ValueError("Automatic splitting needs blank split fields")
        key = "signer_id" if a.signer_disjoint else "source_id"
        groups = sorted({r[key] for r in rows})
        if len(groups) < 3:
            raise ValueError("Need at least 3 independent groups for train/val/test")
        random.Random(a.seed).shuffle(groups)
        n = max(1, round(.1*len(groups)))
        lookup = {g: "val" if i < n else "test" if i < 2*n else "train" for i,g in enumerate(groups)}
        for r in rows:
            r["split"] = lookup[r[key]]
    if set(r["split"] for r in rows) != set(SPLITS):
        raise ValueError("Need train, val, test; check split column")
    for key in ["source_id"] + (["signer_id"] if a.signer_disjoint else []):
        seen = {}
        for r in rows:
            if seen.setdefault(r[key], r["split"]) != r["split"]:
                raise ValueError(f"Leakage across splits: {key}={r[key]}")
    for key in ("video_path", "vtt_path"):
        for r in rows:
            r[key] = (a.manifest.parent / r[key]).resolve(strict=True)
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    print({k:sum(r["split"]==k for r in rows) for k in SPLITS})
    return rows


def inspect_cues(path, n, fps, window, limit):
    cues = read_vtt(path)
    if not cues or any(round(c["end"]*fps) > n for c in cues):
        raise ValueError(f"{path}: empty captions or timestamps beyond video ({n/fps:.3f}s). Use clip-relative VTT.")
    w = int(fps*window)
    changes = {}
    valid = 0
    for c in cues:
        start, end = round(c["start"]*fps), round(c["end"]*fps)
        lo, hi = max(0, end-w), min(start, max(0, n-w))
        if not .25 <= c["duration"] <= window or lo > hi or end <= start:
            continue
        valid += 1
        changes[lo] = changes.get(lo, 0)+1
        changes[hi+1] = changes.get(hi+1, 0)-1
    count = peak = 0
    for point in sorted(changes):
        count += changes[point]
        peak = max(peak, count)
    if peak == 0 or peak > limit:
        raise ValueError(f"{path}: peak {peak} valid events/window; check timing, window, MAX_EVENTS and QUERIES")
    return cues, len(cues)-valid, peak


def audit(rows, a):
    total = excluded = peak = 0
    for r in rows:
        seconds_ = float(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=duration", "-of", "csv=p=0", str(r["video_path"])], text=True).strip())
        cues, skipped, density = inspect_cues(r["vtt_path"], round(seconds_*a.fps), a.fps, a.window, a.max_events)
        total += len(cues)
        excluded += skipped
        peak = max(peak, density)
    print(f"Cues={total}, duration/rounding exclusions={excluded}, max events/window={peak}")


def prepare(rows, a):
    root = a.out
    for name in ("poses", "vtt", "qc"):
        (root/name).mkdir(parents=True, exist_ok=True)
    if (root/"metadata.json").exists() and not (root/".prepared_here").exists():
        raise ValueError("Refusing to overwrite an external dataset. Choose a new --out.")
    (root/".prepared_here").touch()
    pending = root/".incomplete"
    pending.touch()
    detector = None
    for i, r in enumerate(rows, 1):
        k, video = r["video_id"], r["video_path"]
        path, vtt, qc = root/"poses"/(k+".npy"), root/"vtt"/(k+".vtt"), root/"qc"/(k+".json")
        stat = video.stat()
        signature = [str(video), stat.st_size, stat.st_mtime_ns, a.fps, a.mode, "wholebody-v1"]
        info = json.loads(qc.read_text()) if qc.exists() else {}
        if info.get("key") != signature or not path.exists():
            if detector is None:
                detector = make_detector(a.device, a.mode)
            with tempfile.TemporaryDirectory() as directory:
                cfr = Path(directory)/"cfr.mp4"
                resample(video, cfr, a.fps)
                data, info = extract_cfr(cfr, detector)
            duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=duration", "-of", "csv=p=0", str(video)], text=True).strip())
            if abs(len(data) - duration*a.fps) > 2:
                raise ValueError(f"{video}: frame count mismatch")
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, stream_pose(data))
            tmp.replace(path)
            info["key"] = signature
            atomic(qc, json.dumps(info))
        cues, _, _ = inspect_cues(r["vtt_path"], info["frames"], a.fps, a.window, a.max_events)
        write_vtt(vtt, cues)
        print(i, "/", len(rows), k, info["frames"], "missing:", info["missing"], flush=True)
    splits = {k:[r["video_id"] for r in rows if r["split"] == k] for k in SPLITS}
    atomic(root/"subset2episode.json", json.dumps(splits, ensure_ascii=False, indent=2))
    atomic(root/"metadata.json", json.dumps(dict(canvas=[512,512], fps=a.fps, window_seconds=a.window,
           joint_order="COCO-WholeBody", signer_disjoint=a.signer_disjoint,
           manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest()), indent=2))
    pending.unlink()


def check(a):
    root = a.out
    if (root/".incomplete").exists():
        raise ValueError("Preparation interrupted. Rerun prepare.")
    meta = json.loads((root/"metadata.json").read_text())
    if (meta["fps"],meta["canvas"],meta["window_seconds"]) != (a.fps,[512,512],a.window):
        raise ValueError("metadata.json: fps, canvas, or window mismatch")
    splits = json.loads((root/"subset2episode.json").read_text())
    if not all(splits.get(k) for k in SPLITS) or len(splits["train"]) < 2:
        raise ValueError("Need >=2 train IDs and nonempty val and test")
    unique_ids([k for s in SPLITS for k in splits[s]])
    tok = None
    if a.bundle:
        from persian_tokenizer import CompactPersianTokenizer, train_digest
        tok = CompactPersianTokenizer(a.bundle)
    for split in SPLITS:
        texts, excluded, peak = [], 0, 0
        for k in splits[split]:
            x = np.load(root/"poses"/(k+".npy"), mmap_mode="r", allow_pickle=False)
            if x.shape[1:] != (133,3) or not len(x) or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError(f"{k}: expected finite floating [T,133,3]")
            if np.abs(x[:,:,:2]).max() <= 2 or x[:,:,2].min() < 0 or x[:,:,2].max() > 1 or (x[:,:11,2].max(1)<.5).mean() > .1:
                raise ValueError(f"{k}: check 512-pixel coordinates, confidence and missing frames")
            cues, bad, density = inspect_cues(root/"vtt"/(k+".vtt"), len(x), a.fps, a.window, a.max_events)
            excluded += bad
            peak = max(peak, density)
            texts.extend(c["text"] for c in cues)
        print(split, "videos", len(splits[split]), "cues", len(texts), "excluded", excluded, "peak", peak)
        if tok:
            if split=="train" and (a.bundle/"train.sha256").read_text().strip() != train_digest(texts):
                raise ValueError("Train subtitles changed. Trim again in a NEW SLT_PERSIAN_MBART directory.")
            lengths, unknown = [], 0
            for line in texts:
                ids = tok.encode(line)
                lengths.append(len(ids))
                unknown += ids.count(tok.unk_token_id)
            print("event truncations", sum(x>a.tokens for x in lengths), "UNK ratio", round(unknown/max(1,sum(lengths)-2*len(lengths)),5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["index","split","sample","audit","prepare","check"])
    for name in ("videos","vtt","manifest","out","bundle"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--signer-disjoint", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--window", type=float, default=30)
    p.add_argument("--max-events", type=int, default=20)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--mode", choices=["performance","balanced","lightweight"], default="performance")
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    a = p.parse_args()
    if a.fps <= 0 or a.window*a.fps < 16 or a.tokens < 3:
        p.error("Invalid fps, window or tokens")
    if a.action != "check" and not a.manifest:
        p.error("Need --manifest")
    if a.action in ("split","sample","prepare","check") and not a.out:
        p.error("Need --out")
    if a.action == "index":
        if not a.videos or not a.vtt:
            p.error("Need --videos and --vtt")
        index(a)
    elif a.action == "check":
        check(a)
    else:
        rows = manifest(a)
        if a.action == "split":
            write_csv(a.out, rows)
        elif a.action == "sample":
            subset = []
            for split, count in zip(SPLITS, (2,1,1)):
                group = [r for r in rows if r["split"] == split]
                if len(group) < count:
                    raise ValueError("Need two train and one each of val/test")
                subset.extend(group[:count])
            write_csv(a.out, subset)
        else:
            audit(rows, a)
            if a.action == "prepare":
                prepare(rows, a)
                check(a)


if __name__ == "__main__":
    main()
