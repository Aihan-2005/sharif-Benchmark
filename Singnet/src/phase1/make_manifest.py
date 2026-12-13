import argparse, csv
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--vtt-dir", required=True)
    ap.add_argument("--out", default="metadata/videos.csv")
    args = ap.parse_args()
    videos_dir, vtt_dir = Path(args.videos_dir), Path(args.vtt_dir)
    vtts = {p.stem.lower(): p for p in vtt_dir.rglob("*") if p.suffix.lower() == ".vtt"}
    rows, missing = [], []
    for video in sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS):
        vtt = vtts.get(video.stem.lower())
        if vtt is None:
            missing.append(str(video))
            continue
        rows.append({
            "video_id": video.stem, "video_path": str(video.resolve()),
            "vtt_path": str(vtt.resolve()), "signer_id": ""
        })
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id","video_path","vtt_path","signer_id"])
        w.writeheader(); w.writerows(rows)
    print(f"Manifest={out}; paired={len(rows)}; videos without VTT={len(missing)}")
    for x in missing[:20]: print("[MISSING VTT]", x)

if __name__ == "__main__":
    main()
