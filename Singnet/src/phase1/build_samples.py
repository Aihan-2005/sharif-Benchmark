import argparse
from pathlib import Path
import numpy as np
from phase1.common import read_csv, write_jsonl
from phase1.vtt import parse_vtt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pose-dir", default="data/poses_raw")
    ap.add_argument("--out", default="data/samples.jsonl")
    ap.add_argument("--context-before", type=float, default=0.0)
    ap.add_argument("--context-after", type=float, default=0.0)
    ap.add_argument("--min-frames", type=int, default=4)
    args = ap.parse_args()
    pose_dir = Path(args.pose_dir)
    out_rows, skipped = [], 0
    for row in read_csv(args.manifest):
        vid = row["video_id"]
        vtt = Path(row["vtt_path"])
        pp, tp = pose_dir/f"{vid}.npy", pose_dir/f"{vid}.times.npy"
        if not vtt.exists() or not pp.exists() or not tp.exists():
            print(f"[WARN] missing VTT or pose for {vid}; skipped"); continue
        times = np.load(tp)
        for cue in parse_vtt(vtt):
            cs = max(float(times[0]), cue["start_sec"]-args.context_before)
            ce = min(float(times[-1])+1e-4, cue["end_sec"]+args.context_after)
            si = int(np.searchsorted(times, cs, side="left"))
            ei = min(int(np.searchsorted(times, ce, side="right")), len(times))
            if ei-si < args.min_frames:
                skipped += 1; continue
            out_rows.append({
                "sample_id": f"{vid}__cue_{cue['cue_index']:05d}",
                "video_id": vid, "signer_id": (row.get("signer_id") or "").strip(),
                "pose_path": str(pp.as_posix()), "times_path": str(tp.as_posix()),
                "start_frame": si, "end_frame": ei,
                "vtt_start_sec": cue["start_sec"], "vtt_end_sec": cue["end_sec"],
                "clip_start_sec": cs, "clip_end_sec": ce,
                "text": cue["text"], "cue_id": cue["cue_id"], "cue_index": cue["cue_index"],
                "timestamp_source": "VTT speech subtitle; sign lag not calibrated"
            })
    write_jsonl(args.out, out_rows)
    print(f"Saved {len(out_rows)} samples to {args.out}; skipped={skipped}")
    print("VTT boundaries are not assumed to be exact sign-language boundaries.")

if __name__ == "__main__": main()
