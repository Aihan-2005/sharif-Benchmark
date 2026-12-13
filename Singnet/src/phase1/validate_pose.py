import argparse
from pathlib import Path
import numpy as np
from phase1.common import read_csv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default="data/poses_raw")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()
    d = Path(args.pose_dir)
    ids = [r["video_id"] for r in read_csv(args.manifest)] if args.manifest else [
        p.name[:-4] for p in d.glob("*.npy") if not p.name.endswith(".times.npy")
    ]
    failed = 0
    for vid in ids:
        pp, tp = d/f"{vid}.npy", d/f"{vid}.times.npy"
        if not pp.exists() or not tp.exists():
            print(f"[FAIL] {vid}: missing pose/times"); failed += 1; continue
        pose = np.load(pp, mmap_mode="r"); times = np.load(tp)
        shape_ok = pose.ndim == 3 and pose.shape[1:] == (133,3)
        time_ok = len(times) == len(pose) and (len(times)<2 or np.all(np.diff(times)>0))
        finite = bool(np.isfinite(pose).all())
        conf = np.asarray(pose[:,:,2])
        visible = float((conf.max(axis=1)>0.3).mean()) if len(conf) else 0
        ok = shape_ok and time_ok and finite
        print(f"[{'OK' if ok else 'FAIL'}] {vid}: {pose.shape}; frames-with-person={visible:.1%}; mean-conf={float(conf.mean()):.3f}")
        failed += int(not ok)
    print(f"Checked {len(ids)} files; failures={failed}")
    if failed: raise SystemExit(1)

if __name__ == "__main__": main()
