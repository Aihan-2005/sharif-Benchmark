import argparse
from pathlib import Path
import cv2
import numpy as np

BODY_EDGES = [(0,3),(0,4),(3,5),(5,7),(7,9),(4,6),(6,8),(8,10),(5,6)]
HAND_EDGES_21 = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                 (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                 (0,17),(17,18),(18,19),(19,20)]

def main():
    ap = argparse.ArgumentParser(description="Overlay saved 133-point pose on the source video.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--times", required=True)
    ap.add_argument("--out", default="pose_overlay.mp4")
    ap.add_argument("--point-thr", type=float, default=0.25)
    args = ap.parse_args()

    pose = np.load(args.pose)
    times = np.load(args.times)
    if pose.ndim != 3 or pose.shape[1:] != (133,3):
        raise ValueError(f"Expected [T,133,3], got {pose.shape}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))

    for idx, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t)*1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        k = pose[idx]
        def pt(i):
            x,y,c = k[i]
            if c < args.point_thr:
                return None
            return (int(round(x)), int(round(y)))
        for a,b in BODY_EDGES:
            pa,pb=pt(a),pt(b)
            if pa and pb: cv2.line(frame,pa,pb,(0,220,255),2)
        for base,color in [(91,(0,255,0)),(112,(255,160,0))]:
            for a,b in HAND_EDGES_21:
                pa,pb=pt(base+a),pt(base+b)
                if pa and pb: cv2.line(frame,pa,pb,color,2)
        for j in range(133):
            q=pt(j)
            if q: cv2.circle(frame,q,2,(0,0,255),-1)
        cv2.putText(frame,f"pose frame={idx} t={t:.2f}s",(20,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2,cv2.LINE_AA)
        writer.write(frame)
    cap.release()
    writer.release()
    print(f"Saved overlay: {out_path}")

if __name__ == "__main__":
    main()
