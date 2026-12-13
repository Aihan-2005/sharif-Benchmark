import argparse
from pathlib import Path
import numpy as np
from phase1.common import read_csv
from phase1.vtt import parse_vtt

def main():
    ap=argparse.ArgumentParser(description="Summarize VTT cue durations and overlaps.")
    ap.add_argument("--manifest",required=True)
    args=ap.parse_args()
    all_durs=[]; total=0; overlaps=0
    for row in read_csv(args.manifest):
        cues=parse_vtt(row["vtt_path"])
        d=[c["end_sec"]-c["start_sec"] for c in cues]
        all_durs.extend(d); total+=len(cues)
        for a,b in zip(cues,cues[1:]):
            if b["start_sec"] < a["end_sec"]: overlaps+=1
        print(f'{row["video_id"]}: cues={len(cues)}, median_duration={np.median(d) if d else 0:.2f}s, signer={row.get("signer_id","")}')
    if all_durs:
        q=np.percentile(all_durs,[5,25,50,75,95])
        print(f"TOTAL cues={total}; overlaps={overlaps}; duration percentiles 5/25/50/75/95={q.round(2).tolist()}")
    else: print("No cues found.")

if __name__=="__main__": main()
