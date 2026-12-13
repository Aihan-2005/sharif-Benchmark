import argparse, json
from pathlib import Path
from collections import defaultdict, Counter
from phase1.common import read_jsonl, write_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--signer-splits", required=True, help="JSON: signer_id -> train/val/test (or video_id -> split)")
    ap.add_argument("--out-dir", default="data/splits")
    ap.add_argument("--group-by", choices=["signer","video"], default="signer")
    args = ap.parse_args()
    samples = read_jsonl(args.samples)
    mapping = json.loads(Path(args.signer_splits).read_text(encoding="utf-8"))
    key_name = "signer_id" if args.group_by == "signer" else "video_id"
    if args.group_by == "signer" and any(not x.get("signer_id") for x in samples):
        raise ValueError("Empty signer_id found. Fill metadata/videos.csv and rebuild samples.")
    unknown = sorted({x[key_name] for x in samples} - set(mapping))
    if unknown: raise ValueError(f"Missing keys in split JSON: {unknown}")
    bad = sorted(set(mapping[k] for k in {x[key_name] for x in samples}) - {"train","val","test"})
    if bad: raise ValueError(f"Invalid split labels: {bad}")
    splits = defaultdict(list)
    for x in samples:
        x["split"] = mapping[x[key_name]]
        splits[x["split"]].append(x)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for name in ("train","val","test"): write_jsonl(out/f"{name}.jsonl", splits[name])
    print("Split counts:", dict(Counter(x["split"] for x in samples)))
    if args.group_by == "signer":
        print("Signer-disjoint split written.")
    else:
        print("[WARNING] Video split may place the same signer in multiple splits.")

if __name__ == "__main__": main()
