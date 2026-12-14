import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--feature_root", default="./data/features")
    args = p.parse_args()
    root = Path(args.feature_root)
    aliases = {"val": "dev", "valid": "dev", "validation": "dev"}
    errors = []
    for row in read_rows(args.manifest):
        sid = str(row["id"])
        split = aliases.get(str(row["split"]).lower(), str(row["split"]).lower())
        for stream, dim, col in [("spatial", 2048, "spatial_feature"), ("temporal", 1024, "temporal_feature")]:
            raw = str(row.get(col, "") or "").strip()
            path = Path(raw) if raw else root / stream / split / f"{sid}.npy"
            if raw and not path.is_absolute():
                path = Path(args.manifest).parent / path
            if not path.is_file():
                errors.append(f"{sid}: missing {stream}: {path}")
                continue
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != dim:
                errors.append(f"{sid}: invalid {stream} shape {arr.shape}, expected [T,{dim}]")
    if errors:
        print("\n".join(errors[:100]))
        raise SystemExit(1)
    print("All spatial/temporal feature files exist and have expected dimensions.")


if __name__ == "__main__":
    main()
