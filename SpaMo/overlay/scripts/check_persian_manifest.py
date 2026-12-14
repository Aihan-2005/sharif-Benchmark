import argparse
import csv
import json
from pathlib import Path

ALIASES = {"val": "dev", "valid": "dev", "validation": "dev"}


def load_rows(path):
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8-sig") as f:
            return [json.loads(x) for x in f if x.strip()]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--video_root", default=".")
    args = p.parse_args()
    rows = load_rows(args.manifest)
    if not rows:
        raise SystemExit("ERROR: manifest is empty")
    required = {"id", "video_path", "text", "split"}
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"ERROR: missing columns: {sorted(missing)}")
    counts, seen, errors = {"train": 0, "dev": 0, "test": 0}, set(), []
    root = Path(args.video_root)
    for line, row in enumerate(rows, 2):
        sid = str(row.get("id", "")).strip()
        if not sid:
            errors.append(f"row {line}: empty id")
        if sid in seen:
            errors.append(f"row {line}: duplicate id {sid!r}")
        seen.add(sid)
        if not str(row.get("text", "")).strip():
            errors.append(f"row {line}: empty Persian text")
        split = ALIASES.get(str(row.get("split", "")).strip().lower(),
                            str(row.get("split", "")).strip().lower())
        if split not in counts:
            errors.append(f"row {line}: invalid split {split!r}")
        else:
            counts[split] += 1
        video = Path(str(row.get("video_path", "")).strip())
        if not video.is_absolute():
            video = root / video
        if not video.is_file():
            errors.append(f"row {line}: video not found: {video}")
    print(f"rows={len(rows)} split_counts={counts}")
    if errors:
        print("\n".join(errors[:100]))
        raise SystemExit(1)
    print("Manifest OK")


if __name__ == "__main__":
    main()
