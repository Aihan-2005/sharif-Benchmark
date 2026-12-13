from __future__ import annotations
import argparse, csv
from pathlib import Path
from .common import read_index_csv

def parse_ids(value: str) -> set[str]: return {x.strip() for x in value.split(",") if x.strip()}
def main():
    p = argparse.ArgumentParser(description="Assign signer-disjoint train/valid/test splits.")
    p.add_argument("--input-csv", required=True); p.add_argument("--output-csv", required=True); p.add_argument("--test-signers", required=True); p.add_argument("--valid-signers", required=True)
    args = p.parse_args(); test_ids = parse_ids(args.test_signers); valid_ids = parse_ids(args.valid_signers)
    if not test_ids or not valid_ids: p.error("Specify at least one test signer and one validation signer")
    if test_ids & valid_ids: p.error("A signer cannot belong to both valid and test")
    rows = read_index_csv(args.input_csv); known = {r["signer_id"].strip() for r in rows}; unknown = (test_ids | valid_ids) - known
    if unknown: p.error(f"Unknown signer IDs: {sorted(unknown)}")
    out = Path(args.output_csv); out.parent.mkdir(parents=True, exist_ok=True); fields = list(rows[0].keys()); counts = {"train":0,"valid":0,"test":0}
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            signer = row["signer_id"].strip(); row["split"] = "test" if signer in test_ids else ("valid" if signer in valid_ids else "train")
            counts[row["split"]] += 1; writer.writerow(row)
    print(f"Wrote {out}; video counts: {counts}")
if __name__ == "__main__": main()
