from __future__ import annotations
import argparse, json, re, unicodedata
from pathlib import Path
import numpy as np
from .common import read_index_csv, resolve_path
STAMP_RE = re.compile(r"(?:(\d{2,}):)?(\d{2}):(\d{2})[.,](\d{3})")
def timestamp_seconds(value: str) -> float:
    m = STAMP_RE.fullmatch(value.strip())
    if not m: raise ValueError(f"Unsupported VTT timestamp: {value}")
    hh, mm, ss, ms = int(m.group(1) or 0), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return hh * 3600 + mm * 60 + ss + ms / 1000.0
def parse_vtt(path: Path):
    content = path.read_text(encoding="utf-8-sig")
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]; timing = next((x for x in lines if "-->" in x), None)
        if timing is None: continue
        left, right = timing.split("-->", 1); start = timestamp_seconds(left.strip().split()[0]); end = timestamp_seconds(right.strip().split()[0])
        text = " ".join(lines[lines.index(timing)+1:]); text = re.sub(r"<[^>]+>", "", text).strip()
        if end > start and text: yield start, end, text
def normalize_persian(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("\u0640", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text); text = re.sub(r"\s*\u200c\s*", "\u200c", text)
    return text.strip()
def main():
    p = argparse.ArgumentParser(description="Convert VTT cues to frame-aligned JSONL for downstream translation.")
    p.add_argument("--index-csv", required=True); p.add_argument("--data-root", default="data"); p.add_argument("--output-dir", required=True); p.add_argument("--fps", type=float, default=14.89)
    args = p.parse_args(); rows = read_index_csv(args.index_csv); out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True); handles = {}; counts = {"train":0,"valid":0,"test":0}
    try:
        for row in rows:
            split = row["split"].strip().lower()
            if split not in handles: handles[split] = (out_dir / f"segments.{split}.jsonl").open("w", encoding="utf-8")
            vtt_value = row.get("vtt_path", "").strip()
            if not vtt_value: continue
            vtt_path = resolve_path(vtt_value, args.data_root)
            if not vtt_path.is_file(): raise FileNotFoundError(vtt_path)
            ts_value = row.get("timestamps_path", "").strip(); timestamps = None
            if ts_value:
                timestamps = np.load(resolve_path(ts_value, args.data_root), allow_pickle=False)
                if timestamps.ndim != 1 or np.any(np.diff(timestamps) <= 0): raise ValueError(f"{ts_value}: timestamps must be strictly increasing")
            for cue_idx, (start_s, end_s, raw) in enumerate(parse_vtt(vtt_path)):
                if timestamps is not None:
                    start_idx = int(np.searchsorted(timestamps, start_s, side="left")); end_idx = int(np.searchsorted(timestamps, end_s, side="left"))
                else:
                    start_idx = int(round(start_s * args.fps)); end_idx = int(round(end_s * args.fps))
                if end_idx <= start_idx: continue
                sample = {"sample_id":f"{row['video_id']}_{cue_idx:05d}","video_id":row["video_id"],"signer_id":row["signer_id"],"split":split,"start_ms":int(round(start_s*1000)),"end_ms":int(round(end_s*1000)),"feature_start":start_idx,"feature_end":end_idx,"text_raw":raw,"text_norm":normalize_persian(raw)}
                handles[split].write(json.dumps(sample, ensure_ascii=False)+"\n"); counts[split] += 1
    finally:
        for handle in handles.values(): handle.close()
    print(f"Wrote segment JSONL files to {out_dir}; cue counts: {counts}")
if __name__ == "__main__": main()
