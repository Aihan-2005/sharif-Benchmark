import html
import re
from pathlib import Path

TS_RE = re.compile(r"(?:(\d{2}):)?(\d{2}):(\d{2})[.,](\d{3})")

def parse_timestamp(value):
    m = TS_RE.match(value.strip())
    if not m:
        raise ValueError(f"Unsupported WebVTT timestamp: {value!r}")
    hh, mm, ss, ms = int(m.group(1) or 0), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return hh * 3600 + mm * 60 + ss + ms / 1000.0

def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = html.unescape(text).replace("\ufeff", " ")
    return re.sub(r"\s+", " ", text).strip()

def parse_vtt(path):
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    cues, i, cue_no = [], 0, 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "WEBVTT":
            i += 1
            continue
        if line.startswith(("NOTE", "STYLE", "REGION")):
            i += 1
            while i < len(lines) and lines[i].strip():
                i += 1
            continue

        cue_id, timing = None, line
        if "-->" not in timing:
            cue_id = timing
            i += 1
            if i >= len(lines):
                break
            timing = lines[i].strip()
        if "-->" not in timing:
            i += 1
            continue

        left, right = timing.split("-->", 1)
        right = right.strip().split()[0]
        start, end = parse_timestamp(left), parse_timestamp(right)
        i += 1
        text_lines = []
        while i < len(lines) and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1
        text = clean_text(" ".join(text_lines))
        if text and end > start:
            cues.append({
                "cue_index": cue_no, "cue_id": cue_id,
                "start_sec": float(start), "end_sec": float(end), "text": text
            })
            cue_no += 1
        i += 1
    return cues
