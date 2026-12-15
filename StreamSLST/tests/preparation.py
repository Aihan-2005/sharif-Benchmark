"""Exercise real FFmpeg/MP4/CSV/VTT and cache, replacing only the neural detector."""
import csv
import subprocess
import sys
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_persian as pp


class FakeDetector:
    def det_model(self, frame):
        return [[0,0,64,64]]

    def pose_model(self, frame, bboxes):
        return np.full((1,133,2),32.), np.full((1,133),.8)


def cli(*items):
    with patch.object(sys, "argv", ["prepare_persian.py", *map(str,items)]):
        pp.main()


with tempfile.TemporaryDirectory() as dest:
    root=Path(dest)
    for i in range(4):
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=s=64x64:d=2:r=24",
                        "-c:v","libx264",str(root/f"{i}.mp4")],check=True)
        (root/f"{i}.vtt").write_text("WEBVTT\n\n00:00:00.125 --> 00:00:01.840\nسلام\nدنيا\n\n")
    idx=root/"idx.csv"
    cli("index","--videos",root,"--vtt",root,"--manifest",idx)
    with idx.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for i,row in enumerate(rows):
        row["source_id"]=str(i)
    pp.write_csv(root/"src.csv",rows)
    cli("split","--manifest",root/"src.csv","--out",root/"splits.csv")
    cli("sample","--manifest",root/"splits.csv","--out",root/"sample.csv")
    assert len((root/"sample.csv").read_text().splitlines())==5
    args=["prepare","--manifest",root/"splits.csv","--out",root/"data"]
    with patch.object(pp, "make_detector",return_value=FakeDetector()) as factory:
        cli(*args)
        cli(*args)
        assert factory.call_count==1
    row=pp.read_vtt(root/"data/vtt/0.vtt")[0]
    assert row["text"]=="سلام دنیا" and row["start"]==.125 and row["end"]==1.84
    x=np.load(root/"data/poses/0.npy")
    assert x.shape==(30,133,3) and x[0,0,0]==256
    for i,r in enumerate(rows):
        r.update(split=["train","train","val","test"][i], source_id="same")
    pp.write_csv(root/"leak.csv",rows)
    try:
        cli("audit","--manifest",root/"leak.csv")
    except ValueError as e:
        assert "Leakage" in str(e)
    else:
        raise AssertionError("leakage not detected")
    print("PASS: MP4 -> CFR, stub detector, timestamps, grouping, cache, leakage rejection")
