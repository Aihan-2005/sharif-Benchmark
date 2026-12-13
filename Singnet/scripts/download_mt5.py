from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "pretrained_weight" / "mt5-base"
DEST.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="google/mt5-base", local_dir=str(DEST))
print(f"mT5-base downloaded to: {DEST}")
