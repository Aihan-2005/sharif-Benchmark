import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def normalize_persian(text):
    text = str(text or "").translate(str.maketrans({
        "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه",
    }))
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = re.sub(r"[ \t\r\n]+", " ", text).strip()
    return text


def canonical_split(value):
    value = str(value).strip().lower()
    if value in {"val", "valid", "validation"}:
        return "dev"
    if value in {"training"}:
        return "train"
    if value in {"testing"}:
        return "test"
    return value


def read_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8-sig") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PersianManifestDataset(Dataset):
    """
    SpaMo-compatible feature dataset.
    Manifest: id, video_path, text, split.
    Optional: spatial_feature, temporal_feature, gloss.
    """

    def __init__(
        self,
        manifest_path,
        feature_root="./data/features",
        mode="train",
        spatial=True,
        spatiotemporal=True,
        lang="Persian",
        max_frame_len=512,
        **kwargs,
    ):
        self.manifest_path = Path(manifest_path)
        self.manifest_dir = self.manifest_path.parent
        self.feature_root = Path(feature_root)
        self.mode = canonical_split(mode)
        self.spatial = bool(spatial)
        self.spatiotemporal = bool(spatiotemporal)
        self.lang = lang
        self.max_frame_len = int(max_frame_len)
        if not (self.spatial or self.spatiotemporal):
            raise ValueError("At least one feature stream must be enabled.")

        self.rows = [
            row for row in read_manifest(self.manifest_path)
            if canonical_split(row.get("split", "")) == self.mode
        ]
        if not self.rows:
            raise ValueError(f"No records found for split={self.mode!r}.")
        seen = set()
        for row in self.rows:
            sid = str(row.get("id", "")).strip()
            if not sid or sid in seen:
                raise ValueError(f"Empty or duplicate sample id in split {self.mode}: {sid!r}")
            seen.add(sid)
            if not normalize_persian(row.get("text", "")):
                raise ValueError(f"Empty translation for sample {sid!r}")

    def __len__(self):
        return len(self.rows)

    def _feature_path(self, row, column, stream):
        value = str(row.get(column, "") or "").strip()
        if value:
            path = Path(value)
            return path if path.is_absolute() else self.manifest_dir / path
        return self.feature_root / stream / self.mode / f"{row['id']}.npy"

    @staticmethod
    def _load(path, expected_dim, label, sample_id):
        if not path.is_file():
            raise FileNotFoundError(
                f"{label} feature missing for {sample_id}: {path}. "
                "Run scripts/extract_persian_features.py first."
            )
        array = np.load(path, allow_pickle=False)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(f"{label} feature must be non-empty [T,D], got {array.shape}: {path}")
        if array.shape[1] != expected_dim:
            raise ValueError(
                f"{sample_id}: {label} feature dimension must be {expected_dim}, "
                f"but got {array.shape[1]}."
            )
        return torch.from_numpy(np.asarray(array, dtype=np.float32))

    def __getitem__(self, index):
        row = self.rows[index]
        sid = str(row["id"]).strip()
        pixel_value = None
        glor_value = None

        if self.spatial:
            pixel_value = self._load(
                self._feature_path(row, "spatial_feature", "spatial"),
                2048, "Spatial", sid,
            )
            if self.max_frame_len > 0 and len(pixel_value) > self.max_frame_len:
                ids = torch.linspace(0, len(pixel_value) - 1, self.max_frame_len).long()
                pixel_value = pixel_value[ids]

        if self.spatiotemporal:
            glor_value = self._load(
                self._feature_path(row, "temporal_feature", "temporal"),
                1024, "Temporal", sid,
            )

        return {
            "pixel_value": pixel_value if pixel_value is not None else torch.empty((0, 2048)),
            "glor_value": glor_value,
            "bool_mask_pos": None,
            "text": normalize_persian(row["text"]),
            "gloss": str(row.get("gloss", "")),
            "id": sid,
            "num_frames": len(pixel_value) if pixel_value is not None else 0,
            "lang": self.lang,
            "en_text": str(row.get("en_text", "")),
            "fr_text": str(row.get("fr_text", "")),
            "es_text": str(row.get("es_text", "")),
            "vid_path": str(row.get("video_path", "")),
        }

    @staticmethod
    def collate_fn(batch):
        # The original AbstractSLT.get_inputs expects a list of sample dictionaries.
        return batch
