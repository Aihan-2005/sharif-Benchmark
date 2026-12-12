"""Compact mBART50 vocabulary, preserving pretrained rows and StreamSLST's cc25 label layout."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, MBartForCausalLM
from config import DATASET, MBART_NAME, TGT_LANG, TRIMMED_TOKENIZER_DIR, TRIMMED_MBART_DIR


class CompactPersianTokenizer:
    def __init__(self, path):
        path = Path(path)
        self.base = AutoTokenizer.from_pretrained(path / "base_tokenizer", use_fast=False,
                                                   src_lang=TGT_LANG, tgt_lang=TGT_LANG)
        self.old = json.loads((path / "compact_vocab.json").read_text())
        self.new = {old: new for new, old in enumerate(self.old)}
        self.vocab_size = len(self.old)
        for key in ("bos", "eos", "pad", "unk", "mask"):
            setattr(self, key + "_token_id", self.new[getattr(self.base, key + "_token_id")])
        self.mask_token = self.base.mask_token
        self.lang_code_to_id = {TGT_LANG: self.new[self.base.lang_code_to_id[TGT_LANG]]}

    def __len__(self):
        return self.vocab_size

    def encode(self, text, add_special_tokens=True, truncation=False, max_length=None):
        ids = [self.new.get(i, self.unk_token_id) for i in self.base.encode(text, add_special_tokens=False)]
        suffix = [self.eos_token_id, self.lang_code_to_id[TGT_LANG]] if add_special_tokens else []
        if truncation and max_length is not None:
            if max_length < len(suffix):
                raise ValueError("max_length too small")
            ids = ids[:max_length-len(suffix)]
        return ids + suffix

    def __call__(self, texts, add_special_tokens=True, truncation=False, padding=False,
                 max_length=None, return_tensors=None, **kwargs):
        rows = [self.encode(t, add_special_tokens, truncation, max_length)
                for t in ([texts] if isinstance(texts, str) else texts)]
        if padding == "max_length":
            if max_length is None:
                raise ValueError("max_length required")
            size = max_length
        elif padding:
            size = max(map(len, rows), default=0)
        else:
            size = None
        masks = [[1]*len(r) for r in rows]
        if size is not None:
            if any(len(r)>size for r in rows):
                raise ValueError("Padding length smaller than input")
            masks = [m+[0]*(size-len(m)) for m in masks]
            rows = [r+[self.pad_token_id]*(size-len(r)) for r in rows]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(rows, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, dtype=torch.long)}
        return {"input_ids": rows[0] if isinstance(texts, str) else rows,
                "attention_mask": masks[0] if isinstance(texts, str) else masks}

    def decode(self, ids, **kwargs):
        ids = [self.old[int(i)] if 0 <= int(i) < self.vocab_size else self.base.unk_token_id for i in ids]
        return self.base.decode(ids, **kwargs)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]


def load_tokenizer():
    if DATASET == "PERSIAN":
        return CompactPersianTokenizer(TRIMMED_TOKENIZER_DIR)
    return AutoTokenizer.from_pretrained(TRIMMED_TOKENIZER_DIR)


def build_compact_bundle(texts):
    target = Path(TRIMMED_TOKENIZER_DIR)
    if (target / "compact_vocab.json").exists():
        raise FileExistsError(f"{target} exists; use a new SLT_PERSIAN_MBART directory")
    base = AutoTokenizer.from_pretrained(MBART_NAME, use_fast=False, src_lang=TGT_LANG, tgt_lang=TGT_LANG)
    ids = {getattr(base, k+"_token_id") for k in ("bos", "eos", "pad", "unk", "mask")}
    ids.add(base.lang_code_to_id[TGT_LANG])
    for sentence in texts:
        ids.update(base.encode(sentence, add_special_tokens=False))
    old = sorted(ids)
    mapping = {i: j for j, i in enumerate(old)}
    model = MBartForCausalLM.from_pretrained(MBART_NAME)
    input_rows = model.get_input_embeddings().weight.detach()[old].clone()
    output_rows = model.get_output_embeddings().weight.detach()[old].clone()
    model.resize_token_embeddings(len(old), mean_resizing=False)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(input_rows)
        model.get_output_embeddings().weight.copy_(output_rows)
    for cfg in (model.config, model.generation_config):
        for key in ("bos", "eos", "pad"):
            setattr(cfg, key+"_token_id", mapping[getattr(base, key+"_token_id")])
        cfg.decoder_start_token_id = mapping[base.lang_code_to_id[TGT_LANG]]
        cfg.forced_eos_token_id = mapping[base.eos_token_id]
        cfg.forced_bos_token_id = None
    # MBartScaledWordEmbedding.padding_idx is an attribute, not a tensor.
    model.get_input_embeddings().padding_idx = mapping[base.pad_token_id]
    target.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(target / "base_tokenizer")
    model.save_pretrained(TRIMMED_MBART_DIR)
    (target / "compact_vocab.json").write_text(json.dumps(old))
    print(f"Saved {len(old)} token rows from {MBART_NAME}")
