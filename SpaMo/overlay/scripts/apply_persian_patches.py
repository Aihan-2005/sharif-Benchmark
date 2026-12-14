import argparse
from pathlib import Path


def replace_if_found(path, old, new):
    text = path.read_text(encoding="utf-8")
    if new in text:
        return False
    if old not in text:
        raise RuntimeError(f"Expected source pattern not found in {path}: {old[:90]!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    root = Path(parser.parse_args().root)

    t5 = root / "spamo/t5_slt.py"
    replace_if_found(
        t5,
        "        num_in_context: int = 0,\n        lora_r: int = 16,",
        "        num_in_context: int = 0,\n        metric_tokenizer: str = '13a',\n        lora_r: int = 16,",
    )
    replace_if_found(
        t5,
        "        self.num_in_context = num_in_context\n",
        "        self.num_in_context = num_in_context\n        self.metric_tokenizer = metric_tokenizer\n",
    )
    replace_if_found(
        t5,
        "self.t5_model = T5ForConditionalGeneration.from_pretrained(",
        "self.t5_model = AutoModelForSeq2SeqLM.from_pretrained(",
    )
    replace_if_found(
        t5,
        "            torch_dtype=torch.bfloat16, ",
        "            torch_dtype=(torch.float16 if torch.cuda.is_available() else torch.float32), ",
    )
    replace_if_found(
        t5,
        "                num_beams=5,\n                max_length=self.max_txt_len,\n                top_p=0.9,\n                do_sample=True,",
        "                num_beams=self.beam_size,\n                max_length=self.max_txt_len,\n                do_sample=False,",
    )
    replace_if_found(
        t5,
        "            split='val',\n            # tokenizer='zh' if outputs['lang'][0] == 'Chinese' else '13a',\n            device=self.device",
        "            split='val',\n            tokenizer=self.metric_tokenizer,\n            device=self.device",
    )
    replace_if_found(
        t5,
        "            split='test',\n            device=self.device",
        "            split='test',\n            tokenizer=self.metric_tokenizer,\n            device=self.device",
    )

    main_py = root / "main.py"
    replace_if_found(
        main_py,
        "parser.add_argument(\n        '--test', type=bool, default=False,",
        "parser.add_argument(\n        '--test', type=str2bool, default=False, nargs='?', const=True,",
    )
    replace_if_found(
        main_py,
        "parser.add_argument(\n        '--no_test', type=bool, default=True,",
        "parser.add_argument(\n        '--no_test', type=str2bool, default=True, nargs='?', const=True,",
    )
    print("SpaMo Persian patches applied.")
    print("Changed: AutoModelForSeq2SeqLM/mT5 loading, Persian BLEU tokenizer, deterministic beam decoding, CLI booleans.")


if __name__ == "__main__":
    main()
