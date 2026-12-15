

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoTokenizer, MBartForCausalLM


from loader import DVCDataset
from utils import parse_vtt
from config import VTT_DIR, MBART_NAME, TGT_LANG, TRIMMED_TOKENIZER_DIR, TRIMMED_MBART_DIR, DATASET


def main():
    print(f'Trimming for DATASET={DATASET}, MBART={MBART_NAME}, TGT_LANG={TGT_LANG}')
    print(f'Output dirs: {TRIMMED_TOKENIZER_DIR}, {TRIMMED_MBART_DIR}')
    subtitles = []
    for video_id in DVCDataset.load_subset('train'):
        vtt_path = VTT_DIR / f'{video_id}.vtt'
        try: subtitles.extend([sub['text'] for sub in parse_vtt(vtt_path)])
        except FileNotFoundError:
            if DATASET == 'PERSIAN': raise
            print(f'missing {vtt_path}')
        
    print(f'Collected {len(subtitles)} training subtitles')
    if not subtitles: raise RuntimeError('No subtitles collected; cannot trim.')

    if DATASET == 'PERSIAN':
        from persian_tokenizer import build_compact_bundle
        build_compact_bundle(subtitles)
        return
    from hftrim.TokenizerTrimmer import TokenizerTrimmer
    from hftrim.ModelTrimmers import MBartTrimmer
    tokenizer = AutoTokenizer.from_pretrained(MBART_NAME, src_lang=TGT_LANG, tgt_lang=TGT_LANG, use_fast=False)
    tt = TokenizerTrimmer(tokenizer)
    tt.make_vocab(subtitles)
    tt.make_tokenizer()
    tt.trimmed_tokenizer.save_pretrained(TRIMMED_TOKENIZER_DIR)
    print(f'Saved trimmed tokenizer ({len(tt.trimmed_vocab_ids)} ids) to {TRIMMED_TOKENIZER_DIR}')

    model = MBartForCausalLM.from_pretrained(MBART_NAME)
    mt = MBartTrimmer(model, model.config, tt.trimmed_tokenizer)
    mt.make_weights(tt.trimmed_vocab_ids)
    mt.make_model()
    mt.trimmed_model.save_pretrained(TRIMMED_MBART_DIR)
    print(f'Saved trimmed mBART to {TRIMMED_MBART_DIR}')


if __name__ == '__main__':
    main()