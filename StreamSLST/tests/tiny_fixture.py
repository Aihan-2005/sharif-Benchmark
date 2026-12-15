"""Offline random weights and fake data ONLY. No quality claims."""
import sys,json,os,torch
torch.manual_seed(42)
window=int(os.environ.get('SLT_WINDOW_SECONDS',4))
from pathlib import Path
import numpy as np
import sentencepiece as sp
from transformers import MBart50Tokenizer, MBartForConditionalGeneration, MBartConfig
root=Path(sys.argv[1])
root.mkdir(parents=True,exist_ok=True)
data=root/'data'
for child in ('poses','vtt'):
    (data/child).mkdir(parents=True,exist_ok=True)
texts=['امروز هوا خوب است','سلام حال شما چطور است','صبح بخیر','سلام']
(root/'text').write_text('\n'.join(texts))
sp.SentencePieceTrainer.train(input=str(root/'text'),model_prefix=str(root/'toy'),vocab_size=80,hard_vocab_limit=False,minloglevel=2)
t=MBart50Tokenizer(vocab_file=str(root/'toy.model'),src_lang='fa_IR',tgt_lang='fa_IR')
t.save_pretrained(root/'source')
MBartForConditionalGeneration(MBartConfig(vocab_size=len(t),d_model=64,encoder_layers=1,decoder_layers=3,encoder_attention_heads=8,decoder_attention_heads=8,encoder_ffn_dim=256,decoder_ffn_dim=256,scale_embedding=True)).save_pretrained(root/'source')
rng=np.random.default_rng(47)
for i,line in enumerate(texts):
    pose=rng.uniform(0,512,(window*15,133,3)).astype('float32')
    pose[:,:,2]=0.9
    np.save(data/'poses'/f'v{i}.npy',pose)
    (data/'vtt'/f'v{i}.vtt').write_text('WEBVTT\n\n00:00:00.120 --> 00:00:01.830\n'+line+'\n\n00:00:02.063 --> 00:00:03.950\nسلام\n\n')
(data/'metadata.json').write_text(json.dumps(dict(canvas=[512,512],fps=15,window_seconds=window)))
(data/'subset2episode.json').write_text(json.dumps(dict(train=['v0','v1'],val=['v2'],test=['v3'])))
