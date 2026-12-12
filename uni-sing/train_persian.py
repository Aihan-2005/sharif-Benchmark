"""Train the original Uni_Sign on Persian captions. Single GPU, explicit dev/test separation."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from sacrebleu.metrics import BLEU, CHRF
from config import train_label_paths, dev_label_paths, test_label_paths, mt5_path
from datasets import S2T_Dataset
from models import Uni_Sign


def move(src, device):
    return {k: (v.to(device, dtype=torch.float32 if v.is_floating_point() else v.dtype,
                     non_blocking=True) if torch.is_tensor(v) else v) for k,v in src.items()}


def loader(path, args, phase):
    ds = S2T_Dataset(path, args, phase)
    if not len(ds):
        raise ValueError(f"Empty {phase} dataset")
    return DataLoader(ds, batch_size=args.batch_size, shuffle=phase=="train",
                      num_workers=args.workers, collate_fn=ds.collate_fn, pin_memory=True)


@torch.no_grad()
def evaluate(model, batches, args, device):
    model.eval()
    preds, refs, names = [], [], []
    # Original RGB support chooses low-confidence hand crops randomly. Fix RNG for repeatability.
    np.random.seed(args.seed)
    for src, tgt in batches:
        pre = model(move(src,device))
        tok = model.generate(pre,args.max_target_length,args.beams)
        preds.extend(model.mt5_tokenizer.batch_decode(tok,skip_special_tokens=True))
        refs.extend(tgt["gt_sentence"])
        names.extend(src["name_batch"])
    return {"bleu":BLEU(tokenize="intl").corpus_score(preds,[refs]).score,
            "chrf++":CHRF(word_order=2).corpus_score(preds,[refs]).score}, [
                dict(name=n,prediction=p,reference=r) for n,p,r in zip(names,preds,refs)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, help="Trusted upstream Uni-Sign checkpoint or our model")
    p.add_argument("--eval-only", choices=["dev","test"])
    p.add_argument("--rgb", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-length", type=int, default=320)
    p.add_argument("--max-target-length", type=int, default=96)
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accum,a.max_length,a.max_target_length,a.beams) < 1:
        p.error("Positive lengths/epochs/batches required")
    if a.eval_only and not a.init_checkpoint:
        p.error("--eval-only requires --init-checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this training entry point")
    if a.bf16 and not torch.cuda.is_bf16_supported():
        p.error("BF16 not available")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device("cuda")
    args=SimpleNamespace(**vars(a),dataset="PERSIAN",hidden_dim=256,rgb_support=a.rgb,label_smoothing=.1)
    model=Uni_Sign(args)
    if a.init_checkpoint:
        # Only load trusted checkpoints: legacy upstream files use pickle.
        ckpt=torch.load(a.init_checkpoint,map_location="cpu")
        if "persian_config" in ckpt:
            expected=ckpt["persian_config"]
            if expected["rgb"]!=a.rgb:
                raise ValueError("RGB/pose checkpoint mismatch")
        model.load_state_dict(ckpt["model"],strict=True)
    model.to(device)
    a.out.mkdir(parents=True,exist_ok=True)
    dev=loader(dev_label_paths["PERSIAN"],args,"dev") if a.eval_only!="test" else None
    if a.eval_only:
        batches=dev if a.eval_only=="dev" else loader(test_label_paths["PERSIAN"],args,"test")
        metrics,rows=evaluate(model,batches,args,device)
        (a.out/f"{a.eval_only}_predictions.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        (a.out/f"{a.eval_only}_metrics.json").write_text(json.dumps(metrics,indent=2))
        print(metrics); return
    train=loader(train_label_paths["PERSIAN"],args,"train")
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    total=a.epochs*((len(train)+a.accum-1)//a.accum)
    from transformers import get_linear_schedule_with_warmup
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.05*total),total)
    best=-1
    for epoch in range(a.epochs):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses=[]
        for i,(src,tgt) in enumerate(train):
            group_size=min(a.accum,len(train)-(i//a.accum)*a.accum)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=a.bf16):
                loss=model(move(src,device),tgt)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {i}")
            (loss/group_size).backward()
            losses.append(float(loss.detach()))
            if (i+1)%a.accum==0 or i+1==len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        metrics,rows=evaluate(model,dev,args,device)
        print(f"epoch={epoch+1} loss={np.mean(losses):.4f} dev={metrics}",flush=True)
        if metrics["chrf++"]>best:
            best=metrics["chrf++"]
            torch.save({"model":model.state_dict(),"persian_config":{"rgb":a.rgb,"mt5":mt5_path,
                       "max_length":a.max_length,"max_target_length":a.max_target_length},
                       "epoch":epoch+1,"dev":metrics},a.out/"best.pt")
            (a.out/"dev_predictions.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            (a.out/"dev_metrics.json").write_text(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
