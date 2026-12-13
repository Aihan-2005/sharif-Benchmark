import argparse, json, os, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from phase1.signet_dataset import PersianVTTSignetDataset, collate_signet

PINNED_COMMIT = "80077da4e148980fb2b389a8b4ced86b8669fe75"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_official_model(root,args):
    source = root/"third_party"/"SIGNET"/"source"
    if not (source/"models"/"signet.py").exists():
        raise FileNotFoundError("Official SIGNET not found. Run bash scripts/get_official_signet.sh")
    if not (root/"pretrained_weight"/"mt5-base"/"config.json").exists():
        raise FileNotFoundError("mT5-base missing. Run python scripts/download_mt5.py")
    sys.path.insert(0,str(source))
    from models.signet import SignetModel  # original upstream class; not patched
    model_args = SimpleNamespace(
        hidden_dim=256, dataset="PersianCustom", use_lora=True,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, lora_target_modules=["q","v"],
        label_smoothing=args.label_smoothing
    )
    model = SignetModel(model_args)
    # Runtime prompt language only; no module or forward method is modified.
    model.lang = args.language
    return model

def move_src(src,device):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in src.items()}

def save_ckpt(path,model,optimizer,epoch,best_val,args):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    state = model.state_dict()
    visual = {k:v.detach().cpu() for k,v in state.items() if not k.startswith("mt5_model.")}
    torch.save({
        "model":state,"visual_state":visual,"optimizer":optimizer.state_dict(),
        "epoch":epoch,"best_val_loss":best_val,"args":vars(args),
        "upstream_commit":PINNED_COMMIT,"architecture_modified":False
    },path)

def epoch_pass(model,loader,optimizer,device,args,training,scaler):
    model.train(training)
    total,count = 0.0,0
    if training: optimizer.zero_grad(set_to_none=True)
    for step,(src,tgt,names) in enumerate(loader,1):
        src = move_src(src,device)
        amp = bool(args.amp and device.type=="cuda")
        use_bf16 = amp and args.amp_dtype=="bf16" and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):
                out = model(src,tgt)
                loss = out["loss"]
            if training:
                remainder = len(loader) % max(1, args.grad_accum)
                effective_accum = remainder if (remainder and step > len(loader) - remainder) else max(1, args.grad_accum)
                scaled = loss/effective_accum
                if scaler.is_enabled(): scaler.scale(scaled).backward()
                else: scaled.backward()
                if step%args.grad_accum==0 or step==len(loader):
                    trainable = [p for p in model.parameters() if p.requires_grad]
                    if scaler.is_enabled(): scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable,args.grad_clip)
                    if scaler.is_enabled(): scaler.step(optimizer); scaler.update()
                    else: optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        bs = len(names); total += float(loss.detach().float().cpu())*bs; count += bs
        if training and step%args.log_every==0:
            print(f"  step {step}/{len(loader)} loss={float(loss.detach().float().cpu()):.4f}")
    return total/max(1,count)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train-jsonl",required=True); ap.add_argument("--val-jsonl",required=True)
    ap.add_argument("--output-dir",default="outputs/signet_single")
    ap.add_argument("--epochs",type=int,default=30); ap.add_argument("--batch-size",type=int,default=2)
    ap.add_argument("--grad-accum",type=int,default=4); ap.add_argument("--max-frames",type=int,default=300)
    ap.add_argument("--num-workers",type=int,default=2)
    ap.add_argument("--lr-visual",type=float,default=2e-4); ap.add_argument("--lr-lora",type=float,default=5e-5)
    ap.add_argument("--weight-decay",type=float,default=0.01); ap.add_argument("--grad-clip",type=float,default=1.0)
    ap.add_argument("--label-smoothing",type=float,default=0.1)
    ap.add_argument("--lora-rank",type=int,default=8); ap.add_argument("--lora-alpha",type=int,default=16)
    ap.add_argument("--lora-dropout",type=float,default=0.1); ap.add_argument("--language",default="Persian")
    ap.add_argument("--device",default="auto"); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--amp",action="store_true"); ap.add_argument("--amp-dtype",choices=["fp16","bf16"],default="bf16")
    ap.add_argument("--log-every",type=int,default=20); ap.add_argument("--max-new-tokens",type=int,default=64)
    ap.add_argument("--num-beams",type=int,default=4)
    args=ap.parse_args()

    root=Path(__file__).resolve().parents[2]; os.chdir(root); seed_all(args.seed)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    print("Project root:",root,"| Device:",device)
    if device.type=="cuda": print("GPU:",torch.cuda.get_device_name(device))

    train_ds=PersianVTTSignetDataset(args.train_jsonl,root,args.max_frames,True)
    val_ds=PersianVTTSignetDataset(args.val_jsonl,root,args.max_frames,False)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,
        pin_memory=device.type=="cuda",collate_fn=collate_signet,persistent_workers=args.num_workers>0)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,
        pin_memory=device.type=="cuda",collate_fn=collate_signet,persistent_workers=args.num_workers>0)

    model=load_official_model(root,args).to(device)
    model.mt5_model.config.use_cache=False
    tok=model.mt5_tokenizer
    long=[]
    for row in train_ds.rows[:min(5000,len(train_ds.rows))]:
        n=len(tok(row["text"],truncation=False)["input_ids"])
        if n>50: long.append((row["sample_id"],n))
    if long:
        print(f"[WARNING] {len(long)} checked captions exceed the official 50-token target limit and will be truncated. Examples: {long[:8]}")

    visual,lora=[],[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            (lora if name.startswith("mt5_model.") else visual).append(p)
    optimizer=torch.optim.AdamW([
        {"params":visual,"lr":args.lr_visual},
        {"params":lora,"lr":args.lr_lora}
    ],weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1,args.epochs))
    scaler=torch.cuda.amp.GradScaler(enabled=(args.amp and device.type=="cuda" and args.amp_dtype=="fp16"))
    outdir=Path(args.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    best=float("inf")

    for ep in range(1,args.epochs+1):
        print(f"\nEpoch {ep}/{args.epochs}")
        tr=epoch_pass(model,train_loader,optimizer,device,args,True,scaler)
        va=epoch_pass(model,val_loader,optimizer,device,args,False,scaler)
        scheduler.step()
        rec={"epoch":ep,"train_loss":tr,"val_loss":va}
        with (outdir/"history.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(rec)+"\n")
        print(f"train_loss={tr:.5f} val_loss={va:.5f}")
        save_ckpt(outdir/"last.pt",model,optimizer,ep,best,args)
        if va<best:
            best=va; save_ckpt(outdir/"best.pt",model,optimizer,ep,best,args)
            print("Saved best.pt")

    model.eval(); examples=[]
    with torch.no_grad():
        for bi,(src,tgt,names) in enumerate(val_loader):
            src=move_src(src,device)
            amp_on = bool(args.amp and device.type == "cuda")
            final_dtype = torch.bfloat16 if (amp_on and args.amp_dtype == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.autocast(device_type=device.type,dtype=final_dtype,enabled=amp_on):
                out=model(src,tgt)
                gen=model.generate(out,max_new_tokens=args.max_new_tokens,num_beams=args.num_beams)
            pred=tok.batch_decode(gen,skip_special_tokens=True)
            examples.extend({"sample_id":n,"reference":r,"prediction":p} for n,r,p in zip(names,tgt["gt_sentence"],pred))
            if bi>=4: break
    (outdir/"val_generations.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Done. Best validation loss={best:.5f}; outputs={outdir}")

if __name__=="__main__": main()
