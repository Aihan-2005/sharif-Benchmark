

import argparse
import pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from datasets import Base_Dataset, load_part_kp, load_support_rgb_dict
from models import Uni_Sign
from train_persian import move
from torchvision import transforms

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--pose",type=Path,required=True)
    p.add_argument("--rgb-video",type=Path)
    p.add_argument("--beams",type=int,default=4)
    a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(a.checkpoint,map_location="cpu")
    cfg=ckpt["persian_config"]
    if cfg["rgb"] != bool(a.rgb_video):
        p.error("RGB checkpoint requires --rgb-video; pose-only checkpoint does not")
    args=SimpleNamespace(dataset="PERSIAN",hidden_dim=256,rgb_support=cfg["rgb"],label_smoothing=.1,
                         max_target_length=cfg["max_target_length"])
    model=Uni_Sign(args)
    model.load_state_dict(ckpt["model"],strict=True)
    model.to(device).eval()
    with a.pose.open("rb") as f: pose=pickle.load(f)
    n=len(pose["scores"])
    if not n: raise ValueError("Empty pose clip")
    idx=np.linspace(0,n-1,min(n,cfg["max_length"]),dtype=int)
    sk,conf=pose["keypoints"][idx],pose["scores"][idx]
    parts=load_part_kp(sk,conf,force_ok=True)
    rgb={}
    if a.rgb_video:
        t=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        np.random.seed(42)
        rgb=load_support_rgb_dict(idx,sk,conf,str(a.rgb_video),t)
    ds=Base_Dataset()
    ds.rgb_support=cfg["rgb"]
    src,_=ds.collate_fn([(a.pose.stem,parts,"","",rgb)])
    with torch.inference_mode():
        ids=model.generate(model(move(src,device)),cfg["max_target_length"],a.beams)
    print(model.mt5_tokenizer.batch_decode(ids,skip_special_tokens=True)[0])
if __name__=="__main__": main()
