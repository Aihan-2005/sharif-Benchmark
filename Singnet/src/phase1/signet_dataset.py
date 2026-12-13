from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from phase1.common import read_jsonl

BODY_IDX = np.asarray([0,3,4,5,6,7,8,9,10], dtype=np.int64)
FACE_IDX = np.asarray(list(range(23,40,2)) + list(range(83,91)) + [53], dtype=np.int64)
CONF_THR = 0.3

@lru_cache(maxsize=8)
def load_pose_mmap(path):
    return np.load(path, mmap_mode="r")

def crop_scale_body(motion, thr=CONF_THR):
    # Equations copied from official SIGNET source/data/datasets.py::crop_scale.
    result = motion.copy()
    valid = motion[motion[...,2] > thr][:,:2]
    if len(valid) < 4: return np.zeros_like(motion), 0.0
    xmin,xmax = float(valid[:,0].min()),float(valid[:,0].max())
    ymin,ymax = float(valid[:,1].min()),float(valid[:,1].max())
    scale = max(xmax-xmin,ymax-ymin)
    if scale == 0: return np.zeros_like(motion),0.0
    xs,ys = (xmin+xmax-scale)/2.0,(ymin+ymax-scale)/2.0
    result[...,:2] = (motion[...,:2]-np.asarray([xs,ys],dtype=np.float32))/scale
    result[...,:2] = (result[...,:2]-0.5)*2.0
    result = np.clip(result,-1,1)
    result[result[...,2] <= thr] = 0.0
    return result,scale

def make_signet_parts(pose):
    # The 4 groups and point indices follow official SIGNET load_part_kp().
    pose = np.asarray(pose,dtype=np.float32)
    if pose.ndim != 3 or pose.shape[1:] != (133,3):
        raise ValueError(f"Expected [T,133,3], got {pose.shape}")
    pose = np.nan_to_num(pose,nan=0.0,posinf=0.0,neginf=0.0)
    xy, conf = pose[...,:2], np.clip(pose[...,2],0,1)
    body = np.concatenate([xy[:,BODY_IDX],conf[:,BODY_IDX,None]],axis=-1)
    body,scale = crop_scale_body(body)

    def hand(indices):
        coords = xy[:,indices].copy()
        scores = conf[:,indices].copy()
        coords = coords-coords[:,0:1,:]  # wrist-relative, as in SIGNET
        out = np.concatenate([coords,scores[...,None]],axis=-1)
        if scale == 0: return np.zeros_like(out,dtype=np.float32)
        out[...,:2] = np.clip(out[...,:2]/scale,-1,1)
        out[out[...,2] <= CONF_THR] = 0.0
        return out.astype(np.float32)

    left = hand(np.arange(91,112))
    right = hand(np.arange(112,133))
    face_xy = xy[:,FACE_IDX].copy()
    face_scores = conf[:,FACE_IDX]
    face_xy = face_xy-face_xy[:,-1:,:]  # face anchor index 53
    face = np.concatenate([face_xy,face_scores[...,None]],axis=-1)
    if scale == 0: face = np.zeros_like(face,dtype=np.float32)
    else:
        face[...,:2] = np.clip(face[...,:2]/scale,-1,1)
        face[face[...,2] <= CONF_THR] = 0.0

    return {
        "body": torch.from_numpy(body.astype(np.float32)),
        "left": torch.from_numpy(left),
        "right": torch.from_numpy(right),
        "face_all": torch.from_numpy(face.astype(np.float32)),
    }

class PersianVTTSignetDataset(Dataset):
    def __init__(self,jsonl_path,project_root,max_frames=300,training=False):
        self.rows = read_jsonl(jsonl_path)
        self.root = Path(project_root)
        self.max_frames = int(max_frames)
        self.training = bool(training)
        if not self.rows: raise ValueError(f"No samples found in {jsonl_path}")

    def __len__(self): return len(self.rows)

    def __getitem__(self,idx):
        row = self.rows[idx]
        p = Path(row["pose_path"])
        if not p.is_absolute(): p = self.root/p
        full = load_pose_mmap(str(p.resolve()))
        clip = np.asarray(full[int(row["start_frame"]):int(row["end_frame"])],dtype=np.float32)
        if len(clip) == 0: raise ValueError(f"Empty clip: {row['sample_id']}")
        if len(clip) > self.max_frames:
            if self.training:
                inds = np.sort(np.random.choice(len(clip),self.max_frames,replace=False))
            else:
                inds = np.linspace(0,len(clip)-1,self.max_frames).round().astype(np.int64)
            clip = clip[inds]
        return {"sample_id":row["sample_id"],"text":row["text"],"parts":make_signet_parts(clip)}

def collate_signet(batch):
    max_t = max(x["parts"]["body"].shape[0] for x in batch)
    lengths = [x["parts"]["body"].shape[0] for x in batch]
    src = {}
    for part in ("body","left","right","face_all"):
        vals = []
        for x in batch:
            z = x["parts"][part]
            pad = max_t-z.shape[0]
            if pad > 0: z = torch.cat([z,z[-1:].expand(pad,-1,-1)],dim=0)
            vals.append(z)
        src[part] = torch.stack(vals,dim=0)
    mask = torch.zeros((len(batch),max_t),dtype=torch.long)
    for i,n in enumerate(lengths): mask[i,:n] = 1
    src["attention_mask"] = mask
    tgt = {"gt_sentence":[x["text"] for x in batch]}
    names = [x["sample_id"] for x in batch]
    return src,tgt,names
