"""Label-free sliding-window Persian subtitle generation from cached .npy or raw MP4."""
import argparse
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from transformers import DeformableDetrConfig
from config import (DATASET, FPS, BACKBONE, WINDOW_DURATION_SECONDS, TGT_LANG,
                    TRIMMED_TOKENIZER_DIR)
from captioners import MBartDecoderCaptioner, LSTMCaptioner
from pdvc import DeformableDetrForObjectDetection
from persian_tokenizer import load_tokenizer
from poses.preprocessing import normalize_keypoints, threshold_confidence
from postprocess import post_process_object_detection
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from prepare_persian import make_detector, resample, extract_cfr, stream_pose, write_vtt


def window_starts(n,w,stride):
    if n<=w: return [0]
    result=list(range(0,n-w+1,stride))
    if result[-1]!=n-w: result.append(n-w)
    return result


def iou(a,b):
    overlap=max(0,min(a["end"],b["end"])-max(a["start"],b["start"]))
    union=max(a["end"],b["end"])-min(a["start"],b["start"])
    return overlap/union if union>0 else 0


def nms(events,threshold):
    kept=[]
    for event in sorted(events,key=lambda e:e["score"],reverse=True):
        if all(iou(event,x)<threshold for x in kept):
            kept.append(event)
    return sorted(kept,key=lambda e:e["start"])


def load_model(path,device):
    manifest=json.loads((path/"persian_run.json").read_text())
    digest=sha256((Path(TRIMMED_TOKENIZER_DIR)/"compact_vocab.json").read_bytes()).hexdigest()
    if (manifest["mode"]!=2 or manifest["fps"]!=FPS or manifest["window_seconds"]!=WINDOW_DURATION_SECONDS
        or manifest["backbone"]!=BACKBONE or manifest["vocabulary_sha256"]!=digest):
        raise ValueError("Checkpoint/tokenizer/fps/window/backbone mismatch")
    m,d=manifest["model"],manifest["data"]
    if not m["with_box_refine"]:
        raise ValueError("Inference requires learned temporal proposals")
    t=load_tokenizer()
    config=DeformableDetrConfig.from_pretrained(path)
    model=DeformableDetrForObjectDetection(config,
        captioner_class=MBartDecoderCaptioner if m["captioner_type"]=="mbart" else LSTMCaptioner,
        vocab_size=t.vocab_size, bos_token_id=t.bos_token_id,eos_token_id=t.eos_token_id,
        pad_token_id=t.pad_token_id,decoder_start_token_id=t.lang_code_to_id[TGT_LANG],
        num_cap_layers=m["num_cap_layers"],cap_dropout_rate=m["cap_dropout_rate"],
        max_event_tokens=d["max_event_tokens"],max_events=d["max_events"],contrastive_mode=False)
    model.load_state_dict(torch.load(path/"pytorch_model.bin",map_location="cpu",weights_only=True),strict=True)
    return model.to(device).eval(),t


@torch.inference_mode()
def predict(pose,model,t,device,threshold,nms_threshold,stride_ratio,use_count=False):
    if pose.ndim!=3 or pose.shape[1:]!=(133,3) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError("Expected finite nonempty [T,133,3] pose on the 512x512 canvas")
    w=int(FPS*WINDOW_DURATION_SECONDS)
    events=[]
    for start in window_starts(len(pose),w,max(1,int(w*stride_ratio))):
        window=threshold_confidence(normalize_keypoints(pose[start:start+w].copy()))
        n=len(window)
        mask=torch.arange(w,device=device)[None,:]<n
        padded=np.zeros((w,*window.shape[1:]),dtype=np.float32)
        padded[:n]=window
        outputs=model(pixel_values=torch.from_numpy(padded).unsqueeze(0).to(device),pixel_mask=mask)
        result=post_process_object_detection(outputs,top_k=0,threshold=threshold,
                                           target_lengths=torch.tensor([w],device=device),tokenizer=t)[0]
        limit=int(outputs.pred_counts.argmax(-1).item()) if use_count else len(result["event_scores"])
        for box,score,caption in zip(result["event_ranges"][:limit],result["event_scores"][:limit],result["event_captions"][:limit]):
            low,high=[max(0,min(n,float(x))) for x in box]
            if (high-low)/FPS>=.25 and caption.strip():
                events.append(dict(start=(start+low)/FPS,end=(start+high)/FPS,
                                   score=float(score),text=" ".join(caption.split())))
    return nms(events,nms_threshold)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pose",type=Path,help="Prepared .npy")
    inputs.add_argument("--pose-dir",type=Path,help="Directory of .npy files; --split limits IDs")
    inputs.add_argument("--video",type=Path,help="Raw MP4; requires preprocessing deps in this environment")
    p.add_argument("--split",choices=["val","test"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threshold",type=float,default=.3)
    p.add_argument("--nms",type=float,default=.5)
    p.add_argument("--stride",type=float,default=.5)
    p.add_argument("--use-count",action="store_true",help="Limit each window by the predicted counter")
    p.add_argument("--detector-device",choices=["cuda","cpu"],default="cpu")
    p.add_argument("--detector-mode",choices=["performance","balanced","lightweight"],default="performance")
    a=p.parse_args()
    if DATASET!="PERSIAN" or not 0<=a.threshold<=1 or not 0<a.nms<=1 or not 0<a.stride<=1:
        p.error("Set DATASET=PERSIAN and valid thresholds")
    if a.split and not a.pose_dir: p.error("--split requires --pose-dir")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.video:
        with tempfile.TemporaryDirectory() as temp:
            video=Path(temp)/"cfr.mp4"
            resample(a.video,video,FPS)
            pose,stats=extract_cfr(video,make_detector(a.detector_device,a.detector_mode))
            raw_pose=stream_pose(pose)
        print("Pose QC:",stats)
        items=[(a.video.stem,raw_pose)]
    elif a.pose: items=[(a.pose.stem,a.pose)]
    elif a.split:
        from loader import DVCDataset
        items=[(name,a.pose_dir/f"{name}.npy") for name in DVCDataset.load_subset(a.split)]
    else: items=[(p.stem,p) for p in sorted(a.pose_dir.glob("*.npy"))]
    model,t=load_model(a.checkpoint,device)
    for name,item in items:
        pose=np.load(item) if isinstance(item,Path) else item
        events=predict(pose,model,t,device,a.threshold,a.nms,a.stride,a.use_count)
        write_vtt(a.out/f"{name}.vtt",events)
        (a.out/f"{name}.json").write_text(json.dumps(events,ensure_ascii=False,indent=2))
        print(name,len(events),flush=True)


if __name__=="__main__": main()
