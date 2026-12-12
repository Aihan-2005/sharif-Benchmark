"""Video-level, reference-independent inference evaluation on the chosen split."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sacrebleu.metrics import BLEU, CHRF
from config import VTT_DIR, SUBSET_JSON
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from prepare_persian import read_vtt


def iou(a,b):
    overlap=max(0,min(a["end"],b["end"])-max(a["start"],b["start"]))
    union=max(a["end"],b["end"])-min(a["start"],b["start"])
    return overlap/union if union else 0.


def match(pred,ref,threshold):
    if not pred or not ref: return []
    matrix=np.array([[iou(p,r) for r in ref] for p in pred])
    good=matrix>=threshold
    # Maximize number of valid matches first, and IoU second.
    rows,cols=linear_sum_assignment(-(good*(max(matrix.shape)+1)+matrix))
    return [(i,j) for i,j in zip(rows,cols) if good[i,j]]


def text_scores(pred,ref):
    return dict(bleu=BLEU(tokenize="intl").corpus_score(pred,[ref]).score,
                chrf_pp=CHRF(word_order=2).corpus_score(pred,[ref]).score) if pred else dict(bleu=0.,chrf_pp=0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred",type=Path,required=True)
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    ids=json.loads(SUBSET_JSON.read_text())[a.split]
    corpus=[]
    for name in ids:
        refs=read_vtt(VTT_DIR/f"{name}.vtt")
        preds=read_vtt(a.pred/f"{name}.vtt")
        corpus.append((preds,refs))
    report={"split":a.split,"videos":len(corpus),"video_text":text_scores(
        [" ".join(c["text"] for c in ps) for ps,rs in corpus],
        [" ".join(c["text"] for c in rs) for ps,rs in corpus])}
    for threshold in (.3,.5,.7):
        tp=pred_n=ref_n=0
        preds,refs=[],[]
        for ps,rs in corpus:
            pairs=match(ps,rs,threshold)
            tp+=len(pairs); pred_n+=len(ps); ref_n+=len(rs)
            for i,j in pairs:
                preds.append(ps[i]["text"]); refs.append(rs[j]["text"])
        precision=tp/max(1,pred_n); recall=tp/max(1,ref_n)
        report[f"iou_{threshold}"]=dict(tp=tp,predictions=pred_n,references=ref_n,
            precision=precision,recall=recall,f1=2*precision*recall/max(1e-12,precision+recall),
            matched_text=text_scores(preds,refs))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
