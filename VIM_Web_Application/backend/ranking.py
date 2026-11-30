# Exact compact feature and ranking implementation from Notebook 26.
import numpy as np
import pandas as pd
import re
import torch
from torch import nn
DEVICE='cpu'
TOP_K=5
NMS_IOU=.5
SCALES_NEW=(1.,2.,5.,10.,20.,40.,80.)
def unit(a):
    a=np.asarray(a,dtype=np.float32); return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def tiou(a,b):
    inter=max(0.,min(a[1],b[1])-max(a[0],b[0]))
    union=max(a[1],b[1])-min(a[0],b[0])
    return inter/union if inter>0 and union>0 else 0.
def temporal_nms(proposals,k=TOP_K,threshold=NMS_IOU):
    order=sorted(proposals,key=lambda p:(-p[2],p[0],p[1]))
    kept=[]
    for p in order:
        if all(tiou(p,x)<=threshold for x in kept): kept.append(p)
        if len(kept)==k: break
    return kept

def build_bank(F,t,duration):
    bounds=set()
    for width in SCALES_NEW:
        w=min(width,duration)
        for a in np.r_[np.arange(0,max(duration-w,0)+1e-9,max(.5,w/2)),duration-w]:
            a=float(np.clip(a,0,duration-w))
            bounds.add((round(a,7),round(min(a+w,duration),7)))
    B=np.array(sorted(bounds),dtype=np.float64)
    lo=np.searchsorted(t,B[:,0],side="left"); hi=np.searchsorted(t,B[:,1],side="left")
    keep=hi>lo
    B,lo,hi=B[keep],lo[keep],hi[keep]
    prefix=np.vstack([np.zeros((1,F.shape[1]),np.float64),np.cumsum(F,axis=0,dtype=np.float64)])
    raw=(prefix[hi]-prefix[lo])/(hi-lo)[:,None]
    pooled=(raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-12)).astype(np.float32)
    meta=np.column_stack([np.log1p(B[:,1]-B[:,0])/np.log1p(duration),B[:,0]/duration]).astype(np.float32)
    return dict(bounds=B,lo=lo,hi=hi,raw=raw.astype(np.float32),pooled=pooled,meta=meta,F=F)

def query_stats(bank,q):
    raw=bank["F"]@q
    mean=bank["raw"]@q
    peak=np.array([raw[a:b].max() for a,b in zip(bank["lo"],bank["hi"])],np.float32)
    return mean,peak


def overlap_vector(B,a,b):
    inter=np.maximum(0,np.minimum(B[:,1],b)-np.maximum(B[:,0],a))
    union=np.maximum(B[:,1],b)-np.minimum(B[:,0],a)
    return inter/np.maximum(union,1e-12)

# Compact query-conditioned features: avoid directly feeding the complete
# visual and text embeddings separately (a possible shortcut on small data).
# Context compares each proposal with nearby frames outside the interval.
INPUT_DIM=532
def zscore(a):
    a=np.asarray(a,np.float32)
    return (a-a.mean())/max(float(a.std()),1e-5)

def make_features(bank,q):
    q=np.asarray(q,np.float32)
    assert q.shape==(2,512)
    q0,q1=q
    qmix=unit((q0+q1)[None,:])[0]
    mean,peak=query_stats(bank,qmix)
    lo,hi=bank["lo"],bank["hi"]
    frame_scores=bank["F"]@qmix
    prefix=np.r_[0.,np.cumsum(frame_scores,dtype=np.float64)]
    l=np.maximum(0,lo-10); h=np.minimum(len(frame_scores),hi+10)
    count=(lo-l)+(h-hi)
    surrounding=np.divide(prefix[lo]-prefix[l]+prefix[h]-prefix[hi],count,
                          out=mean.astype(np.float64).copy(),where=count>0)
    cosine=bank["pooled"]@qmix
    m0,p0=query_stats(bank,q0); m1,p1=query_stats(bank,q1)
    # Estimate visual changes using adjacent normalized CLIP embeddings, not optical flow.
    f=bank["F"]
    change=np.r_[0.,1.-np.clip(np.sum(f[:-1]*f[1:],axis=1),-1,1)]
    cp=np.r_[0.,np.cumsum(change,dtype=np.float64)]
    motion=(cp[hi]-cp[lo])/(hi-lo)
    # Normalize mean similarity within proposal duration buckets to reduce short-window bias.
    scale_z=np.zeros(len(lo),np.float32)
    widths=np.round(bank["bounds"][:,1]-bank["bounds"][:,0],5)
    for w in np.unique(widths):
        mask=widths==w
        scale_z[mask]=zscore(mean[mask])
    contrast=mean-surrounding
    scalars=np.column_stack([mean,peak,cosine,contrast,mean-frame_scores.mean(),peak-mean,bank["meta"],
        m0,p0,m1,p1,zscore(mean),zscore(peak),zscore(contrast),scale_z,zscore(motion),motion,
        m0-m1,p0-p1])
    x=np.concatenate([bank["pooled"]*qmix[None,:]*np.sqrt(512),scalars],axis=1).astype(np.float32)
    assert x.shape==(len(lo),INPUT_DIM) and np.isfinite(x).all()
    semantic=.5*zscore(mean)+.25*zscore(peak)+.15*zscore(contrast)+.10*scale_z
    return x,semantic

class CompactRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(INPUT_DIM,64),nn.LayerNorm(64),
            nn.GELU(),nn.Dropout(.2),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def percentile(a):
    return pd.Series(a).rank(method="average",pct=True).to_numpy()

def score_logits(model,x):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+512]).to(DEVICE)).cpu().numpy()
                               for i in range(0,len(x),512)])

def rank_segments(bank,scores):
    return temporal_nms([(float(a),float(b),float(s)) for (a,b),s in zip(bank["bounds"],scores)])

def fusion_scores(logits,semantic,w):
    return w*percentile(logits)+(1-w)*percentile(semantic)

def visual_prompt(text):
    q=str(text).strip().rstrip("? .")
    q=re.sub(r"^(where|when|what|which|who|how)\s+(did|do|does|was|were|is|are|have|has|had|can|could)\s+", "", q, flags=re.I)
    q=re.sub(r"^i\s+", "", q, flags=re.I)
    return "First-person video showing " + (q or str(text))

