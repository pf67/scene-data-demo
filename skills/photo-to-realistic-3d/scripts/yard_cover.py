"""Soil and sward measured in small surface cells, independent of the road layer."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import numpy as np

STEP = .87


def observations(record,length,grade):
    """Store robust cell statistics, never the appearance of foreground objects."""
    if grade is None:
        return []
    x, d, y = record["x"], record["d"], record["y"]
    valid = (x>=0)&(x<length)&(d>=2.*STEP)&(d<12.*STEP)&(abs(y-grade)<.53)
    if valid.sum()<300:
        return []
    idx=np.flatnonzero(valid)
    code=(np.floor(x[valid]/STEP)*16+np.floor(d[valid]/STEP)).astype(int)
    order=np.argsort(code)
    pos,count=np.unique(code[order],return_counts=True)
    groups=np.split(idx[order],np.cumsum(count)[:-1])
    result=[]
    for cell,k in zip(pos,groups):
        if len(k)<24 or min(np.ptp(np.percentile(q[k],[7,93])) for q in (x,d))<.31:
            continue
        height=y[k]
        if np.ptp(np.percentile(height,[17,83]))>.255:
            continue
        color=record["rgb"][k].astype(float)
        r,g,b=color.T
        # A green turf or orange litter signal must occupy most of the bin.
        # Cold asphalt, white concrete, water, trunks and dark cast shadows
        # provide no positive evidence for changing the existing road material.
        vegetation=(g>b+13.)&(g>r*.64)&(r<200.)&(g>58.)&(np.maximum(g,r)-b>22.)
        if np.mean(vegetation)<.64:
            continue
        median=np.median(color[vegetation],axis=0)
        if not 58.<median.mean()<168. or np.ptp(median)>88.:
            continue
        result.append((int(cell)//16,int(cell)%16,dict(camera=record["cam"],
                  samples=int(vegetation.sum()),rgb=median.round(1).tolist(),grade=round(float(np.median(height)),3))))
    return result


def consensus(eyes,measurements,profile):
    """Five-camera and three-camera cells have equal area, irrespective of pixel count."""
    from scipy.ndimage import label
    votes=defaultdict(list)
    for x,d,obs in measurements:
        votes[x,d].append(obs)
    xs=profile["first"]+np.arange(len(profile["far"]))*profile["step"]
    accepted={}
    for (x,d),rows in sorted(votes.items()):
        if len(rows)<3 or (x+.5)*STEP>xs[-1]+.50 or (x+.5)*STEP<xs[0]-.50:
            continue
        ref=np.median([q["rgb"]for q in rows],axis=0)
        level=np.interp((x+.5)*STEP,xs,profile["far"])
        seen=[q for q in rows if np.max(abs(ref-q["rgb"]))<=23. and abs(q["grade"]-level)<.22]
        keys={q["camera"]for q in seen}
        if len(keys)<3 or len(keys)!=len(seen) or max(np.linalg.norm(eyes[a]-eyes[b])for a,b in combinations(keys,2))<1.15:
            continue
        median=np.median([q["rgb"]for q in seen],axis=0)
        accepted[x,d]=dict(column=x,depth=d,median_rgb=median.tolist(),views=seen)
    if len(accepted)<12:
        return None
    mask=np.zeros((max(x for x,d in accepted)+1,12),bool)
    for pos in accepted:
        mask[pos]=True
    ids,_=label(mask)
    counts=np.bincount(ids.ravel())
    keep=[a for pos,a in accepted.items() if counts[ids[pos]]>=10]
    if len(keep)<12:
        return None
    return dict(step=STEP,cells=keep,inferred=["short_blends","grass_texture","leaf_colour_variation"])


def apply(row,u,d,edge,tile,rough,seed):
    """Only use recovered surface statistics beyond the observed mineral border."""
    import cv2
    rows=row["cells"]
    step=row["step"]
    n=max(q["column"] for q in rows)+1
    grid=np.zeros((13,n+1,4),np.float32)
    for cell in rows:
        j,k=cell["column"],cell["depth"]
        rgb=np.array(cell["median_rgb"],float)
        # Mix low-frequency, exposure-normalised soil tones with a small
        # amount of unlit grain. Never bake a shadow from a particular shot.
        copper=np.clip((rgb[0]-rgb[1]+6.)/40.,0.,1.)
        target=rgb*np.clip((111.+18.*copper)/rgb.mean(),.85,1.25)
        grid[k,j,:3]=.75*target+.25*np.array([105.+37.*copper,113.+10.*copper,68.+16.*copper])
        grid[k,j,3]=1.
    coords=(u/step-.5).astype(np.float32),(d/step-.5).astype(np.float32)
    curve=cv2.remap(grid,*coords,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    alpha=curve[:,:,3:4]
    target=curve[:,:,:3]/np.maximum(.001,alpha)
    alpha*=np.clip((d-edge+.035)*5.3,0.,1.)[:,:,None]
    rng=np.random.default_rng(seed)
    fine=rng.standard_normal(u.shape).astype(np.float32)
    tuft=cv2.GaussianBlur(fine,(7,7),1.17)
    fleck=cv2.GaussianBlur(fine,(3,3),.57)
    mulch=np.clip((target[:,:,0]-target[:,:,1]+8.)/36.,.0,1.)
    tone=6.*fine+19.*tuft+mulch*26.*fleck
    target+=tone[:,:,None]
    alpha=np.clip(1.30*alpha,0.,.96)
    tile[:]=np.clip(tile+alpha*(target-tile),0.,255.).astype(np.uint8)
    rough[:]=np.clip(rough+alpha[:,:,0]*(226.+6.*fine-rough),80.,245.).astype(np.uint8)
