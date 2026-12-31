"""Ground colour on the shadowed side of a measured wing.

Normalize against the wall under the same illumination. This is material
classification, not a claim to have measured diffuse albedo in deep shade.
"""
from __future__ import annotations

from collections import defaultdict
import cv2
import numpy as np


def shadow_cells(record,apron,length,offset):
    x,d,y,rgb=(record[k]for k in ("x","d","y","rgb"))
    g=apron["grade"]
    edge=(x>.65)&(x<length-.73)&(y>g+1.35)&(y<g+2.92)&(abs(d-offset)<.43)
    if edge.sum()<75 or np.ptp(x[edge])<.45*length:
        return []
    neutral=np.percentile(rgb[edge],72.,axis=0)
    if (not 54.<neutral.mean()<121. or min(neutral)<38. or
            neutral[2]<1.18*neutral[0] or neutral[2]>2.3*neutral[0]):
        return []
    strips=apron["profiles"]
    height=np.interp(d,[.55]+[p["distance_m"] for p in strips],[g]+[p["height_m"] for p in strips])
    inside=(x>=0.)&(x<length)&(d>.75)&(d<7.)&(abs(y-height)<.17)
    ids=np.flatnonzero(inside)
    if len(ids)<160:
        return []
    bins=(np.floor(x[ids])*8+np.floor(d[ids])).astype(int)
    seq=np.argsort(bins)
    codes,count=np.unique(bins,return_counts=True)
    rows=[]
    for code,hits in zip(codes,np.split(ids[seq],np.cumsum(count)[:-1])):
        if (len(hits)<24 or min(np.ptp(q[hits])for q in (x,d))<.55 or
                np.ptp(np.percentile(y[hits],[10,90]))>.27):
            continue
        colors=rgb[hits]/neutral
        light=colors.mean(axis=1)
        med=np.median(light)
        if not .21<med<.74:
            continue
        green=(colors[:,1]-.5*(colors[:,0]+colors[:,2]))/np.maximum(light,.14)
        coverage=np.mean(green>.052)
        green_bias=float(np.median(green))
        if not .052<green_bias<.26 or coverage<.61:
            continue
        rows.append((int(code)//8,int(code)%8,dict(camera=record["cam"],n=len(hits),
             green_bias=round(green_bias,4),relative=round(float(med),3),
             contrasts=round(float(np.mean(light>med*1.32)),4),
             coverage=round(float(coverage),4),wall=neutral.round(1).tolist())))
    return rows


def shade(records,apron,length,offset):
    votes=defaultdict(list)
    eyes={r["cam"]:r["eye"]for r in records}
    for r in records:
        for x,d,entry in shadow_cells(r,apron,length,offset):
            votes[x,d].append(entry)
    kept=[]
    for (x,d),group in sorted(votes.items()):
        ref=np.median([q["green_bias"]for q in group])
        rows=[q for q in group if abs(q["green_bias"]-ref)<.058]
        keys={q["camera"]for q in rows}
        if (len(keys)!=len(rows) or len(keys)<4 or sum(k.startswith("revisit_")for k in keys)<2
                or not any(k.startswith("survey_")for k in keys)
                or np.max(np.ptp([eyes[k]for k in keys],axis=0))<2.):
            continue
        kept.append(dict(x=x,d=d,views=rows,bias=round(float(ref),4),
             flecks=round(float(np.median([q["contrasts"]for q in rows])),4)))
    if len(kept)<9 or np.ptp([q["x"]for q in kept])<.54*length:
        return
    return dict(cells=kept,method="wall_relative_shade",inferred=["dry_flecks","roughness","local_albedo"])


def finish(ground,bounds,buildings,rough):
    from stereo_envelope import frame
    h,w=ground.shape[:2]
    xmin,xmax,zmin,zmax=bounds
    for b in buildings:
        f=b.get("end_apron") or {}
        if not f.get("shade"):
            continue
        a,u,n,L=frame(b,f["edge"])
        tiles=np.zeros((9,int(np.ceil(L))+1,4),np.float32)
        for q in f["shade"]["cells"]:
            tiles[q["d"],q["x"]]=[q["bias"],q["flecks"],1.,1.]
        corners=np.array([a+x*u+d*n for x in (-.7,L+.7)for d in (.0,8.)])
        ij=np.rint((corners-[xmin,zmin])*[w/(xmax-xmin),h/(zmax-zmin)]).astype(int)
        x0,z0=np.maximum(ij.min(axis=0),0)
        x1,z1=np.minimum(ij.max(axis=0),[w,h])
        if x1<=x0 or z1<=z0:
            continue
        row,col=np.mgrid[z0:z1,x0:x1]
        world=np.stack((xmin+(col+.5)*(xmax-xmin)/w,zmin+(row+.5)*(zmax-zmin)/h),axis=-1)
        along=((world-a)@u).astype(np.float32)
        across=((world-a)@n).astype(np.float32)
        alpha=cv2.remap(tiles,along-.5,across-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        weight=np.clip(alpha[:,:,2],.0,1.)
        bias=alpha[:,:,0]/np.maximum(.001,weight)
        bits=alpha[:,:,1]/np.maximum(.001,weight)
        rng=np.random.default_rng(17911+int(b["index"]))
        dots=rng.normal(size=along.shape).astype(np.float32)
        noise=dots*12.+23.*cv2.GaussianBlur(dots,(7,7),1.02)
        target=np.stack((93.-15.*bias,100.+64.*bias,80.-94.*bias),axis=2)+noise[:,:,None]
        dry=rng.random(along.shape)<bits*.96
        target[dry]+=np.array([73.,43.,17.])
        photo=ground[z0:z1,x0:x1]
        blend=.93*weight
        photo[:]=np.clip(photo+(target-photo)*blend[:,:,None],0.,255.).astype(np.uint8)
        gloss=rough[z0:z1,x0:x1]
        gloss[:]=np.clip(gloss+(231.+dots*4.-gloss)*blend,0.,255.).astype(np.uint8)
