"""Conservative ground boundaries derived from multi-view depth and colour."""
from __future__ import annotations

from itertools import combinations
import numpy as np

from stereo_envelope import frame


def border_points(record,length,grade):
    """Estimate exposed mineral/grass boundaries in local metric strips."""
    x,d,y,rgb=(record[k] for k in ("x","d","y","rgb"))
    red,g,blue=rgb.astype(np.float32).T
    hue=(g-blue-.55*np.maximum(0.,red-g))/np.maximum(29.,g)
    good=((abs(y-grade)<.38)&(x>=0)&(x<=length)&(d>.38)&(d<5.35)
          &(g>16.)&(blue>10.)&(np.max(rgb,axis=1)<249)&(np.ptp(rgb,axis=1)<94.))
    if good.sum()<180:
        return {}
    x=x[good];d=d[good];y=y[good];hue=hue[good]
    out={}
    scale=.55
    for j in range(round(length/scale)):
        sl=abs(x-(j+.5)*scale)<.51
        if sl.sum()<40:
            continue
        hue0=hue[sl];dist=d[sl];level=y[sl]
        cols=np.int32(dist/.245)
        n=np.bincount(cols,minlength=22)
        mean=np.bincount(cols,weights=np.clip(hue0,-.25,.47),minlength=22)/np.maximum(n,1)
        present=n>=3
        centers=(np.arange(len(n))+.5)*.245
        # Distinct ground colours on either side. A camera that sees only
        # grass or only a covered patch cannot claim a boundary.
        scores=[]
        for k in range(4,19):
            near=present&(centers<k*.245)&(centers>=k*.245-1.12)
            far=present&(centers>=k*.245)&(centers<k*.245+1.3)
            if near.sum()<2 or far.sum()<3:
                continue
            a,b=np.median(mean[near]),np.median(mean[far])
            if a>.143 or b<.131 or b-a<.136:
                continue
            lo=np.where(present&(centers<k*.245),np.minimum(0.,.134-mean),0.)
            hi=np.where(present&(centers>=k*.245),np.minimum(0.,mean-.134),0.)
            scores.append((float(lo.sum()+hi.sum()+.32*(b-a)),k))
        if not scores:
            continue
        _,k=max(scores)
        if k==18:
            continue
        pick=abs(dist-k*.245)<1.1
        if pick.sum()<22 or np.ptp(np.percentile(level[pick],[22.,78.]))>.175:
            continue
        out[j]=[round(k*.245,3),round(float(np.median(level[pick])),3)]
    return out


def measure(b,i,records,grade):
    """Use a single coherent run. Preserve every gap in the evidence ledger."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import theilslopes
    if grade is None or not .25<=grade<1.75:
        return None
    _,_,_,length=frame(b,i)
    slices={}
    eyes={r["cam"]:r["eye"] for r in records}
    for r in records:
        for k,t in border_points(r,length,grade).items():
            slices.setdefault(k,[]).append((r["cam"],*t))
    parts=[]
    for j in sorted(slices):
        rows=slices[j]
        ref=np.median([q[1:] for q in rows],axis=0)
        good=[q for q in rows if abs(q[1]-ref[0])<.39 and abs(q[2]-ref[1])<.19]
        if len(good)<2 or max(np.linalg.norm(eyes[a[0]]-eyes[c[0]]) for a,c in combinations(good,2))<.60:
            continue
        if not parts or j-parts[-1][-1]["column"]>6:
            parts.append([])
        parts[-1].append(dict(column=j,witnesses=[dict(camera=k,edge=d,grade=h) for k,d,h in good]))
    if not parts:
        return None
    run=max(parts,key=len)
    if len(run)<9 or len({q["camera"]for r in run for q in r["witnesses"]})<3:
        return None
    keys=np.array([r["column"] for r in run])
    if len(run)/(np.ptp(keys)+1)<.57:
        return None
    d,z=np.array([np.median([(q["edge"],q["grade"])for q in r["witnesses"]],axis=0)for r in run]).T
    if np.ptp(z)>.60 or np.ptp(d)<.45 or np.median(d)<1.15:
        return None
    xs=(np.arange(keys.min(),keys.max()+1)+.5)*.55
    if len(xs)<10:
        return None
    edges=np.interp(xs,(keys+.5)*.55,d)
    edges=gaussian_filter1d(edges,.83,mode="nearest")
    change,intercept,*_=theilslopes(z,(keys+.5)*.55,method="joint")
    if abs(change)>.065 or np.median(abs(z-intercept-change*(keys+.5)*.55))>.16:
        return None
    return dict(kind="ground_border",edge=i,first=round(float(xs[0]),3),step=.55,
            distances=edges.round(3).tolist(),samples=run,slope=round(float(change),5),
            base=round(float(intercept),4),use_terrace_grade=bool(b["walls"][i].get("porch")),
            inferred=["transitions","mineral_finish","drainage","unseen_grade"])


def apply_surface(ground,bounds,buildings,rough):
    """Modulate the existing ground material only inside measured local runs."""
    h,w=ground.shape[:2]
    x0,x1,z0,z1=bounds
    for b in buildings:
        for line in b.get("revisit_structures",[]):
            if line["kind"]!="ground_border":
                continue
            a,u,n,length=frame(b,line["edge"])
            seq=np.array(line["distances"])
            xx=line["first"]+np.arange(len(seq))*line["step"]
            corner=np.array([a+u*x+n*d for x in ((-.35,length+.35) if line.get("cover") else (xx[0]-.35,xx[-1]+.35))
                             for d in (-.19,11.2 if line.get("cover") else seq.max()+.46)])
            p=np.rint((corner-[x0,z0])*[w/(x1-x0),h/(z1-z0)]).astype(int)
            left,top=np.maximum(p.min(axis=0)-2,0)
            right,bottom=np.minimum(p.max(axis=0)+2,[w,h])
            if right<=left or bottom<=top:
                continue
            zz,x=np.mgrid[top:bottom,left:right]
            grid=np.stack((x0+(x+.5)*(x1-x0)/w,z0+(zz+.5)*(z1-z0)/h),axis=-1)
            s=(grid-a)@u
            offset=(grid-a)@n
            limit=np.interp(s,xx,seq)
            if line.get("cover"):
                from yard_cover import apply
                apply(line["cover"],s,offset,limit,ground[top:bottom,left:right],rough[top:bottom,left:right],
                      419+b["index"]*17+line["edge"])
            rng=np.random.default_rng(507+b["index"]*17+line["edge"])
            grain=rng.normal(0.,1.,s.shape)
            band=np.clip((limit+.037*grain-offset+.062)*8.,0.,1.)
            band*=np.clip((offset+.075)*9.,0.,1.)
            band*=np.clip(np.minimum(s-xx[0]+.28,xx[-1]+.28-s)*3.,0.,1.)
            # The measured edge is reliable. Grain, narrow edging and colour of
            # individual stones are priors without camera-dependent lighting.
            wet=1.-.14*np.exp(-np.maximum(offset,0.)/.19)
            rim=.28*np.exp(-((offset-limit+.083)/.064)**2)
            pebbles=np.array([170.,151.,130.])*(wet-rim+.098*grain)[...,None]
            dst=ground[top:bottom,left:right]
            dst[:]=np.clip(dst+(pebbles-dst)*band[...,None],0,255).astype(np.uint8)
            dst=rough[top:bottom,left:right]
            dst[:]=np.clip(dst+(196.+15.*grain-dst)*band,125.,249.).astype(np.uint8)
