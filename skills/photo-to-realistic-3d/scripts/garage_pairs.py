"""Paired garage openings recovered from straight posts when panels meet the ground or an occluding car."""
import numpy as np
from scipy.signal import find_peaks
from facade_scan import PPM,PAD,box_m,as_opening,agree

def wide_posts(p,grade,length,height):
    if (not 7.4<=length<=24. or not 2.4<=height-grade<=4.5 or p.facing<.45 or
            grade<-.08 or p.quality<7. or p.behind is None):
        return []
    f=p.gray.astype(float)
    y0=PAD+round((grade+.50)*PPM)
    y1=PAD+round((grade+1.90)*PPM)
    diffs=f[y0:y1,4:]-f[y0:y1,:-4]
    med=np.median(diffs,axis=0)
    strength=abs(med)
    edges=find_peaks(strength,distance=6,height=14.)[0]
    edges=[j+2 for j in edges if PAD+5<=j+2<PAD+round(length*PPM)-5 and
           (abs(diffs[:,j])>9.).mean()>=.60]
    bands=[]
    for left in edges:
        for right in edges:
            width=(right-left)/PPM
            if not 3.25<=width<=6.16:continue
            body=f[:,left+7:right-7]
            contrast=np.median(np.abs(body[4:]-body[:-4]),axis=1)
            def joint(a,b):
                low=PAD+round((grade+a)*PPM)-2
                high=min(len(contrast)-3,PAD+round(min(height-.06,grade+b)*PPM)-2)
                if high<=low:return 0,0.
                idx=np.argmax(contrast[low:high])+low
                return idx+2,float(contrast[idx])
            bot,below=joint(-.17,.30)
            top,above=joint(1.96,2.55)
            r=(top-bot)/PPM
            if (not 1.75<=r<=2.76 or width/r>3.12 or min(below,above)<11. or
                  max(below,above)<28. or abs(width-.40*length)>.16*length):continue
            sub=np.s_[bot+4:top-4,left+4:right-4]
            valid=p.valid[sub]&~p.blocked[sub]
            occ=float(p.blocked[sub].mean())
            if valid.mean()<.42 or occ>.33:continue
            pts=p.uv[sub][valid]
            distinct=len(np.unique(np.rint(pts),axis=0))
            if distinct<95:continue
            levels=f[sub];paint=p.color[sub].astype(float)
            lum=float(np.median(levels[~p.blocked[sub]]))
            depth=p.behind[sub]
            details={}
            if lum<43.:
                inner=(levels<55.)&(depth>.43)&(depth<2.25)&~p.blocked[sub]
                if (inner.mean()<.145 or min(strength[left-2],strength[right-2])<38. or
                        above<50.):continue
                count=len(np.unique(np.rint(p.uv[sub][inner]),axis=0))
                if count<72:continue
                details=dict(recess_m=round(float(np.median(depth[inner])),3),recess_pixels=count)
            elif 68.<lum<220.:
                red,green,blue=np.median(paint[valid],axis=0)
                panel=(abs(paint[:,:,1]-.5*(paint[:,:,0]+paint[:,:,2]))<21)&(np.ptp(paint,axis=2)<122)
                if (panel[valid].mean()<.78 or abs(green-.5*(red+blue))>19 or
                        np.median(np.abs(depth[valid]))>.37 or
                        np.median(abs(levels[valid]-lum))>29.):continue
            else:continue
            bounds=(left,bot,right,top)
            corners=p.uv[[bot,bot,top,top],[left,right,right,left]]
            rank=min(125.,strength[left-2])+min(125.,strength[right-2])+min(55.,below)+min(55.,above)
            bands.append(dict(kind="shutter",camera=p.camera,box=np.round(box_m(bounds),4).tolist(),
                              edge_score=round(float(rank),3),pixels=distinct,occlusion=round(occ,4),
                              polygon=corners.astype(float).round(2).tolist(),coverage=round(float(valid.mean()),4),**details))
    pairs=[]
    for a in bands:
        for b in bands:
            x,y,w,h=a["box"]
            X,Y,W,H=b["box"]
            gap=X-x-.5*(w+W)
            if (.36<gap<1.41 and min(w,W)>.81*max(w,W) and abs(y-Y)<.25 and abs(h-H)<.37 and
                    .75*length<w+W+gap<.98*length and
                    not ("recess_m" in a and "recess_m" in b)):
                rank=a["edge_score"]+b["edge_score"]-50.*abs(w-W)-76.*abs(h-H)
                pairs.append((rank,[a,b]))
    return max(pairs,key=lambda q:q[0])[1] if pairs else []

def recover_gates(patches,grade,length,height):
    """A shadow inside a panel cannot count as another camera or another bay."""
    if len({p.camera for p in patches})!=len(patches):
        return []
    choices=[(p,rows)for p in patches if (rows:=wide_posts(p,grade,length,height))]
    best=[]
    for _,anchor in choices:
        same=[(p,q)for p,q in choices if all(agree(a,b) for a,b in zip(anchor,q))]
        if len(same)>len(best):best=same
    if len(best)<2:return []
    gap=max(np.linalg.norm(p.eye-q.eye) for p,_ in best for q,_ in best)
    if gap<.55:return []
    answer=[]
    for i in range(2):
        rows=[group[i] for _,group in best]
        rect=np.median([r["box"]for r in rows],axis=0).round(3).tolist()
        record=dict(kind="shutter",box=rect,confidence=.91,gap_m=round(float(gap),3),
                    paired_jambs=True,witnesses=rows)
        if "recess_m" in rows[0]:
            record["recess_m"]=round(float(np.median([q["recess_m"]for q in rows])),3)
        if as_opening(record,length,height,grade) is None:
            return []
        answer.append(record)
    return answer
