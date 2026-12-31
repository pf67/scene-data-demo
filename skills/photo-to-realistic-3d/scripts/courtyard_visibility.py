"""Cross-check low, rule-generated perimeter walls against stereo lines of sight."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from projection import project

def fence_evidence(row,sample,cameras,depths):
    if row.get("measured") or row.get("protected") or row.get("source_box") or row.get("reviewed"):
        return
    h=row["height_m"]
    start,stop=np.array([row["a_xz"],row["b_xz"]],float)
    length=float(np.linalg.norm(stop-start))
    if length<1.4 or h<.74 or h>1.9:
        return
    axis=(stop-start)/length
    normal=np.array([axis[1],-axis[0]])
    x,d=((sample[:,::2]-start)@np.array([axis,normal]).T).T
    y=sample[:,1]
    # Interpolate ground from both sides. Large vertical steps and real
    # returns at parapet height are not evidence of a clear line of sight.
    nearby=(x>-.2)&(x<length+.2)&(y>-1.5)&(y<2.6)
    support=(abs(d)>.25)&(abs(d)<1.25)&nearby
    count=int(np.clip(round(length/.24),12,112))
    line=(np.arange(count)+.5)*length/count
    levels=np.full(count,np.nan)
    for i,t in enumerate(line):
        good=(abs(x-t)<.62)&support
        if good.sum()<15 or min((good&(d>0)).sum(),(good&(d<0)).sum())<4:
            continue
        half=[np.percentile(y[good&(d*sign>0)],34)for sign in (-1,1)]
        if abs(half[0]-half[1])<.28:
            levels[i]=np.mean(half)
    known=np.isfinite(levels)
    if known.mean()<.67:
        return
    levels=np.interp(line,line[known],levels[known])
    above=y-np.interp(x,line,levels)
    solid=nearby&(abs(d)<.25)&(above>.40*h)&(above<1.25*h)
    cells=np.unique(np.floor(x[solid]/length*count))
    if len(cells)>.18*count:
        return
    return check_rays(row,np.round(levels,4),known,len(cells),cameras,depths)


def check_rays(row,levels,known,solid_columns,cameras,depths):
    h=row["height_m"]
    start,stop=np.array([row["a_xz"],row["b_xz"]],float)
    length=float(np.linalg.norm(stop-start))
    axis=(stop-start)/length
    normal=np.array([axis[1],-axis[0]])
    count=int(np.clip(round(length/.24),12,112))
    if (len(levels)!=count or len(known)!=count or not np.isfinite(levels).all() or
            known.mean()<.67 or not 0<=solid_columns<=.18*count):
        return
    line=(np.arange(count)+.5)*length/count
    pos=start+axis*line[:,None]
    pts=np.stack([np.column_stack([pos[:,0],levels+k*h,pos[:,1]])for k in (.40,.54,.68,.82,.96)])
    votes=[]
    for camera in cameras:
        key=camera['cam_key']
        if (key not in depths or camera.get("holdout") or
                (key!="ref" and (camera.get("provenance")!="photo" or not camera.get("allow_facade_bake")))):
            continue
        image=depths[key]
        if image is None:continue
        eye=-np.asarray(camera["r_cw"]).T@camera["t_cw"]
        ray=eye-pts[2,count//2]
        if abs(ray[::2]@normal)<.23*np.linalg.norm(ray):
            continue
        uv,z=project(pts,camera)
        px=np.rint(uv).astype(int)
        ok=(z>1.)&(px>=0).all(axis=2)&(px<image.shape[::-1]).all(axis=2)
        delta=np.zeros_like(z)
        delta[ok]=image[px[ok,1],px[ok,0]]-z[ok]
        clear=np.isfinite(delta)&(delta>np.clip(.0065*z+.14,.34,.77))&known
        columns=clear.sum(0)>=3
        if columns.mean()<.40:
            continue
        distinct=len(np.unique(px[clear],axis=0))
        if distinct<24:
            continue
        votes.append((eye,columns,dict(camera=key,distinct=distinct,pass_fraction=round(float(columns.mean()),4))))
    # An uninterrupted view behind at least 3 metres invalidates an unbroken template wall.
    def clear_span(a,b):
        seen=a[1]&b[1]
        edges=np.diff(np.r_[0,seen,0]); span=(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)).max(initial=0)
        return seen.mean()>=.52 or (seen.mean()>=.34 and span*length/count>=3.)
    eligible=[(a,b)for i,a in enumerate(votes) for b in votes[i+1:] if np.linalg.norm(a[0]-b[0])>.55 and
              a[2]["camera"]!=b[2]["camera"] and clear_span(a,b)]
    if eligible:
        a,b=max(eligible,key=lambda pair:int((pair[0][1]&pair[1][1]).sum()))
        return dict(ground_span=round(float(known.mean()),4),solid_columns=solid_columns,columns=count,
                    levels=levels.tolist(),known=known.tolist(),common=round(float((a[1]&b[1]).mean()),4),views=[a[2],b[2]])


def remove_occluding_guesses(walls,sample,cameras,depths):
    if sample is None or not len(sample):
        return []
    index=cKDTree(sample[:,::2])
    keep,excluded=[],[]
    for row in walls:
        start,stop=np.array([row["a_xz"],row["b_xz"]])
        radius=np.linalg.norm(stop-start)/2+2.5
        ids=index.query_ball_point((start+stop)/2,radius)
        proof=fence_evidence(row,sample[ids],cameras,depths)
        if proof:
            excluded.append(dict(segment=row,proof=proof))
        else:
            keep.append(row)
    walls[:]=keep
    return excluded


def verify(walls,excluded,cameras,depths):
    seen=set()
    for item in excluded:
        row=item["segment"]
        proof=item["proof"]
        key=tuple(sorted((tuple(row["a_xz"]),tuple(row["b_xz"]))))
        if (row in walls or key in seen or any(row.get(k) for k in ("measured","protected","source_box","reviewed")) or
                check_rays(row,np.asarray(proof["levels"]),np.asarray(proof["known"],bool),
                           proof["solid_columns"],cameras,depths)!=proof):
            raise ValueError("Unsupported removal of a boundary")
        seen.add(key)
    return len(seen)
