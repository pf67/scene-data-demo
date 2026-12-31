"""Recognize a repeated run of divided lights without mistaking mullions for separate windows.

Require two distinct camera positions for the reference stacks. A transfer
of the rhythm to an area with missing depth stays an explicit inference.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import maximum_filter1d,uniform_filter1d
from facade_scan import PAD,PPM,as_opening
def bands(marks, height):
    clusters=[]
    for mark in marks:
        x,y,w,h=mark['box']
        if mark['kind']!='window' or not .76<h<1.55 or not .54<w<2.1 or y+h>height-.11: continue
        for band in clusters:
            if abs(y-band[0][0])<.23 and abs(y+h-sum(band[0]))<.23:
                band.append([y,h])
                break
        else:clusters.append([[y,h]])
    return [(round(float(np.median(a)),3),round(float(np.median(h)),3),len(cluster))
            for cluster in clusters for a,h in [zip(*cluster)]]

def row_divisions(p,bottom,height,length,raw=False):
    """Two outside jambs and two inside mullions. Reject a single shadow or reflection."""
    l=PAD+round((bottom+.13*height)*PPM)
    t=PAD+round((bottom+.87*height)*PPM)
    pixels=p.gray[l:t].astype(float)
    if len(pixels)<10 or p.quality<7.: return []
    smooth=uniform_filter1d(pixels,3,axis=1)
    high=maximum_filter1d(smooth,5,axis=1)
    low=uniform_filter1d(smooth,7,axis=1)
    responses=[]
    for k in range(round(.54*PPM),round(.96*PPM)):
        start=np.arange(PAD+5, PAD+round(length*PPM)-3*k-4)
        if not start.size: continue
        peaks=high[:,start[:,None]+np.arange(4)*k]
        cores=low[:,start[:,None]+np.rint((np.arange(3)+.5)*k).astype(int)]
        edge=peaks-np.stack([cores[:,:,0],cores[:,:,:2].mean(2),cores[:,:,1:].mean(2),cores[:,:,2]],axis=-1)
        flank=(peaks[:,:,1:]+peaks[:,:,:-1])*.5-cores
        e=np.median(edge,axis=0);f=np.median(flank,0)
        ok=(e.min(1)>5.)&(f.min(1)>7.)&(e.mean(1)>17.)&((edge>6).mean(0).min(1)>.39)&(np.median(peaks,axis=0).mean(1)>185)
        rank=np.minimum(e,70.).mean(1)+.50*np.minimum(45.,f.min(1))+.2*e.min(1)
        for n in np.flatnonzero(ok):
            off=start[n];sl=np.s_[l:t,off:off+3*k]
            block=p.blocked[sl].mean();valid=p.valid[sl].mean()
            if block>.26 or np.median(p.color[sl][:,:,1].astype(float)-.5*(p.color[sl][:,:,0].astype(float)+p.color[sl][:,:,2]))>12:continue
            responses.append(dict(camera=p.camera,x=round(float((off+1.5*k-PAD)/PPM),3),width=round(3*k/PPM,3),bottom=bottom,height=height,score=round(float(rank[n]),2),coverage=round(float(valid),3),occlusion=round(float(block),3),
                pixels=len(np.unique(np.rint(p.uv[sl][p.valid[sl]]),axis=0)),
                polygon=np.round(p.uv[[l,l,t,t],[off,off+3*k,off+3*k,off]].astype(float),2).tolist()))
    if raw:
        return responses
    picked=[]
    for p in sorted(responses,key=lambda r:-r['score']):
        if not any(abs(p["x"]-q["x"])<.49*(p["width"]+q["width"]) for q in picked):
            picked.append(p)
    return sorted(picked,key=lambda r:r['x'])

def shade_frames(patches):
    """Lift only low exposures with usable range. Never paint or change a source photo."""
    from dataclasses import replace
    corrected = []
    for p in patches:
        values = p.gray[p.valid & ~p.blocked]
        if values.size < 300:
            continue
        low, high = np.percentile(values, (3, 98))
        if high > 165. or high - low < 52.:
            continue
        gain = min(2.6, 245. / high)
        result = np.clip(p.gray.astype(float) * gain, 0., 255.).round().astype(np.uint8)
        corrected.append(replace(p, gray=result))
    return corrected


def stacked_candidates(p, rows, length):
    """Check vertical alignment before discarding an alternative pane boundary."""
    lower = row_divisions(p, *rows[0], length, raw=True)
    upper = row_divisions(p, *rows[1], length)
    stacked = []
    for b in upper:
        mates = [a for a in lower if abs(a["x"] - b["x"]) < .18 and
                 abs(a["width"] - b["width"]) < .29 and a["coverage"] > .55 and a["pixels"] >= 40]
        if mates:
            best = max(mates, key=lambda a: a["score"] - 36. * abs(a["x"] - b["x"])
                       - 30. * abs(a["width"] - b["width"]))
            stacked.append(best)
    return stacked, upper


def consensus_stacks(patches,rows,length,height,grade,shade=False):
    hits=[]
    for p in patches:
        lows,highs=stacked_candidates(p,rows,length) if shade else [row_divisions(p,y,h,length)for y,h in rows]
        for a in lows:
            for b in highs:
                if (min(a["score"],b["score"])>=60 and min(a["coverage"],b["coverage"])>.55 and
                        min(a["pixels"],b["pixels"])>=40 and
                        abs(a["x"]-b["x"])<.18 and abs(a["width"]-b["width"])<.29):
                    hits.append([a,b])
    groups=[]
    eyes={p.camera:p.eye for p in patches}
    for seed in hits:
        support=[pair for pair in hits if all(abs(q["x"]-p["x"])<.18 and abs(q["width"]-p["width"])<.30
                                              for q,p in zip(seed,pair))]
        if len({a["camera"]for a,_ in support})<2:continue
        sep=max(np.linalg.norm(eyes[p[0]["camera"]]-eyes[q[0]["camera"]])for p in support for q in support)
        if sep<.55:continue
        center=round(float(np.median([r['x']for pair in support for r in pair])),3)
        width=round(float(np.median([r['width']for pair in support for r in pair])),3)
        if min(center,length-center)<.5*width+.26:continue
        if any(abs(v[0]['box'][0]-center)<width for v in groups):continue
        items=[]
        for index,(y,h) in enumerate(rows):
            witnesses=[pair[index]for pair in support]
            q=dict(kind="window",box=[center,y,width,h],witnesses=witnesses,divisions=3,
                   confidence=min(1.,round(float(np.median([r["score"]for r in witnesses]))/125.,3)),
                   gap_m=round(float(sep),3))
            op=as_opening(q,length,height,grade)
            if not op:break
            items.append(q)
        if len(items)==2:groups.append(items)
    return sorted(groups,key=lambda a:a[0]["box"][0])


def repeated_profiles(patches,rows,centres,width,length):
    """Compare both the height profile and mullion rhythm across matched rows."""
    radius=round(width*PPM*.60)
    profiles=[]
    for p in patches:
        if p.quality<7.:continue
        response=[]
        for y,dy in rows:
            a=PAD+round((y-.14)*PPM)
            z=PAD+round((y+dy+.14)*PPM)
            field=p.gray[a:z].astype(np.float32)
            maps=[]
            for cx in centres:
                start=PAD+round(cx*PPM)-radius
                if start<0 or start+2*radius+1>field.shape[1]:continue
                sl=np.s_[a:z,start:start+2*radius+1]
                if p.valid[sl].mean()<.52:continue
                template=p.gray[sl].astype(np.float32)
                if template.std()<12.:continue
                val=cv2.matchTemplate(field,template,cv2.TM_CCOEFF_NORMED)[0]
                order=cv2.matchTemplate(field.mean(0,keepdims=True),template.mean(0,keepdims=True),
                                        cv2.TM_CCOEFF_NORMED)[0]
                maps.append(.62*val+.38*order)
            if not maps:break
            score=np.max(maps,0)
            response.append(score)
        if len(response)!=2:continue
        total=np.minimum(*response)
        for idx in np.argsort(-total,kind="stable"):
            if total[idx]<.60:break
            cx=(idx+radius-PAD)/PPM
            if (min(cx,length-cx)<width*.5+.25 or any(abs(cx-x)<width+.16 for x in centres)
                    or any(r[0].camera==p.camera and abs(r[1]-cx)<width for r in profiles)):continue
            span=slice(idx+4,idx+2*radius-3)
            if any(p.blocked[PAD+round(y*PPM):PAD+round((y+dy)*PPM),span].mean()>.80 for y,dy in rows):
                continue
            profiles.append((p,float(cx),[round(float(r[idx]),3) for r in response]))
    return profiles


def propose(patches,found,length,height,grade):
    if len(patches)<2 or len({p.camera for p in patches})!=len(patches) or length<8. or height<4.45 or grade is None:return [],[]
    levels=sorted(bands(found,height),key=lambda r:(-r[2],r[0]))
    viable=[(a,b) for a in levels for b in levels if a[2]>=2 and b[2]>=2 and
            1.75<b[0]-a[0]<3.8 and b[0]-a[0]-a[1]>.40]
    if not viable:return [],[]
    bottom,top=max(viable,key=lambda pair:sum(r[2]for r in pair))
    rows=[bottom[:2],top[:2]]
    attached=consensus_stacks(patches,rows,length,height,grade)
    lifted=False
    if len(attached)<2:
        dim=shade_frames(patches)
        if len(dim)<2:
            return [],[]
        attached=consensus_stacks(dim,rows,length,height,grade,shade=True)
        if len(attached)<2:
            return [],[]
        for group in attached:
            for q in group:
                q["low_exposure"]=True
        lifted=True
    centres=[a["box"][0]for a,_ in attached]
    widths=[a["box"][2]for a,_ in attached]
    if np.ptp(widths)>.32:return [],[]
    width=float(np.median(widths))
    # Exposure compensation can rescue a frame, but does not authorize
    # extending its rhythm into areas with missing depth.
    seen=[] if lifted else repeated_profiles(patches,rows,centres,width,length)
    pairs=[]
    for i,(p,c,vals) in enumerate(seen):
        for q,d,other in seen[i+1:]:
            if (p.camera!=q.camera or min(abs(abs(c-d)-k) for k in np.diff(centres))>.28 or
                    abs(c-d)<width+.25 or min(max(vals),max(other))<.70):continue
            proof=[dict(camera=alt.camera,x=round(t,3),correlation=v) for alt,t,v in seen
                   if alt.camera!=p.camera and np.linalg.norm(alt.eye-p.eye)>.55 and
                   min(abs(c-t),abs(d-t))<.23]
            if not proof:continue
            pairs.append((min(vals+other),p.camera,[round(c,3),round(d,3)],vals,other,proof))
    inferred=[]
    used=set()
    for _,key,locations,left,right,proof in sorted(pairs,key=lambda r:-r[0]):
        if any(abs(x-y)<width+.14 for x in locations for y in used):
            continue
        for cx,similarity in zip(locations,(left,right)):
            for idx,(y,h) in enumerate(rows):
                op=as_opening(dict(kind="window",box=[cx,y,width,h]),length,height,grade)
                if op is None:
                    continue
                inferred.append(dict(opening=op,camera=key,correlation=similarity[idx],partner=locations,
                                     anchors=centres,independent_repeat=proof,divisions=3,
                                     evidence="inferred_from_repeated_frames"))
        used.update(locations)
    return [q for pair in attached for q in pair],inferred

def replay(patches,length,height,grade):
    from facade_scan import consensus,paired_panes
    raw=consensus(patches,grade,length,height)
    pairs=[pair for a in raw for b in raw if (pair:=paired_panes(a,b))]
    return propose(patches,pairs+raw,length,height,grade)
