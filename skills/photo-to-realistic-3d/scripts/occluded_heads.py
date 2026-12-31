"""Find the visible head of a partly occluded double window on the same plane.

Match only a small upper strip against a measured pair on that wall. Keep
the inferred sill and thickness separate from directly observed frames.
"""
from __future__ import annotations

import cv2
import numpy as np

from facade_scan import PAD, PPM, conflicts
from stereo_envelope import frame


def strip(patch,source,length):
    if patch.facing<.62 or patch.quality<6.:
        return
    center=round(PAD+PPM*source["x"])
    top=round(PAD+PPM*(source["bottom"]+source["height"]))
    radius=round(.5*PPM*source["width"])
    half=radius+3
    full=round(PPM*source["height"])
    height=round(.46*full)
    if center<half or center+half>=patch.gray.shape[1] or top>=len(patch.gray) or top-full<0:
        return
    band=slice(top-height,top+1)
    if patch.valid[band,center-radius:center+radius].mean()<.70:
        return
    chart=patch.gray[band]
    ref=chart[:,center-half:center+half+1]
    if ref.std()<9.:
        return
    sims=cv2.matchTemplate(chart,ref,cv2.TM_CCOEFF_NORMED)[0]
    pos=(np.arange(len(sims))+half-PAD)/PPM
    allowed=(abs(pos-source["x"])>source["width"]+.21)&(pos>source["width"]*.5+.22)
    allowed&=pos<length-source["width"]*.5-.22
    if not allowed.any():
        return
    best=int(np.argmax(np.where(allowed,sims,-1.)))
    if sims[best]<.83:
        return
    x=best+half
    if patch.valid[band,x-radius:x+radius].mean()<.78:
        return
    # A uniformly dark patch, eave, branch or isolated divider is insufficient.
    # The two side stiles and the centre mullion must all stand above both lights.
    profile=np.median(chart[:-2],axis=0)
    def peak(t):
        return float(np.max(profile[t-2:t+3]))
    def mean(t):
        return float(np.median(profile[t-2:t+3]))
    lights=[mean(x+sign*round(.53*radius)) for sign in (-1,1)]
    contrast=min(peak(x-radius),peak(x),peak(x+radius))-max(lights)
    if contrast<13. or abs(lights[0]-lights[1])>20.:
        return
    lower=patch.gray[top-full:top+1]
    score=cv2.matchTemplate(lower[:,x-half:x+half+1],lower[:,center-half:center+half+1],cv2.TM_CCOEFF_NORMED)
    return dict(camera=patch.camera,x=round(float(pos[best]),4),correlation=round(float(sims[best]),4),
                whole=round(float(score[0,0]),4),contrast=round(contrast,1))


def detect(b,i,patches):
    from facade_geometry import wall_openings
    w=b["walls"][i]
    if (not w.get("stereo_openings") or b.get("stories")!=1 or w.get("role")=="party_wall"
            or w.get("registered_openings") or w.get("opening_evidence")=="reviewed"
            or w.get("finish_source")=="reviewed" or w.get("belt_course")):
        return []
    originals=list(w.get("apertures",()))
    for q in w.get("occluded_heads",()):
        if originals.count(q["opening"])!=1:
            raise ValueError("Missing or duplicate concealed opening")
        originals.remove(q["opening"])
    views={p.camera:p for p in patches}
    length=frame(b,i)[3]
    accepted=[]
    for group in w["stereo_openings"]:
        src=group["opening"]
        if (src["kind"]!="window" or src not in originals or not .95<=src["width"]<=1.72
                or not .83<=src["height"]<=1.72 or len(group.get("panes",[]))!=2):
            continue
        found=[vote for p in views.values() if (vote:=strip(p,src,length))]
        if len(found)<4:
            continue
        median=float(np.median([q["x"] for q in found]))
        votes=[q for q in found if abs(q["x"]-median)<.13]
        extra=sum(q["camera"].startswith("revisit_") for q in votes)
        if (extra<2 or len(votes)-extra<2 or sum(q["whole"]<q["correlation"]-.16 for q in votes)<3):
            continue
        eyes=np.array([views[q["camera"]].eye for q in votes])
        if np.max(np.linalg.norm(eyes[:,None,:]-eyes,axis=-1))<3.:
            continue
        op=dict(src,x=round(median,3))
        if (any(conflicts(op,q) for q in originals)
                or any(conflicts(op,q["opening"]) for q in accepted)):
            continue
        trial=dict(b,walls=list(b["walls"]))
        trial["walls"][i]=dict(w,apertures=originals+[q["opening"] for q in accepted]+[op])
        try:
            wall_openings(trial,i,length,b["height_m"])
        except ValueError:
            continue
        accepted.append(dict(opening=op,source_x=src["x"],divisions=2,observations=votes,
                             evidence="repeated_head",inferred=["sill","height","recess","glass"]))
    return accepted


def register(buildings,fields,*,verify=False):
    result=[]
    for b in buildings:
        for i,w in enumerate(b["walls"]):
            matches=detect(b,i,fields.get((b["id"],i),()))
            if verify and w.get("occluded_heads",[])!=matches:
                raise ValueError("Repeated window heads disagree with fit and revisit photos")
            if not matches:
                continue
            if not verify:
                w["occluded_heads"]=matches
            for r in matches:
                mark=dict(kind="window",x=r["opening"]["x"],evidence=r["evidence"],
                          cameras=[q["camera"]for q in r["observations"]])
                if verify:
                    if mark not in w["opening_evidence"] or w["apertures"].count(r["opening"])!=1:
                        raise ValueError("Unbound partial head")
                else:
                    w["apertures"].append(r["opening"])
                    w["opening_evidence"].append(mark)
                result.append(dict(building=b["id"],edge=i,**r))
    return result
