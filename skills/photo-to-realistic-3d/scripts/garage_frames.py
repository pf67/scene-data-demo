"""Rectify recessed sectional doors at two distinct ranges before comparing jambs."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from facade_scan import PAD, PPM, pixels, rectify
from stereo_envelope import frame


def observe(p, which, size, grade, height):
    if p.behind is None or p.facing<.32 or p.quality<7.:
        return
    half=size*.5
    begin=PAD+round(which*half*PPM)
    end=PAD+round((which+1)*half*PPM)
    lo,hi=(PAD+round((grade+y)*PPM) for y in (.50,1.80))
    f=p.gray.astype(float)
    delta=f[lo:hi,begin+2:end+2]-f[lo:hi,begin-2:end-2]
    response=np.median(delta,axis=0)
    peaks=find_peaks(abs(response),distance=4,height=12.)[0]
    edges=[k for k in peaks if (abs(delta[:,k])>8).mean()>.57]
    pairs=[]
    for i in edges:
        for j in edges:
            span=(j-i)/PPM
            if (not .69*half<span<.93*half or not 3.50<span<6.02 or
                    min(i,len(response)-j)<5 or abs(.5*(i+j)-.5*(end-begin))>.106*(end-begin)):
                continue
            a,b=i+begin,j+begin
            inner=np.s_[lo:hi,a+6:b-6]
            good=p.valid[inner]&~p.blocked[inner]
            if (good.mean()<.44 or p.blocked[inner].mean()>.37 or
                    np.median(abs(p.behind[inner][good]))>.37 or
                    np.ptp(np.percentile(f[inner][good],[20,80]))>110.):
                continue
            pix=len(np.unique(np.rint(p.uv[inner][good]),axis=0))
            if pix<110:
                continue
            core=f[:,a+8:b-8]
            across=np.median(abs(core[4:]-core[:-4]),axis=1)
            def level(base,offset):
                idx=PAD+round(base*PPM)-2
                n=round(offset*PPM)
                m=int(np.argmax(across[idx-n:idx+n+1]))+idx-n
                return (m+2-PAD)/PPM,across[m]
            bottom,foot=level(grade+.05,.17)
            top,head=level(min(grade+2.30,height-.51),.255)
            if not (min(head,foot)>12. and max(head,foot)>24. and 1.8<=top-bottom<=2.69):
                continue
            strength=abs(response[i])+abs(response[j])+.22*min(head,foot)
            score=strength-45.*abs(span/half-.837)
            pairs.append((score,dict(camera=p.camera,x=round(float(.5*(a+b)-PAD)/PPM,3),
                                     sill=round(bottom,3),top=round(top,3),width=round(float(span),3),
                                     pixels=pix,score=round(float(strength),3))))
    if pairs:
        return max(pairs,key=lambda item:item[0])[1]


def agree(a,b):
    return (abs(a["x"]-b["x"])<.22 and abs(a["width"]-b["width"])<.34 and
            abs(a["sill"]-b["sill"])<.22 and abs(a["top"]-b["top"])<.345)


def pair(patches,params,length,height):
    grade=params["grade"]
    results=[]
    for j,views in enumerate(patches):
        rows=[r for p in views if (r:=observe(p,j,length,grade,height))]
        groups=[[v for v in rows if agree(v,r)]for r in rows]
        best=max(groups,key=len,default=[])
        keys={x["camera"]for x in best}
        if len(keys)<2 or len(keys)!=len(best):
            return []
        eyes=[p.eye for p in views if p.camera in keys]
        if max(np.linalg.norm(x-y) for x in eyes for y in eyes)<.65:
            return []
        x,bottom,top,w=np.median([[v["x"],v["sill"],v["top"],v["width"]] for v in best],axis=0)
        sill=.67*grade+.33*bottom
        depth=params["panels"][j]["pocket_m"]
        opening=dict(kind="shutter",x=round(float(x),3),width=round(float(w),3),bottom=round(float(sill),3),
                     height=round(float(top-sill),3),depth=depth)
        if (not .10<=depth<=1.20 or not .10<sill<height-1.79 or top>height-.19 or
                min(x-w*.5,length-x-w*.5)<.22):
            return []
        results.append(dict(opening=opening,witnesses=best))
    a,b=(q["opening"] for q in results)
    gap=b["x"]-a["x"]-.5*(a["width"]+b["width"])
    if (not .25<gap<1.8 or abs(a["height"]-b["height"])>.41 or
            abs(a["width"]-b["width"])>.67 or abs(a["bottom"]-b["bottom"])>.21):
        return []
    return results


class GarageSurvey:
    def __init__(self,buildings):
        self.grids={}
        for b in buildings:
            params=b.get("garage_return")
            if not params or b["walls"][2]["role"]=="party_wall":
                continue
            rows=[]
            for panel in params["panels"]:
                grid=pixels(b,2,dict(offset=-panel["pocket_m"],slope=0.))
                if grid is not None:
                    rows.append((grid,[]))
            if len(rows)==2:
                self.grids[b["id"]]=b,rows

    def visit(self,cam,rgb,depth):
        for b,rows in self.grids.values():
            normal=frame(b,2)[2]
            for grid,frames in rows:
                patch=rectify(grid,normal,cam,rgb,depth,None,{})
                if patch is not None:
                    frames.append(patch)

    def read(self):
        results={}
        for bid,(b,rows) in self.grids.items():
            windows=pair([v[1] for v in rows],b["garage_return"],frame(b,2)[3],b["height_m"])
            if windows:
                results[bid]=windows
        return results


def register(buildings,observations,*,verify=False):
    """The garage is part of the same solid shell, with a genuine setback behind the jambs."""
    for b in buildings:
        if not b.get("garage_return"):
            if any(w.get("stepped_panels") for w in b["walls"]):
                raise ValueError("Detached transverse door measurements")
            continue
        wall=b["walls"][2]
        rows=observations.get(b["id"],[])
        if not rows:
            if verify and (wall.get("stepped_panels") or wall.get("apertures")):
                raise ValueError("Unobserved garage apertures")
            continue
        if wall.get("opening_evidence")=="reviewed" or wall["role"]=="party_wall":
            raise ValueError("Cannot place garage entries on a protected wall")
        entries=[r["opening"] for r in rows]
        fields=dict(stepped_panels=rows,apertures=entries,sectional_centers=[q["x"] for q in entries],
                    opening_evidence=[dict(kind="shutter",x=r["opening"]["x"],evidence="offset_frame",
                                           cameras=[p["camera"]for p in r["witnesses"]])for r in rows])
        if verify:
            if not all(wall.get(k)==v for k,v in fields.items()):
                raise ValueError("Changed sectional panel or measured depth")
        else:
            wall.update(fields)
        from facade_geometry import wall_openings
        wall_openings(b,2,frame(b,2)[-1],b["height_m"])
