"""Two-view paint samples in metres, excluding every modeled aperture and return.

A repeated diffuse colour supplies only an albedo adjustment. Neither an input
patch nor a projected pixel array is shipped to the texture generator.
"""
from __future__ import annotations
import hashlib
from itertools import combinations

import cv2
import numpy as np

from facade_scan import PPM, PAD
from stereo_envelope import frame


def estimate(b,edge,patches,plane):
    from facade_geometry import wall_openings
    w=b["walls"][edge]
    if (not w.get("swatch","").startswith("plaster_") or len(patches)<2 or
            w.get("finish_source")=="reviewed" or w.get("opening_evidence")=="reviewed" or
            w.get("role")=="party_wall" or plane.get("grade") is None):
        return None
    length=frame(b,edge)[3]
    height=b["height_m"]
    yy,xx=(np.indices(patches[0].gray.shape)-PAD)/PPM
    gross=(xx>=0.)&(xx<length)&(yy>=0.)&(yy<height)
    field=((xx>.14)&(xx<length-.14)&(yy>max(0.,plane["grade"])+.18)&(yy<height-.24))
    for op in wall_openings(b,edge,length,height):
        field &= ~((abs(xx-op.x)<.5*op.width+.10)&(yy>op.bottom-.09)&(yy<op.bottom+op.height+.09))
    if "belt_course" in w:
        band=w["belt_course"]
        field &= (yy<band["bottom"]-.12)|(yy>band["top"]+.12)
    if field.sum()<max(380,.14*gross.sum()):
        return None
    best=None
    for a,c in combinations(patches,2):
        gap=float(np.linalg.norm(a.eye-c.eye))
        if a.camera==c.camera or gap<.55 or min(a.quality,c.quality)<5. or min(a.facing,c.facing)<.39:
            continue
        common=field&a.valid&c.valid&~a.blocked&~c.blocked
        for p in (a,c):
            for mask in p.hints.values():
                common &= ~mask
            common &= (p.gray>48)&(np.max(p.color,axis=2)<253)
        shared=common&(np.max(abs(a.color.astype(float)-c.color),axis=2)<23.)
        if shared.sum()<max(.25*field.sum(),180):
            continue
        rgb=(a.color.astype(float)+c.color)*.5
        median=np.median(rgb[shared],axis=0)
        brightness=float(np.mean(median))
        # Shadowed paint under blue skylight and nearly neutral sunlit siding
        # are distinct modes. Exclude vegetation, glass and saturated surfaces.
        r,g,blue=median
        if 59.<brightness<147. and 7.<blue-r<min(56.,.62*brightness) and abs(2*g-r-blue)<31.:
            mode="shade"
        elif 174.<brightness<248. and np.ptp(median)<30.:
            mode="sunlit"
        else:
            continue
        keep=shared&(np.max(abs(rgb-median),axis=2)<=23.)
        kernel=np.ones((3,3),np.uint8)
        keep=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,kernel)
        _,island,stats,_=cv2.connectedComponentsWithStats(keep,connectivity=8)
        sizable=np.flatnonzero(stats[:,4]>=max(30.,.01*field.sum()))
        keep=np.isin(island,sizable[sizable>0])
        count=int(keep.sum())
        if (count<max(160,.22*field.sum(),.52*shared.sum(),.065*gross.sum()) or
                np.ptp(xx[keep])<length*.45 or np.ptp(yy[keep])<.60):
            continue
        core=rgb[keep]
        swatch=np.median(core,axis=0)
        if np.median(np.max(abs(core-swatch),axis=1))>12.:
            continue
        proof=[]
        for p in (a,c):
            uv=np.unique(np.rint(p.uv[keep]).astype(np.int32),axis=0)
            if len(uv)<100 or np.ptp(uv,axis=0).min()<6:
                break
            proof.append(dict(camera=p.camera,distinct=len(uv),
                bounds_px=np.percentile(uv,[5.,95.],axis=0).round(1).ravel().tolist()))
        if len(proof)!=2:
            continue
        item=dict(method="two_view_pigment",kind=mode,median_rgb=swatch.round(2).tolist(),
                  gross_cells=int(gross.sum()),field_cells=int(field.sum()),support_cells=count,
                  full_fraction=round(count/int(gross.sum()),6),field_fraction=round(count/int(field.sum()),6),
                  gap_m=round(gap,3),witnesses=proof,
                  mask_sha256=hashlib.sha256(np.packbits(keep).tobytes()).hexdigest())
        if best is None or best["support_cells"]<count:
            best=item
    return best


def attach(buildings,measurements,seen):
    for b in buildings:
        for i,w in enumerate(b["walls"]):
            ps=seen.get((b["id"],i))
            if not ps:
                continue
            row=estimate(b,i,ps,measurements[b["id"]]["planes"][str(i)])
            if row:
                w["field_paint"]=row
