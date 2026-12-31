"""Secondary matching on exposed fragments. Keep small fields separate from full-wall evidence."""
from __future__ import annotations

from itertools import combinations
import hashlib
import cv2
import numpy as np

from facade_scan import PPM
from wall_fusion import adequate_resolution, clean, support_area


def sample(b, i, plane, patches):
    """Three distinct co-visible camera samples per pixel, plus broad spatial support."""
    w=b["walls"][i]
    if (len(patches)<3 or w["role"]=="party_wall" or w.get("field_paint") or
            w.get("finish_source")=="reviewed" or w.get("opening_evidence")=="reviewed"
            or b.get("height_source")!="stereo" or b.get("protected") or b.get("measured")):
        return None
    field,gross=support_area(b,i,plane,patches[0].gray.shape)
    masks={}
    for p in patches:
        if p.facing<.395 or p.quality<5. or p.behind is None:
            continue
        accepted=clean(p,field)&adequate_resolution(p)&(abs(p.behind)<.28)
        if accepted.sum()>=120:
            masks[p.camera]=p,accepted
    choices=[]
    for keys in combinations(sorted(masks),3):
        images=[masks[k][0] for k in keys]
        spans=[np.linalg.norm(p.eye-q.eye) for p,q in combinations(images,2)]
        if min(spans)<.55 or max(spans)<1.42:
            continue
        ok=np.logical_and.reduce([masks[k][1] for k in keys])
        if ok.sum()<155:
            continue
        pixels=np.stack([p.color[ok].astype(np.float32) for p in images])
        rgb=np.median(pixels,axis=0)
        stable=np.max(np.ptp(pixels,axis=0),axis=1)<19.
        if stable.sum()<140:continue
        ref=np.median(rgb[stable],axis=0)
        ok[ok]=stable&(np.max(abs(rgb-ref),axis=1)<16.)
        match=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        _,components,stats,_=cv2.connectedComponentsWithStats(match,8)
        sizeable=np.where(stats[1:,4]>=45)[0]+1
        good=ok&np.isin(components,sizeable)
        count=int(good.sum())
        if count<160:
            continue
        y,x=np.nonzero(good)
        distinct=[len(np.unique(np.rint(p.uv[good]),axis=0))for p in images]
        sample=np.stack([p.color[good]for p in images])
        color=np.median(sample,axis=(0,1))
        span=[round(float(np.ptp(k)/PPM),3) for k in (x,y)]
        mad=float(np.median(np.max(np.abs(sample.astype(float)-color),axis=2)))
        if (min(distinct)<100 or min(span)<.76 or count<.0095*gross.sum() or
                not 54.<color.mean()<134. or not 7.<color[2]-color[0]<56. or mad>9.):
            continue
        choices.append((count,dict(cameras=list(keys),gap_m=round(float(max(spans)),3),
                  median_rgb=color.tolist(),cells=count,fraction=round(float(count/gross.sum()),6),
                  distinct=distinct,span_m=span,coverage=round(float(count/field.sum()),4),
                  mask_sha256=hashlib.sha256(np.packbits(good).tobytes()).hexdigest(),
                  residual=round(mad,2),evidence="small_neutral_fragment_only")))
    return max(choices,key=lambda t:t[0])[1] if choices else None


def fragments(buildings,layout,fields,*,verify=False):
    """A local neutral chip can disprove a default red material without certifying the full wall."""
    records=[]
    for b in buildings:
        planes=layout.get(b["id"],{}).get("planes",{})
        grey=any(w.get("field_paint") and w["swatch"].startswith("plaster_") for w in b["walls"])
        found={}
        for i,w in enumerate(b["walls"]):
            hit=sample(b,i,planes.get(str(i),{}),fields.get((b["id"],i),[]))
            if hit:
                found[i]=hit
        for i,w in enumerate(b["walls"]):
            hit=found.get(i)
            if verify and w.get("small_fragment")!=hit:
                raise ValueError("Partial finish is not supported by three photographs")
            if not hit:
                continue
            if not verify:
                w["small_fragment"]=hit
            change=(grey and len(found)>=2 and not w.get("observed_rgb")
                    and w.get("finish_source")=="building" and w["swatch"]=="red_brick")
            if not verify and change:
                w.update(swatch="plaster_grey",finish_source="neutral_fragment")
            if w.get("finish_source")=="neutral_fragment" and (
                    not grey or len(found)<2 or w.get("observed_rgb") or w["swatch"]!="plaster_grey"):
                raise ValueError("Cannot replace an observed facade using a fragment")
            records.append(dict(hit,edge=i,building=b["id"],finish=w["swatch"]))
    return records
