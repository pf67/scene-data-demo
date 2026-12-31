"""Separate foreground mass below a partly visible head from the host wall."""
from __future__ import annotations
import numpy as np


def per_view(r,grade,offset,length,green=False):
    from scipy.ndimage import label,binary_closing
    rgb=r["rgb"].astype(float)
    x,d,y=r["x"],r["d"],r["y"]-grade
    wall=(x>.25)&(x<length-.25)&(abs(d-offset)<.43)&(y>1.1)&(y<2.92)
    if wall.sum()<85:
        return []
    bright=np.percentile(rgb[wall].mean(axis=1),72.)
    good=((x>.18)&(x<length-.18)&(y>.31)&(y<2.68)&
          (d>offset+.46)&(d<offset+1.82)&(rgb.mean(1)<.63*bright))
    if green:
        red,g,b=rgb.T
        good&=(g-red>7)&(2*g-red-b>1)
    ids=np.flatnonzero(good)
    if len(ids)<74:
        return []
    ij=np.int32(np.column_stack((x[ids],y[ids]))/.169)
    shape=(int(length/.169)+2,18)
    density=np.bincount(ij[:,0]*shape[1]+ij[:,1],minlength=np.prod(shape)).reshape(shape)
    segments,count=label(binary_closing(density>=2,structure=np.ones((2,2))))
    out=[]
    for index in range(1,count+1):
        idx=ids[segments[ij[:,0],ij[:,1]]==index]
        if len(idx)<85:
            continue
        left,right=np.percentile(x[idx],[3.,97.])
        low,top=np.percentile(y[idx],[5.,97.])
        depth=np.percentile(d[idx],[10.,50.,90.])
        if (not .65<right-left<2.75 or top-low<.56 or top<1.12
                or depth[2]-depth[0]<.26 or np.std(rgb[idx].mean(axis=1))<2.1):
            continue
        out.append(dict(camera=r["cam"],x=round(float((left+right)*.5),3),width=round(float(right-left),3),
                        depth=depth.round(3).tolist(),top=round(float(top),3),n=len(idx),
                        rgb=np.median(rgb[idx],axis=0).round(1).tolist()))
    return out


def detect(b,i,records,plane):
    from stereo_envelope import frame
    w=b["walls"][i]
    if not b.get("end_apron") or b["end_apron"]["edge"]!=i or not w.get("occluded_heads"):
        return []
    length=frame(b,i)[-1]
    grade=plane["grade"]
    off=max(0.,plane["offset"])
    eyes={r["cam"]:r["eye"]for r in records}
    result=[]
    for green in (False,True):
        obs=[q for r in records for q in per_view(r,grade,off,length,green)]
        # Low points at the edge of a shadow cannot support an extra volume.
        # Require a dark, three-dimensional screen directly below a confirmed
        # partial head or an independent green-chroma signal on the same wall.
        candidates=[]
        for seed in obs:
            band=[q for q in obs if (abs(q["x"]-seed["x"])<.42 and abs(q["width"]-seed["width"])<.48
                  and abs(q["top"]-seed["top"])<.33 and abs(q["depth"][2]-seed["depth"][2])<.39)]
            names={r["camera"] for r in band}
            if len(names)<5 or len(names)!=len(band):
                continue
            if sum(k.startswith("revisit_") for k in names)<3 or sum(k.startswith("survey_") for k in names)<2:
                continue
            if np.max(np.ptp([eyes[k]for k in names],axis=0))<4.:
                continue
            x,width,top,outer=np.median([[q["x"],q["width"],q["top"],q["depth"][2]]for q in band],axis=0)
            if not green and not any(abs(g["opening"]["x"]-x)<.54 and
                    grade+top>g["opening"]["bottom"]+.14 for g in w["occluded_heads"]):
                continue
            if (not .92<=width<=2.25 or min(x,length-x)<width*.55 or not 1.02<top<2.55
                    or not .68<outer<2.03 or
                    any(abs(x-op["x"])<.5*(op["width"]+width)+.62 for op in w.get("apertures",())
                        if op["kind"]!="window")):
                continue
            candidates.append((len(band),dict(kind="screen_plant",edge=i,x=round(float(x),3),
                width=round(float(width),3),top=round(grade+float(top),3),grade=grade,
                front=round(float(outer),3),colour="green" if green else "dark",
                color_rgb=np.median([q["rgb"]for q in band],axis=0).round(1).tolist(),observations=band,
                inferred=["shrub_identity","branching","centre_depth","leaves","hidden_base"])))
        if not candidates:
            continue
        group=max(candidates,key=lambda x:x[0])[1]
        if not any(abs(p["x"]-group["x"])<.5*(p["width"]+group["width"])+.13 for p in result):
            result.append(group)
    return result


def register(buildings,ends,*,verify=False):
    by_id={}
    for b,i,records in ends.items:
        plane=ends.layout[b["id"]]["planes"][str(i)]
        plants=detect(b,i,records,plane)
        if plants:
            by_id[b["id"]]=plants
    for b in buildings:
        rows=by_id.get(b["id"],[])
        if verify and b.get("screen_plants",[])!=rows:
            raise ValueError("Foreground volumes do not agree with the registered viewpoints")
        if rows and not verify:
            b["screen_plants"]=rows
    return [dict(building=key,edge=z["edge"],x=z["x"],count=len(z["observations"]))
            for key,rows in by_id.items() for z in rows]
