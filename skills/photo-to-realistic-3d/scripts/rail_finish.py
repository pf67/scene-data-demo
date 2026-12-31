"""Exterior board finishes from fusible rail strips. No camera image can be used as a swatch."""
from __future__ import annotations

import hashlib
from io import BytesIO
from itertools import combinations
import numpy as np


def measure(b,i,r,records):
    if r["kind"] not in ("porch","balcony"):
        return None
    rows=[]
    eyes={}
    for sample in records:
        x,d,y=sample["x"],sample["d"],sample["y"]
        face=r["depth"]-.066
        lip=r["top"]+r.get("rail",.96)-.014
        band=(abs(x-r["x"])<r["width"]*.5-.12)&(abs(d-face)<.22)
        band&=(abs(y-r["top"]+.10)<.12)|(abs(y-lip)<.106)
        if band.sum()<43:
            continue
        rgb=sample["rgb"][band].astype(float)
        red,green,blue=rgb.T
        # Require recurring neutral/warm timber, not a white screen, extreme
        # backlight, a dark pane or a few bright leaves in front of the rail.
        good=((red>1.05*blue)&(red<1.90*blue)&(red<238.)&(red>75.)&
              (np.ptp(rgb,axis=1)<80.)&(abs(green-.5*(red+blue))<11.))
        if good.sum()<38 or good.mean()<.61:
            continue
        spread=float(np.ptp(np.percentile(x[band][good],[7,93])))
        if spread<min(1.92,r["width"]*.36):
            continue
        median=np.median(rgb[good],axis=0)
        if (not 124.<median.mean()<222. or np.median(np.max(abs(rgb[good]-median),axis=1))>18.):
            continue
        eyes[sample["cam"]]=sample["eye"]
        rows.append(dict(camera=sample["cam"],pixels=int(good.sum()),rgb=median.tolist(),span_m=round(spread,3)))
    if len(rows)<4:
        return None
    ref=np.median([f["rgb"] for f in rows],axis=0)
    rows=[v for v in rows if np.max(abs(v["rgb"]-ref))<18.]
    if (len({v["camera"] for v in rows})<4 or
            len({v["camera"].startswith("revisit_") for v in rows})<2):
        return None
    span=max(np.linalg.norm(eyes[q["camera"]]-eyes[z["camera"]])for q,z in combinations(rows,2))
    if span<2.:
        return None
    color=np.median([r["rgb"]for r in rows],axis=0)
    return dict(building=b["id"],edge=i,x=r["x"],kind=r["kind"],observations=rows,
                median_rgb=color.round(2).tolist(),span_m=round(float(span),3),
                diffuse_rgb=np.clip(color*.85,82.,191.).round(1).tolist(),
                inferred=["board_species","microstructure","instrument_response"])


def maps(ledger):
    """Procedural microstructure with a periodic long axis and separate material bands."""
    from PIL import Image
    import cv2
    H,W=192,1024
    rng=np.random.default_rng(41903)
    v,u=np.mgrid[:H,:W].astype(np.float32)
    a=2.*np.pi*u/W
    albedo,normal,rough=[],[],[]
    for rgb in [[147.,117.,96.]]+[q["diffuse_rgb"]for q in ledger]:
        def noise(h,w):
            block=rng.normal(0,1,(h,w)).astype(np.float32)
            return cv2.remap(block,u*(w/W),v*(h/H),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
        bend=noise(4,5)
        fibers=noise(110,14)
        soft=noise(22,8)
        coarse=noise(8,5)
        ridges=np.sin(1.71*v+.50*np.sin(2*a)+2.41*bend)
        grit=rng.standard_normal((H,W)).astype(np.float32)
        knot=np.zeros_like(a)
        for j in range(6):
            center=rng.uniform(0.,W)
            dx=np.minimum(abs(center-u),W-abs(center-u))
            dist=np.hypot(dx*.28,v-rng.uniform(0,H))
            knot+=np.exp(-dist*.14)*(1.+.47*np.sin(dist*1.4))
        light=3.2*coarse+3.7*soft+4.4*fibers+2.1*ridges+2.5*grit-22.*knot
        albedo.append(np.clip(np.asarray(rgb)+light[:,:,None],18.,238.).astype(np.uint8))
        relief=.046*fibers+.034*ridges+.019*grit+.052*soft-.14*knot
        gy,gx=np.gradient(relief)
        n=np.stack([-gx,gy,np.ones_like(gx)],axis=-1)
        n/=np.linalg.norm(n,axis=-1,keepdims=True)
        normal.append(np.rint(127.5+127.5*n).astype(np.uint8))
        rough.append(np.clip(175.+.62*light+5.8*grit,118.,218.).astype(np.uint8))
    for name,parts in (("grain_color",albedo),("grain_normal",normal),("grain_rough",rough)):
        buffer=BytesIO()
        Image.fromarray(np.vstack(parts)).save(buffer,format="PNG",compress_level=4)
        yield name+".png",buffer.getvalue()


def swatches(folder,ledger,*,verify=False):
    output={}
    if not ledger:
        return output
    where=folder/"swatches"
    if not verify:
        where.mkdir(exist_ok=True)
    for label,blob in maps(ledger):
        path=where/label
        if verify:
            if path.read_bytes()!=blob:
                raise ValueError("The exterior timber swatch changed after measurement")
        else:
            path.write_bytes(blob)
        output[label]=hashlib.sha256(blob).hexdigest()
    return output
