"""Relightable layered roofing inferred from the spacing of observed courses.

The fitted values are spacing and a supported pigment range. Tab offsets, small
stone chips, roughness and millimetre relief are physical priors, never pixels
projected from a source photograph.
"""
from __future__ import annotations
import numpy as np


def return_uv(vertices):
    """Parameterize the end triangle parallel to its eave, from ridge to eave."""
    xyz=np.asarray(vertices,dtype=float)
    if xyz.shape!=(3,3):
        raise ValueError("Expected a measured triangular hip")
    k=int(np.argmax(xyz[:,1]))
    crest=xyz[k]
    a,b=xyz[(k+1)%3],xyz[(k+2)%3]
    axis=b-a
    if abs(axis[1])>.002 or np.linalg.norm(axis)<.5:
        raise ValueError("Roof end requires a level eave")
    dx=float((crest-a)@axis/(axis@axis))
    if not 0.<=dx<=1.:
        raise ValueError("Hip ridge outside eave")
    fall=a+axis*dx-crest
    st=[None]*3
    st[k]=[dx,0.]
    st[(k+1)%3]=[0.,1.]
    st[(k+2)%3]=[1.,1.]
    return a-fall,axis,fall,st


def levels(fit):
    rgb=fit.get('median_rgb')
    if rgb is None:
        return np.array([106.,101.,102.])
    color=np.array(rgb,dtype=float)
    tone=np.clip(104.+(color.mean()-134.)*.36,90.,120.)
    return tone+.74*(color-color.mean())


def synthesize(fit, width, depth, shape, seed):
    import cv2
    h,w=shape
    # Evaluate sub-pixel seams with area filtering before writing the atlas.
    hh=min(max(h,round(depth*80)),3*h)
    ww=min(max(w,round(width*60)),3*w)
    y,x=np.indices((hh,ww),np.float32)
    x=(x+.5)*width/ww
    y=(y+.5)*depth/hh
    rng=np.random.default_rng(seed)
    pitch=fit["pitch_m"]
    course=y/pitch
    i=course.astype(np.int32)
    rows=int(i.max())+1
    dy=(course-i)*pitch
    unit=pitch*2.05
    shift=rng.uniform(.03,.63,rows).astype(np.float32)
    spacing=rng.uniform(.88,1.12,rows).astype(np.float32)
    tx=x/(unit*spacing[i])+shift[i]+.5*(i%2)
    j=tx.astype(np.int32)
    dx=np.minimum(tx-j,1.+j-tx)*unit
    tabs=(rows,int(j.max())+1)
    tab=rng.normal(0.,.060,tabs).astype(np.float32)[i,j]
    patch=rng.uniform(.14,.81,tabs).astype(np.float32)[i,j]
    fragments=(np.mod(tx,1.)<patch)&(dy>.027)
    layer=rng.uniform(-.145,.046,tabs).astype(np.float32)[i,j]*fragments
    reveal=np.exp(-(dx/.007)**2)*(dy>.032)
    lap=np.exp(-(dy/.011)**2)
    noise=np.clip(rng.normal(0.,.054,(hh,ww)),-.146,.146).astype(np.float32)
    tone=1.+tab+noise+layer-.118*reveal-.167*lap
    base=levels(fit)
    tint=rng.normal(0.,1.8,(*tabs,3)).astype(np.float32)[i,j]
    alb=(base.astype(np.float32)+tint)*tone[...,None]
    # A shallow lip sheds water. Encoded green uses the UV convention (v up).
    height=.0030*dy/pitch-.0014*reveal+.0017*fragments-.0014*lap+.0013*noise
    dy,dx=np.gradient(height,depth/hh,width/ww)
    normal=np.stack([-dx,dy,np.ones_like(dx)],axis=2)
    rough=206.+noise*99.-tab*47.+15.*reveal+9.*lap
    def filtered(a):
        return cv2.resize(a.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
    normal=filtered(normal)
    normal/=np.maximum(.01,np.linalg.norm(normal,axis=2,keepdims=True))
    return filtered(alb),127.5+127.5*normal,filtered(rough)


def eave_swatch(buildings,folder):
    """One neutral trim set for overhangs, with no dark corrugated edge."""
    from PIL import Image
    fits=[b["roof_material_fit"] for b in buildings if b.get("roof_material_fit")]
    if not fits:
        return
    pitch=float(np.median([q["pitch_m"]for q in fits]))
    colors=[q["median_rgb"]for q in fits if q.get("median_rgb")]
    rgb=np.median(colors,axis=0).tolist() if colors else None
    pitch=4./round(4./pitch)
    maps=synthesize(dict(pitch_m=pitch,median_rgb=rgb),4.,4.,(512,512),46201)
    for name,m in zip(("albedo","normal","roughness"),maps):
        image=Image.fromarray(np.clip(np.rint(m),0.,255.).astype(np.uint8))
        image.save(folder/f"courses_{name}.jpg",quality=94,subsampling=0)

