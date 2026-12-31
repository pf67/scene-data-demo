"""Small twig swatches for real crown volumes and individual branching leaf sprays."""
from __future__ import annotations

import cv2
import numpy as np


def twig_pattern(pigment,seed,*,sprig=False,detail=1.):
    """Tileable groups of small, individually shaded leaves, never a whole tree image."""
    side=512
    rng=np.random.default_rng(seed)
    alpha=np.zeros((side,side),np.uint8)
    rgb=np.broadcast_to(np.asarray(pigment,float)[::-1],(side,side,3)).copy().astype(np.uint8)
    paint=np.asarray(pigment,float)
    for _ in range(round((95 if sprig else 185)*detail)):
        a,b=rng.random(2)
        if sprig and np.hypot(a-.5,(b-.48)*.91)>.417:
            continue
        length=rng.uniform(27.,80.)
        direction=rng.uniform(-np.pi,np.pi)
        dx,dy=np.cos(direction),np.sin(direction)
        hue=rng.uniform(.67,1.28)
        origin=side*np.array([a,b])-.5*length*np.array([dx,dy])
        for j in range(9):
            side_sign=(-1)**j
            turn=direction+side_sign*rng.uniform(.43,1.31)
            u,v=np.cos(turn),np.sin(turn)
            scale=rng.uniform(.5,1.)*(1.2-.04*j)
            start=origin+np.array([dx,dy])*length*j/8
            center=start+np.array([u,v])*11.*scale
            away=np.array([-v,u])*rng.uniform(3.1,6.6)*scale
            tip=center+np.array([u,v])*11.*scale
            pts=np.rint([start,center+away,tip,center-away]).astype(np.int32)
            shade=paint*hue*rng.uniform(.68,1.34)+rng.normal(0.,6.,3)
            tint=tuple(np.clip(shade[::-1],15,244).astype(float))
            shifts=[(0,0)]
            if np.min(pts)<0 or np.max(pts)>=side:
                shifts=[(x,y)for x in (-side,0,side)for y in (-side,0,side)]
            for shift in shifts:
                leaf=pts+np.asarray(shift,np.int32)
                cv2.fillConvexPoly(alpha,leaf,255)
                cv2.fillConvexPoly(rgb,leaf,tint)
                cv2.fillConvexPoly(rgb,leaf[[0,2,3]],tuple(.79*n for n in tint))
    return np.dstack([rgb,alpha])


def generate(folder,seasonal):
    """Retain a dense green core, allowing more openings through warm autumn leaves."""
    palettes={"leaf":([78.,94.,49.],.94)}
    for name,material in seasonal.items():
        if name not in ("gold","rust"):
            continue
        gains=[1.25,1.18,1.03] if name=="gold" else [1.1,1.02,.87]
        color=np.clip(np.array(material["rgb"])*gains,18.,226.)
        palettes[name]=(color,.39 if name=="gold" else .55)
    result={}
    for name,(color,density) in palettes.items():
        result[name]={}
        for sprig,label in enumerate(("shell","sprig")):
            seed={"leaf":140,"gold":138,"rust":139}[name]+10*sprig
            swatch=twig_pattern(color,seed,sprig=bool(sprig),detail=density*(1.16 if sprig else 1.))
            path=folder/("twigs_"+name+"_"+label+".png")
            if not cv2.imwrite(str(path),swatch):
                raise OSError("Cannot write leaf material")
            result[name][label]=str(path)
    return result
