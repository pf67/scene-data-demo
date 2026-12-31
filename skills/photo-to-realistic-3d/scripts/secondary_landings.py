"""Recover partially hidden end projections from independent camera arcs."""
from __future__ import annotations

import numpy as np

from stereo_envelope import frame


def balconies(b,i):
    return [f for f in b.get("stereo_structures",()) if f["kind"]=="balcony" and f["edge"]==i]


def terminal(b,i,records):
    """Register the visible end of a deck. Do not treat the occluded extent as measured."""
    decks=balconies(b,i)
    if len(decks)<2:
        return None
    level,depth=np.median([[f["top"],f["depth"]]for f in decks],axis=0)
    length=frame(b,i)[3]
    if np.ptp([f["top"] for f in decks])>.14 or np.ptp([f["depth"]for f in decks])>.22:
        return None
    ends=[]
    for sign in (-1,1):
        def coord(x):
            return length-x if sign>0 else x
        if any(coord(f["x"])-f["width"]*.5<5. for f in decks):
            continue
        matches=[]
        for r in records:
            x,d,y=coord(r["x"]),r["d"],r["y"]
            red,green,blue=r["rgb"].astype(np.float32).T
            base=((x>1.80)&(x<4.8)&(y>level-.22)&(y<level+1.16)&
                  (red>89.)&(red>blue+8.)&(abs(red-green)<44.)&(abs(blue-green)<32.))
            tip=base&(abs(d-depth)<.62)
            if tip.sum()<35:
                continue
            middle=np.median(x[tip])
            keep=tip&(abs(x-middle)<.28)
            if (keep.sum()<32 or np.mean(keep[tip])<.64 or
                    np.ptp(np.percentile(y[keep],[6.,94.]))<.65):
                continue
            run=base&(abs(x-middle)<.33)&(d>.57)&(d<depth-.21)
            if run.sum()<21 or np.ptp(np.percentile(d[run],[6.,94.]))<.49:
                continue
            matches.append(dict(camera=r["cam"],on_tip=int(keep.sum()),along_edge=int(run.sum()),
                width=round(float(middle),3),end=round(float(np.median(d[keep])),3),
                height=round(float(np.percentile(y[keep],91)),3)))
        if len(matches)<2 or np.ptp([r["width"]for r in matches])>.32:
            continue
        # A different arc can see the base of the return but miss the top
        # rail behind a tree. Require an independent vertical cluster exactly
        # on the proposed edge, spanning the floor measured on adjacent decks.
        extent=np.median([q["width"] for q in matches])
        opposite=[]
        for r in records:
            if any(q["camera"]==r["cam"] for q in matches):
                continue
            x,d,y=coord(r["x"]),r["d"],r["y"]
            red,green,blue=r["rgb"].astype(np.float32).T
            k=((abs(x-extent)<.24)&(d>depth*.47)&(d<depth+.17)&(y>level-.26)&(y<level+.91)&
               (red>69.)&(red>blue+8.)&(abs(red-green)<42.)&(abs(blue-green)<32.))
            if (k.sum()<42 or (k&(abs(y-level)<.10)).sum()<9
                    or abs(np.median(x[k])-extent)>.10 or abs(np.median(y[k])-level)>.17
                    or np.ptp(np.percentile(d[k],[4,96]))<.51 or np.ptp(np.percentile(y[k],[4,96]))<.43):
                continue
            opposite.append(dict(camera=r["cam"],samples=int(k.sum()),width=round(float(np.median(x[k])),3),
                                 floor=round(float(np.median(y[k])),3)))
        if len(matches)+len(opposite)<3:
            continue
        # Require a second camera arc. Centre + neighbours from one triple only
        # provide two correlated stereo pairs, not three independent constraints.
        cameras={r["cam"]:r["eye"]for r in records if any(t["camera"]==r["cam"]for t in matches+opposite)}
        groups={int(k[-2:])//3 if k.startswith("revisit_")else k for k in cameras}
        if len(groups)<2:
            continue
        gap=max(np.linalg.norm(a-b0) for a in cameras.values() for b0 in cameras.values())
        if gap<3.:
            continue
        depth_here=np.median([r["end"] for r in matches])
        if abs(depth_here-depth)>.21 or not 2.35<extent<4.46:
            continue
        width=round(float(extent-.105),3)
        ends.append(dict(kind="end_deck",edge=i,x=round(float(coord(.105+.5*width)),3),width=width,
                     depth=round(float(.5*(depth+depth_here)),3),top=round(float(level),3),
                     measured_end=sign,checks=matches,floor_checks=opposite,gap_m=round(float(gap),3),
                     inferred=["outer_end","level_from_adjacent_slabs","post_spacing","rail_detail"]))
    return ends[0]if len(ends)==1 else None


def floor_boxes(b,i,records,grade):
    """Search the space below gaps in confirmed window rows for compact near-ground volumes.

    The windows merely seed the search. A range step above visible grade and a
    return to grade in front are required. Louvres and fan shapes are priors.
    """
    from itertools import combinations
    if grade is None or not balconies(b,i):
        return []
    wall=b["walls"][i]
    op=[g["opening"] for k in ("stereo_openings","repeated_openings") for g in wall.get(k,())
        if g["opening"]["kind"]=="window" and g["opening"]["width"]>1.27 and
        g["opening"]["bottom"]>grade+2.]
    proposals=[]
    for first,other in combinations(sorted(op,key=lambda o:o["x"]),2):
        cx=.5*(first["x"]+other["x"])
        if (abs(first["bottom"]-other["bottom"])>.28 or not 3.44<other["x"]-first["x"]<4.47
                or any(abs(f["x"]-cx)<f["width"]*.5+1. for f in balconies(b,i))):
            continue
        for sign in (-1,1):
            witnesses=[]
            for r in records:
                x=(r["x"]-cx)*sign
                y=r["y"]
                d=r["d"]
                ground=(abs(x)<1.55)&(d>1.27)&(d<2.32)&(abs(y-grade)<.46)
                if ground.sum()<33:
                    continue
                base=np.median(y[ground])
                if abs(base-grade)>.34 or np.ptp(np.percentile(y[ground],[22.,78.]))>.185:
                    continue
                mask=(x>.135)&(x<1.08)&(d>.34)&(d<1.19)&(y>base+.26)&(y<base+1.21)
                if mask.sum()<46:
                    continue
                q=y[mask]-base
                h=np.percentile(q,85)
                if not .6<h<1.18:
                    continue
                inside=mask&(y>base+h-.30)
                if inside.sum()<28:
                    continue
                t=np.percentile(x[inside],[5,50,95])
                outer=np.percentile(d[mask],90.)
                if not .26<t[1]<.88 or t[2]-t[0]<.385 or not .615<outer<1.19:
                    continue
                # Reject bark, planted beds and diffuse overhanging branches.
                c=r["rgb"][inside].astype(float)
                med=np.median(c,axis=0)
                if (np.ptp(med)>59 or 2*med[1]-med[0]-med[2]>14 or
                        np.median(abs(c-med).mean(axis=1))>27. or med.mean()<24.):
                    continue
                sky=mask|(abs(x-.56)<.34)&(d>.44)&(d<outer+.09)&(y>base+1.25)&(y<base+2.05)
                if (sky.sum()-mask.sum())>.56*mask.sum():
                    continue
                witnesses.append(dict(camera=r["cam"],cells=int(mask.sum()),ground=int(ground.sum()),
                    x=round(float(t[1]),3),width=round(float(t[2]-t[0]),3),
                    rise=round(float(h),3),grade=round(float(base),3),
                    face=round(float(outer),3),median=med.tolist()))
            if len(witnesses)<3:
                continue
            raw=np.array([[q[k]for k in ("x","grade","rise","width","face")]for q in witnesses])
            keep=(abs(raw-np.median(raw,0))<np.array([.20,.16,.20,.33,.27])).all(axis=1)
            cameras={q["camera"] for q,ok in zip(witnesses,keep) if ok}
            if len(cameras)<3 or len(cameras)<.52*len(witnesses):
                continue
            offset,local,h,width,outer=np.median(raw[keep],0)
            eyes=[r["eye"] for r in records if r["cam"]in cameras]
            gap=max(np.linalg.norm(a-c)for a,c in combinations(eyes,2))
            if gap<2. or h<.635:
                continue
            proposals.append(dict(kind="plant_box",edge=i,x=round(float(cx+sign*offset),3),
                depth=round(float(outer-.116),3),width=round(float(np.clip(width+.08,.57,.884)),3),
                setback=.116,grade=round(float(local),3),top=round(float(local+h),3),
                gap_m=round(float(gap),3),observations=[r for r in witnesses if r["camera"]in cameras],
                inferred=["equipment_type","grilles","fan","plinth","hidden_rear"]))
    return proposals

