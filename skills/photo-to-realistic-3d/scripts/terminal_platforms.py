"""Two adjacent deck levels behind a clipped row. Separate donor sizes from measured limits."""
from __future__ import annotations

import numpy as np
from stereo_envelope import frame
from terminal_returns import basis, local


def platforms(parent, upper, lower, samples):
    """Require a divider, the upper balustrade and a far return in two distinct stereo sets."""
    decks=[f for f in parent.get("stereo_structures",()) if f["edge"]==0 and f["kind"]=="balcony"]
    if (len(decks)<2 or np.ptp([f["depth"]for f in decks])>.29 or
            np.ptp([f["top"]for f in decks])>.18):
        return []
    a, u, n, _ = basis(parent)
    floor, reach = np.median([[r["top"],r["depth"]] for r in decks],axis=0)
    level = parent["height_m"]
    if not (1.65<reach<3.6 and level>floor+1.65):
        return []
    def ends(b):
        pos=(np.array(b["footprint_xz"])[:2]-a)@u
        return sorted(pos)
    start,cut = ends(upper)
    inner,end = ends(lower)
    high,split,low=[],[],[]
    for name, points in samples.items():
        X,D,Y,G = points.T
        D=-D
        def evidence(mask):
            return dict(camera=name,group=int(G[0]),points=int(mask.sum()))
        band = ((X>start)&(X<cut-.55)&(abs(D-reach)<.44)&(abs(Y-floor-.96)<.30))
        if band.sum()>=20:
            x0,x1 = np.percentile(X[band],[6,94])
            if x1-x0>1.0 and np.percentile(abs(Y[band]-floor-.96),75)<.21:
                high.append(dict(**evidence(band),rail=np.median(Y[band]),near=x0,depth=np.median(D[band])))
        across = ((abs(X-cut)<.40)&(D>.45*reach)&(D<reach+.57)&(Y>floor-.42)&(Y<level+.07))
        if (across.sum()>65 and np.ptp(np.percentile(D[across],[7,93]))>.97 and
                np.ptp(np.percentile(Y[across],[7,93]))>1.15):
            split.append(dict(**evidence(across),x=np.median(X[across]),end=np.percentile(D[across],97),
                              top=np.percentile(Y[across],98)))
        # A side rail or fascia must give both vertical and depth extent, not just
        # a table top. Select the best supported transverse strip per photograph.
        zone = ((D>1.2)&(D<reach+.4)&(Y>.48)&(Y<floor-.25)&(X>inner+1.55)&
                (X<min(end-.56,inner+5.8)))
        if zone.sum()<80:
            continue
        bins=np.arange(inner+1.5, min(inner+6.2,end), .22)
        if len(bins)<4:
            continue
        j=int(np.argmax(np.histogram(X[zone],bins)[0]))
        strip=zone&(abs(X-(bins[j]+.11))<.24)
        if (strip.sum()<60 or np.ptp(np.percentile(D[strip],[6,94]))<.71
                or np.ptp(np.percentile(Y[strip],[6,94]))<.80):
            continue
        x=np.median(X[strip])
        lip=zone&(abs(D-reach+.2)<.44)&(Y>1.7)&(X<x)&(X>x-2.5)
        if lip.sum()<34 or np.ptp(np.percentile(X[lip],[5,95]))<.85:
            continue
        low.append(dict(**evidence(strip),x=x,end=np.percentile(D[strip],95),top=np.percentile(Y[strip],96)))
    if (min(map(len,(high,split,low)))<2 or len({r["group"] for r in high+low})<2 or
            len({r["camera"] for r in high}&{q["camera"] for q in split})<2):
        return []
    def median(records,k,tol=.33):
        v=[row[k] for row in records]
        return float(np.median(v)) if np.ptp(v)<tol else float("nan")
    left = median(high,"near",.48)-.10
    divider = median(split,"x")
    depth = median(high,"depth")+.11
    top = median(split,"top")
    cap = median(split,"end")
    right = median(low,"x")
    rail = median(low,"top")
    extent = median(low,"end")
    if not (start+.01<left<start+.98 and 2.25<divider-left<5.4 and
            abs(divider-cut)<.26 and level-.57<top<level+.10 and reach-.08<cap<reach+.48 and
            abs(depth-reach)<.31 and abs(median(high,"rail")-floor-.96)<.18 and
            1.65<rail<floor-.33 and 2.39<right-divider<5.46 and 1.6<extent<reach+.32):
        return []
    def witnesses(records):
        return [{k:round(float(v),3) if isinstance(v,np.floating) else v for k,v in item.items()}
                for item in records]
    def place(b, x0, x1, height, reach):
        o,axis,normal,length=frame(b,0)
        center=float((a+u*(.5*(x0+x1))-o)@axis)
        return dict(kind="end_deck",edge=0,x=round(center,3),width=round(float(x1-x0),3),
                    depth=round(float(reach+(o-a)@n),3),top=round(float(height),3),
                    inferred=["post_spacing","rail_profile","boards","hidden_side"])
    first=place(upper,left,divider-.072,floor,.5*(depth+reach))
    origin,axis,_,_=frame(upper,0)
    first.update(terminal="upper",source=parent["id"],donors=[r["x"]for r in decks],
                 level_source="adjacent_decks",rail_samples=witnesses(high),
                 divider=dict(x=round(float((a+divider*u-origin)@axis),3),
                              top=round(top,3),depth=round(cap,3),samples=witnesses(split)))
    second=place(lower,divider+.079,right+.080,rail-.96,extent+.08)
    second.update(terminal="lower",source=parent["id"],level_source="inferred_from_handrail",
                  rail_samples=witnesses(low))
    return [first, second]


class TerminalPlatforms:
    def __init__(self,buildings):
        by_id={b["id"]:b for b in buildings}
        self.candidates=[]
        for hi in buildings:
            if hi.get("terminal_level")!="high":
                continue
            parent=by_id[hi["terminal_parent"]]
            lo=[b for b in buildings if b.get("terminal_parent")==parent["id"] and b["terminal_level"]=="low"]
            if len(lo)==1 and all(q["walls"][0]["role"]!="party_wall" and
                    q["walls"][0].get("opening_evidence")!="reviewed" for q in (hi,lo[0])):
                self.candidates.append((parent,hi,lo[0],{}))

    def visit(self,cam,depth):
        key=cam["cam_key"]
        if not key.startswith("revisit_"):
            return
        for parent,hi,lo,rows in self.candidates:
            data=local(parent,cam,depth,int(key.split("_")[-1])//3)
            if data is not None:
                mask=(data[:,1]<0.)&(data[:,2]<parent["height_m"]+.5)
                if mask.sum()>=40:
                    rows[key]=data[mask]

    def finish(self,buildings,results):
        from side_survey import acceptable
        for parent,hi,lo,rows in self.candidates:
            pair=platforms(parent,hi,lo,rows)
            if not pair or not all(acceptable(b,0,r,buildings)for b,r in zip((hi,lo),pair,strict=True)):
                continue
            for b,row in zip((hi,lo),pair,strict=True):
                results.setdefault(b["id"],[]).append(row)
