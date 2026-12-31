"""Promote measured upper windows where a later flight resolves the eave shadow."""
from __future__ import annotations

import numpy as np

from facade_scan import as_opening, conflicts, consensus, paired_panes
from stereo_envelope import frame


def sources(g):
    return {r["camera"] for r in g["witnesses"]}


def candidates(rows,length,height,grade):
    """Prefer a complete frame to one of its panes. Require distinct real pinholes."""
    adjacent=[pair for a in rows for b in rows if (pair:=paired_panes(a,b))]
    choices=[]
    for g in rows+adjacent:
        op=as_opening(g,length,height,grade)
        if not op or g["kind"]=="shutter":
            continue
        votes=sources(g)
        if len(votes)!=len(g["witnesses"]) or sum(k.startswith("revisit_") for k in votes)<2:
            continue
        x,y,w,h=g["box"]
        if g["kind"]=="door":
            # Confirm thresholds independently from panes above grade with a separate
            # threshold hypothesis and support for the same stiles.
            if not (.64<=w<=1.31 and abs(y-grade)<.51 and 1.78<op["height"]<2.55):
                continue
            supports=[q for q in rows if q["kind"]=="window" and
                      abs(q["box"][0]-x)<.13 and abs(q["box"][2]-w)<.21 and
                      abs(q["box"][1]-y)<.18 and len(sources(q)|votes)>=3 and
                      len(sources(q))>=3]
            if not supports:
                continue
        elif (len(votes)<3 or y-grade<2.50 or h<.735 or h>1.91 or not 1.03<=w<=3.40 or
              y+h<height-1.12 or g["confidence"]<.69):
            continue
        quality=g["confidence"]+.034*min(5,w*h)+.010*min(6,len(votes))
        if "panes" in g and w>1.21 and h>.70:
            quality+=.078
        choices.append((quality,dict(opening=op,**g)))
    choices.sort(key=lambda t:-t[0])
    return [g for _,g in choices]


def resolve(b,i,previous,details,rows,grade):
    from facade_geometry import wall_openings
    from photo3d_geometry import count_window_rows
    w=b["walls"][i]
    length=frame(b,i)[3]
    height=b["height_m"]
    partial=[item["opening"]for item in details]
    known=[q for q in previous if q not in partial]
    kept=[]
    for g in candidates(rows,length,height,grade):
        op=g["opening"]
        if (any(conflicts(op,v) for v in known) or any(conflicts(op,t["opening"]) for t in kept)):
            continue
        old=[q for q in partial if conflicts(op,q)]
        if old:
            if len(old)>1 or op["kind"]!="window":
                continue
            q=old[0]
            if (abs(op["x"]-q["x"])>.37 or abs(q["bottom"]-op["bottom"])>.31 or
                    not .77<op["width"]/q["width"]<1.37 or op["height"]<q["height"]+.12):
                continue
        if op["kind"]=="door" and (not w.get("service_layout") or grade>.23):
            continue
        kept.append(dict(g,retired=old))
    if not kept:
        return []
    trial=[op for op in previous if not any(op in g["retired"]for g in kept)]+[g["opening"]for g in kept]
    walls=list(b["walls"])
    walls[i]=dict(w,apertures=trial)
    test=dict(b,walls=walls)
    try:
        spans=[(op.bottom,op.bottom+op.height) for j in range(4)for op in wall_openings(test,j,frame(b,j)[3],height)
               if op.kind=="window"]
    except ValueError:
        return []
    return kept if count_window_rows(spans)<=b["stories"] else []


def upright_divisions(op,patches):
    from facade_scan import PAD,PPM
    from itertools import combinations
    y0=round((op["bottom"]+.10)*PPM)+PAD
    y1=round((op["bottom"]+op["height"]-.10)*PPM)+PAD
    x0=round((op["x"]-op["width"]*.5)*PPM)+PAD
    x1=round((op["x"]+op["width"]*.5)*PPM)+PAD
    n=x1-x0
    if n<27 or y1-y0<10:
        return None
    track={}
    for p in patches:
        if p.facing<.51 or p.quality<8. or p.valid[y0:y1,x0:x1].mean()<.32:
            continue
        area=p.gray[y0:y1,x0:x1].astype(float)
        col=np.median(area,axis=0)
        for divisions in (3,2):
            if n/divisions<.48*PPM:
                continue
            signal=[]
            for k in range(1,divisions):
                center=round(n*k/divisions)
                margin=round(.052*n)
                j=center-margin+int(np.argmax(col[center-margin:center+margin+1]))
                flank=max(4,round(.29*n/divisions))
                delta=area[:,j]-.5*(area[:,j-flank]+area[:,j+flank])
                if np.median(delta)<18. or np.mean(delta>10.)<.52:
                    break
                signal.append(round(j/n,4))
            if len(signal)==divisions-1:
                track.setdefault(divisions,[]).append(dict(camera=p.camera,cuts=signal))
                break
    for count in (3,2):
        marked=track.get(count,[])
        if len(marked)<2:
            continue
        eyes=[p.eye for p in patches if any(r["camera"]==p.camera for r in marked)]
        gap=max(np.linalg.norm(a-c)for a,c in combinations(eyes,2))
        if gap>=.65:
            return dict(panes=count,measurements=marked)
    return None


def transoms(op,patches):
    """Crossbars supported by bright lines in the interior of the frame."""
    from facade_scan import PAD,PPM
    from scipy.signal import find_peaks
    from itertools import combinations
    if op["kind"]!="window" or op["height"]<1.12:
        return []
    half=.42*op["width"]
    lo=round((op["x"]-half)*PPM)+PAD
    hi=round((op["x"]+half)*PPM)+PAD
    y0=round(op["bottom"]*PPM)+PAD
    y1=round((op["bottom"]+op["height"])*PPM)+PAD
    points=[]
    usable=0
    for p in patches:
        if p.facing<.51 or p.quality<8. or p.valid[y0:y1,lo:hi].mean()<.35:
            continue
        usable+=1
        profile=np.median(p.gray[y0:y1,lo:hi].astype(float),axis=1)
        peaks=find_peaks(profile,prominence=17.,distance=.23*PPM)[0]
        for k in peaks:
            if 5<=k<len(profile)-5:
                points.append((p.camera,p.eye,float(k)/PPM))
    result=[]
    for _,_,pos in sorted(points,key=lambda p:p[2]):
        if any(abs(r["level"]-pos)<.18 for r in result):
            continue
        group=[q for q in points if abs(q[2]-pos)<=.081]
        if len(group)<max(3, .54*usable) or max(np.linalg.norm(a[1]-c[1])for a,c in combinations(group,2))<.65:
            continue
        result.append(dict(level=round(float(np.median([p[2]for p in group])),3),
                           views=sorted(p[0]for p in group)))
    return result


def glazing(found,patches):
    for group in found:
        op=group["opening"]
        if op["kind"]=="window":
            group["uprights"]=upright_divisions(op,patches)
            group["transoms"]=transoms(op,patches)
        # Keep only a coarse tint. Never copy a room, a reflection, furniture
        # or the view through a window from the source frame.
        rgb=np.median([r["rgb"] for r in group["witnesses"]],axis=0)
        group["glazing_class"]="Loft" if rgb.mean()<69. else ("Smoke" if rgb.mean()<132. else "Mist")
        group["tint_statistic"]=rgb.round(1).tolist()
    return found


def scan(b,i,patches,plane):
    w=b["walls"][i]
    if (b.get("terminal_level")=="low" and i==(b["terminal_near"]+2)%4 and
            w.get("role")!="party_wall" and w.get("opening_evidence")!="reviewed" and
            w.get("finish_source")!="reviewed" and not w.get("stereo_openings") and
            not w.get("registered_openings") and not w.get("belt_course")):
        # The terminal wall was measured only in the secondary stereo sets.
        # Require a full upper light with corroboration from three cameras.
        # The ground datum is for rejection only, never for snapping an opening.
        length=frame(b,i)[3]
        rows=consensus(patches,0.,length,b["height_m"])
        options=[r for r in rows if r["kind"]=="window"]
        found=resolve(b,i,[],[],options,0.)
        return glazing(found,patches)
    if (b.get("stories",1)<2 or len(b["walls"])!=4 or w.get("role")=="party_wall"
            or not w.get("stereo_openings") or w.get("registered_openings") or w.get("belt_course")
            or w.get("opening_evidence")=="reviewed" or w.get("finish_source")=="reviewed"
            or plane.get("grade") is None or plane.get("cells",0)<17 or plane.get("support",0.)<.21
            or sum(p.camera.startswith("revisit_") for p in patches)<2):
        return []
    previous=list(w.get("apertures",()))
    for q in w.get("revisit_openings",()):
        if previous.count(q["opening"])!=1:
            raise ValueError("Missing or duplicate revised opening")
        previous.remove(q["opening"])
        if any(item in previous for item in q["retired"]):
            raise ValueError("Revised sill kept twice")
        previous.extend(q["retired"])
    length=frame(b,i)[3]
    groups=consensus(patches,plane["grade"],length,b["height_m"])
    return glazing(resolve(b,i,previous,w.get("partial_openings",()),groups,plane["grade"]),patches)


def refine(buildings,layout,fields,*,verify=False):
    """Additional evidence cannot overwrite a reviewed or primary measured opening."""
    summary=[]
    for b in buildings:
        bid=b["id"]
        planes=layout.get(bid,{}).get("planes",{})
        for i,w in enumerate(b["walls"]):
            plane=planes.get(str(i),{})
            patches=fields.get((bid,i),[])
            found=scan(b,i,patches,plane)
            if b.get("terminal_level")=="low" and i==(b["terminal_near"]+2)%4:
                plane={"grade":0.}
                if verify and w.get("apertures",[])!=[q["opening"] for q in found]:
                    raise ValueError("Unmeasured window on the new end wall")
            if verify and w.get("revisit_openings",[])!=found:
                raise ValueError("The revisit cannot reproduce the recovered opening")
            if not found:
                continue
            if not verify:
                w["revisit_openings"]=found
            for group in found:
                op=group["opening"]
                new=dict(kind=op["kind"],x=op["x"],evidence="revisit_frame",cameras=sorted(sources(group)))
                if verify:
                    from facade_checks import verify_witnesses
                    verify_witnesses(group,{p.camera:p for p in patches},plane["grade"],frame(b,i)[3],b["height_m"])
                    if new not in w["opening_evidence"] or any(q["opening"]==op for q in w.get("stereo_openings",())):
                        raise ValueError("Unattributed or double-counted revisit opening")
                else:
                    for prior in group["retired"]:
                        w["apertures"].remove(prior)
                        w["opening_evidence"]=[e for e in w["opening_evidence"] if not
                            (e.get("evidence")=="partial_sill" and e["x"]==prior["x"])]
                    w["apertures"].append(op)
                    w.setdefault("opening_evidence",[]).append(new)
                summary.append(dict(building=bid,edge=i,opening=op,cameras=new["cameras"],
                    previous_sill=bool(group["retired"]),jamb_depth="inferred",
                    lower_edge="snapped_to_grade" if op["kind"]=="door" else "measured_frame"))
    return summary
