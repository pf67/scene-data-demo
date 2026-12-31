"""Calibrated observations of protrusions in front of the wall plane."""
from __future__ import annotations

import numpy as np

from projection import project
from secondary_landings import balconies,terminal,floor_boxes
from stereo_envelope import frame


def backproject(camera,rgb,depth,b,i,span=7.):
    """Clip in screen space first, then in the local frame (along, up, outward)."""
    if camera.get("holdout") or camera.get("provenance","photo")!="photo":
        return None
    a,u,n,length=frame(b,i)
    r=np.asarray(camera["r_cw"]);t=np.asarray(camera["t_cw"])
    eye=-r.T@t
    if (eye[::2]-a)@n<.5:
        return None
    corners=[]
    for xx in (-1.4,length+1.4):
        for out in (-.50,span+.36):
            x,z=a+xx*u+out*n
            corners.extend([[x,-.65,z],[x,b["height_m"]+1.86,z]])
    uv,z=project(np.asarray(corners),camera)
    if z.min()<.50:
        return None
    x0,y0=np.maximum(0,np.floor(uv.min(0))).astype(int)
    x1,y1=np.minimum(depth.shape[::-1],np.ceil(uv.max(0))).astype(int)
    if x1-x0<8 or y1-y0<8:
        return None
    y,x=np.nonzero(depth[y0:y1,x0:x1]>0)
    x+=x0;y+=y0
    z=depth[y,x]
    xyz=(np.column_stack(((x-camera["cx"])*z/camera["fx"],(y-camera["cy"])*z/camera["fy"],z))-t)@r
    along,out=((xyz[:,::2]-a)@np.stack((u,n)).T).T
    keep=((along>=-1.20)&(along<length+1.20)&(out>-.3)&(out<span)&
          (xyz[:,1]>-.55)&(xyz[:,1]<b["height_m"]+1.75))
    if keep.sum()<50:
        return None
    return dict(cam=camera["cam_key"],eye=eye,x=along[keep],d=out[keep],y=xyz[keep,1],
                rgb=rgb[y[keep],x[keep]])


def bounds(b,i):
    items=[f for f in b.get("stereo_structures",[])if f["edge"]==i]
    entries=[f for f in items if f["kind"]=="stairs"]
    bays=[f for f in items if f["kind"]=="annex"]
    if len(entries)!=1 or len(bays)<2 or not b["walls"][i].get("service_layout"):
        return None
    door=entries[0]
    length=frame(b,i)[3]
    flip=door["x"]<length*.5
    def coord(x):
        return length-x if flip else x
    start=min(coord(f["x"])-f["width"]*.5 for f in bays)
    right=coord(door["x"])-.5*door["width"]
    if (not 3.9<start<8. or right-start<10. or not 2.5<door["top"]<4.8
            or min(f["setback"] for f in bays)<1.88 or
            any(coord(f["x"])+.5*f["width"]>right-.2 for f in bays)):
        return None
    return flip,start,right,door["top"],length


def stair_line(r,bounds_):
    from scipy.stats import theilslopes
    flip,start,right,top,length=bounds_
    d,y,color=r["d"],r["y"],r["rgb"].mean(axis=1)
    x=length-r["x"] if flip else r["x"]
    foot=(x>.35)&(x<start-1.7)&(d>2.05)&(d<4.)&(y<top-1.)
    if foot.sum()<24:
        return None
    grade=float(np.percentile(y[foot],30.))
    if not .05<grade<top-1.18:
        return None
    possible=(d>.36)&(d<1.18)&(color<51.)&(y>grade+.06)&(y<top+.18)
    rows=[]
    for left in np.arange(.75,start-.84,.34):
        mask=possible&(x>=left)&(x<left+.34)
        if mask.sum()>=6:
            rows.append([np.median(x[mask]),np.percentile(y[mask],53.)])
    if len(rows)<7:
        return None
    v=np.array(rows)
    slope,bias,*_=theilslopes(v[:,1],v[:,0],method="joint")
    if not .42<slope<.86:
        return None
    ok=abs(v[:,1]-v[:,0]*slope-bias)<.205
    toe=(grade-bias)/slope
    crest=(top-bias)/slope
    if (ok.sum()<7 or np.ptp(v[ok,0])<2.25 or not .37<toe<1.85
            or not start-1.68<crest<start-.39):
        return None
    band=(d>.3)&(d<2.0)&(x>start+1.)&(x<right-.48)&(abs(y-top)<.43)&(color<46.)
    if band.sum()<76:
        return None
    left,rightmost=np.percentile(x[band],[3.,97.])
    if rightmost-left<.69*(right-start):
        return None
    end=(d>1.25)&(d<2.36)&(x>right-.40*(right-start))&(x<right-.6)&(y>grade+.63)&(y<top-.19)
    if end.sum()<48 or np.ptp(np.percentile(y[end],[5,95]))<.52:
        return None
    depth=np.median(d[end])
    if not 1.4<depth<2.18 or np.percentile(abs(d[end]-depth),63.)>.25:
        return None
    return dict(camera=r["cam"],grade=round(grade,3),crest=round(float(crest),3),
        toe=round(float(toe),3),slope=round(float(slope),4),slope_cells=int(ok.sum()),
        canopy=[round(float(q),3)for q in (left,rightmost,np.median(y[band]),depth)],
        cap_cells=int(band.sum()),front_cells=int(end.sum()))


def dark_access(p,low,high,top):
    """Recover a persistent upright dark opening directly above the landing."""
    from facade_scan import PAD,PPM
    from scipy.signal import find_peaks,peak_widths
    bottom=PAD+round((top+.50)*PPM)
    upper=PAD+round((top+1.21)*PPM)
    if upper>p.gray.shape[0]-PAD:
        return None
    start=max(0,PAD+round((low-1.15)*PPM))
    stop=PAD+round((high+1.15)*PPM)
    curve=np.median(p.gray[bottom:upper,start:stop],axis=0)
    peaks=find_peaks(-curve,distance=.60*PPM,prominence=17.)[0]
    widths=peak_widths(-curve,peaks,rel_height=.55)[0]
    votes=[]
    for k,w in zip(peaks,widths):
        pos=(k+start-PAD)/PPM
        if low<pos<high and .35*PPM<w<1.35*PPM and curve[k]<88.:
            sample=np.s_[bottom:upper,int(start+k-w*.41):int(start+k+w*.41)]
            if p.valid[sample].mean()>.48 and np.mean(p.blocked[sample])<.31:
                votes.append(dict(camera=p.camera,x=round(float(pos),3),pixels=round(float(w),1)))
    return votes[0] if len(votes)==1 else None


def strip_votes(p,begin,end,z0,z1):
    from scipy.signal import find_peaks
    from facade_scan import PAD,PPM
    x0=PAD+round(begin*PPM);x1=PAD+round(end*PPM)
    y0=PAD+round(z0*PPM);y1=PAD+round(z1*PPM)
    candidates=[]
    for y in range(y0,y1):
        profile=p.gray[y-2:y+3].mean(0)
        idx,data=find_peaks(-profile,prominence=15.,distance=round(.46*PPM))
        ids=idx[(idx>x0)&(idx<x1)]
        valid=ids[profile[ids]<np.percentile(profile[x0:x1],80)-16]
        if len(valid)<8:continue
        # Thin upper band, contrast at the sill, no full height doors.
        peaks=[k for k in valid if
                  p.gray[y-12:y-6,k-2:k+3].mean()>profile[k]+12. and
                  p.valid[y-8:y+1,k-2:k+3].mean()>.34]
        if len(peaks)<8:continue
        candidates.append((len(peaks),float(np.mean(profile[x0:x1])-np.mean(profile[peaks])),y,[(int(k)-PAD)/PPM for k in peaks]))
    return max(candidates)if candidates else None


def high_lights(patches,begin,end,top,wall_height):
    """Find a band of actual small panes. Estimate the casing where unrecoverable."""
    from itertools import combinations
    from facade_scan import PAD,PPM
    votes=[]
    for p in sorted(patches,key=lambda p:p.camera):
        if p.quality<4. or p.facing<.36:
            continue
        result=strip_votes(p,begin,end,top+.64,min(top+1.64,wall_height-.29))
        if result is None:
            continue
        _,_,y,x=result
        cols=np.int32(np.rint(np.asarray(x)*PPM)+PAD)
        src=np.unique(np.rint(p.uv[y-6:y+5,cols]).astype(int).reshape(-1,2),axis=0)
        if len(src)<40:
            continue
        votes.append((p.camera,p.eye,y,x,len(src)))
    best=[]
    for first,other in combinations(votes,2):
        if abs(first[2]-other[2])>3 or np.linalg.norm(first[1]-other[1])<1.25:
            continue
        a,c=sorted((first,other),key=lambda q:-len(q[3]))
        if len(a[3])%3 or len(a[3])<9 or len(c[3])<len(a[3])-1:
            continue
        dark=np.asarray(a[3]).reshape(-1,3)
        spacing=np.diff(dark.mean(1))
        if (np.ptp(spacing)>.25 or spacing.min()<2.14 or spacing.max()>3.34 or
                np.diff(dark,axis=1).min()<.51 or np.diff(dark,axis=1).max()>1.11):
            continue
        groups=[]
        for trio in dark:
            ticks=[]
            for k in trio:
                near=[t for t in c[3] if abs(t-k)<.23]
                if len(near)==1:
                    ticks.append(.5*(k+near[0]))
                else:
                    ticks.append(None)
            hits=sum(t is not None for t in ticks)
            if hits<2:
                break
            center=np.median([t-.29*(j-1)*np.median(spacing) for j,t in enumerate(ticks)if t is not None])
            y=(.5*(a[2]+c[2])-PAD)/PPM
            op=dict(kind="window",bottom=round(float(y-.194),3),x=round(float(center),3),
                    width=round(float(np.median(spacing)*.81),3),height=.388,depth=.145)
            groups.append(dict(opening=op,matched=hits,divisions=3))
        if len(groups)!=len(dark) or sum(g["matched"] for g in groups)<len(a[3])-1:
            continue
        evidence=[dict(camera=cam,row=v,centers=[round(q,3)for q in ll],source_pixels=n)
                  for cam,_,v,ll,n in (a,c)]
        best.append(dict(groups=groups,witnesses=evidence,assumed=["reveal","sill","frame_width"]))
    return max(best,key=lambda k:sum(r["matched"] for r in k["groups"]))if best else None


def service(b,i,observers,patches):
    from itertools import combinations
    from facade_scan import conflicts,PPM
    param=bounds(b,i)
    if not param:
        return None
    flip,start,right,top,length=param
    fits=[q for r in observers if (q:=stair_line(r,param))]
    if len({v["camera"]for v in fits})<3:
        return None
    eyes={r["cam"]:r["eye"]for r in observers}
    gap=max(np.linalg.norm(eyes[r["camera"]]-eyes[t["camera"]])for r,t in combinations(fits,2))
    vals=np.array([[q["toe"],q["crest"],q["grade"],q["canopy"][2],q["canopy"][3]]for q in fits])
    if gap<1.25 or np.max(np.ptp(vals,axis=0)/[.53,.50,.22,.19,.23])>1.:
        return None
    toe,crest,grade,lid,depth=np.median(vals,axis=0)
    def translate(x):
        return round(float(length-x if flip else x),3)
    center=translate((start+crest)*.5)
    doors=[q for p in patches if (q:=dark_access(p,center-.62,center+.68,top))]
    if len({v["camera"]for v in doors})<2 or np.ptp([v["x"]for v in doors])>.36:
        return None
    # Carry the opposite entry's head height when the eaves hide the new lintel.
    existing=b["walls"][i]["service_layout"]["landing_access"]
    if len(existing)!=1 or abs(existing[0]["bottom"]-top)>.12:
        return None
    # A three-image sweep must not outweigh an independent sweep just because
    # all its neighbours captured the same jamb.
    by_sweep={}
    for view in doors:
        key=view["camera"]
        sweep=int(key.split("_")[1])//3 if key.startswith("revisit_") else key
        by_sweep.setdefault(sweep,[]).append(view["x"])
    if len(by_sweep)<2:
        return None
    jamb=float(np.median([np.median(xs) for xs in by_sweep.values()]))
    landing_center=length-jamb if flip else jamb
    if not crest+.1<landing_center<start+.15:
        return None
    width=np.median([v["pixels"]for v in doors])/PPM+.19
    access=dict(existing[0],x=round(jamb,3),width=round(float(np.clip(width,.82,1.15)),3))
    # Keep the last tread out of the door swing, within the measured break's uncertainty.
    join=min(crest,landing_center-access["width"]*.5-.105)
    if crest-join>.38:
        return None
    crest=join
    left=max(float(start),landing_center+access["width"]*.5+.14)
    if not .8<left-crest<2.0:
        return None
    lo,hi=sorted((translate(left+1.1),translate(right-1.0)))
    strip=high_lights(patches,lo,hi,top,b["height_m"])
    openings=[access]+([g["opening"]for g in strip["groups"]]if strip else [])
    wall=b["walls"][i]
    if any(conflicts(o,other) for o in openings for other in wall["apertures"] if o not in openings):
        return None
    if (top-grade<1.2 or not 1.2<depth<min(t["setback"]for t in b["stereo_structures"]
            if t["kind"]=="annex" and t["edge"]==i)-.08):
        return None
    steps=int(np.ceil((top-grade)/.18))
    if not .21<(crest-toe)/(steps-1)<.375:
        return None
    return dict(kind="service_return",edge=i,x=translate((left+right)*.5),width=round(float(right-left),3),
        depth=round(float(depth),3),grade=round(float(grade),3),entrance=access,landing=top,
        stair_x=translate(toe),crest=translate(crest),steps=steps,top=round(float(lid),3),direction=-1 if flip else 1,
        measurements=fits,door_views=doors,upper_groups=strip,gap_m=round(float(gap),3),
        inferred=["landing_width","top_tread","rail_profile","door_head","step_count","covered_ends","inside"])


def divider(b,i,observers,buildings):
    """A bright, full-height return inside the surveyed gap between dissimilar decks."""
    from itertools import combinations
    ledge=b["walls"][i].get("porch")
    if not ledge:
        return None
    sign=-ledge["stair_side"]
    a,u,n,length=frame(b,i)
    corner=length if sign>0 else 0.
    mates=[]
    for other in buildings:
        if other is b:
            continue
        for item in other.get("stereo_structures",[]):
            if item["kind"]!="balcony" or item["top"]<ledge["top"]+.75:
                continue
            point,axis,normal,_=frame(other,item["edge"])
            if n@normal<.98:
                continue
            for end in (-1,1):
                p=point+axis*(item["x"]+end*.5*item["width"])
                gap=sign*((p-a)@u-corner)
                if .36<gap<1.30 and abs((p-a)@n)<.35:
                    mates.append((other,item,gap))
    if len(mates)!=1:
        return None
    other,deck,gap=mates[0]
    samples=[]
    eyes={}
    for r in observers:
        x=(r["x"]-corner)*sign
        y,d=r["y"],r["d"]
        paint=(r["rgb"].min(axis=1)>149.)&(np.ptp(r["rgb"],axis=1)<61.)
        use=(paint&(x>.04)&(x<gap-.10)&(y>ledge["top"]-.17)&
             (y<other["height_m"])&(d>.38)&(d<deck["depth"]+.78))
        if use.sum()<48 or (use&(d>deck["depth"]-.25)&(y>deck["top"]+.87)).sum()<12:
            continue
        lo,hi=np.percentile(y[use],[7.,95.])
        dn,up=np.percentile(d[use],[8.,89.])
        if hi-lo<2.50 or up-dn<1.1 or lo>ledge["top"]+.8 or hi<deck["top"]+1.15:
            continue
        center=np.median(x[use])
        if not .12<center<gap-.08:
            continue
        samples.append(dict(camera=r["cam"],cells=int(use.sum()),offset=round(float(center),3),
            outer=round(float(up),3),top=round(float(hi),3),span_m=round(float(up-dn),3),
            height_m=round(float(hi-lo),3),rgb=np.median(r["rgb"][use],axis=0).tolist()))
        eyes[r["cam"]]=r["eye"]
    if len(eyes)<4 or len({k.startswith("revisit_")for k in eyes})<2:
        return None
    baseline=max(np.linalg.norm(a-c)for a,c in combinations(eyes.values(),2))
    if baseline<2.:
        return None
    mid,depth,top=np.median([[q[k]for k in ("offset","outer","top")]for q in samples],axis=0)
    if not deck["depth"]-.02<depth<deck["depth"]+.67 or top>other["height_m"]+.08:
        return None
    return dict(kind="party_screen",edge=i,x=round(float(corner+sign*mid),3),
                width=round(float(min(.24,gap*.36)),3),depth=round(float(depth),3),
                top=round(float(top),3),gap=round(float(gap),3),neighbor=other["id"],
                direction=sign,low=ledge["top"],high=deck["top"],corner=round(length,3) if sign>0 else 0.,
                votes=samples,gap_m=round(float(baseline),3),
                inferred=["thickness","coping","below_deck","flashing"])


def apertures(obj):
    if obj["kind"]!="service_return":
        return []
    lights=obj.get("upper_groups")
    return [obj["entrance"]]+([q["opening"] for q in lights["groups"]] if lights else [])


def acceptable(b,i,obj,buildings):
    from shapely.geometry import Polygon
    from stereo_structures import project_area
    from facade_geometry import wall_openings
    from photo3d_geometry import count_window_rows
    area=project_area(b,obj)
    if (not area.is_valid or area.area<.25 or
            any(area.distance(Polygon(o.get("roof_xz",o["footprint_xz"])))<.10 for o in buildings if o is not b)):
        return False
    for f in b.get("stereo_structures",[]):
        if f["kind"] in ("annex","stairs","balcony","porch") and area.intersection(project_area(b,f)).area>.012:
            return False
    ops=apertures(obj)
    if not ops:
        return True
    walls=list(b["walls"])
    wall=walls[i]
    if wall.get("opening_evidence")=="reviewed" or wall.get("registered_openings"):
        return False
    walls[i]=dict(wall,apertures=[q for q in wall.get("apertures",[]) if q not in ops]+ops)
    try:
        spans=[(h.bottom,h.bottom+h.height) for j in range(4)
               for h in wall_openings(dict(b,walls=walls),j,frame(b,j)[3],b["height_m"]) if h.kind=="window"]
    except ValueError:
        return False
    return count_window_rows(spans)<=b["stories"]


class SideSurvey:
    def __init__(self,buildings,survey,layout,*,profiles=False,connections=False):
        from wing_steps import Returns
        self.buildings=buildings
        self.layout=layout
        self.returns=Returns(buildings) if profiles and survey.get("revisits") else None
        self.connections=connections and self.returns is not None
        self.sections={}
        self.samples={}
        self.timber=[]
        self.plans=[]
        from terminal_platforms import TerminalPlatforms
        self.terminal=TerminalPlatforms(buildings)
        from garage_frames import GarageSurvey
        self.garages=GarageSurvey(buildings)
        if not survey.get("revisits"):
            return
        for b in buildings:
            if len(b["footprint_xz"])!=4:
                continue
            for i,w in enumerate(b["walls"]):
                if w["role"]=="party_wall" or w.get("opening_evidence")=="reviewed":
                    continue
                if bounds(b,i) or w.get("porch") or balconies(b,i):
                    self.plans.append((b,i,[]))

    def visit(self,cam,rgb,depth):
        self.garages.visit(cam,rgb,depth)
        self.terminal.visit(cam,depth)
        if self.returns is not None:
            self.returns.visit(cam,depth)
        for b,i,records in self.plans:
            obs=backproject(cam,rgb,depth,b,i)
            if obs:
                records.append(obs)
            if self.connections:
                key=b["id"],i
                porch=b["walls"][i].get("porch")
                if porch:
                    from wing_steps import wing_points
                    link=wing_points(cam,depth,b,i,-porch["stair_side"],1.)
                    if link:
                        self.sections.setdefault(key,[]).append(link)
                elif obs and balconies(b,i):
                    from yard_cover import observations
                    span=backproject(cam,rgb,depth,b,i,span=10.5)
                    grade=self.layout.get(b["id"],{}).get("planes",{}).get(str(i),{}).get("grade")
                    if span:
                        self.samples.setdefault(key,[]).extend(observations(span,frame(b,i)[3],grade))

    def finish(self,fields):
        from ground_border import measure
        from stereo_structures import project_area
        results={}
        self.timber=[]
        for b,i,records in self.plans:
            key=b["id"],i
            options=[]
            if self.connections:
                from rail_finish import measure as boards
                for ledge in b.get("stereo_structures",()):
                    if ledge["edge"]==i:
                        metrics=boards(b,i,ledge,records)
                        if metrics:
                            self.timber.append(metrics)
            if b["walls"][i].get("porch"):
                screen=divider(b,i,records,self.buildings)
                if self.connections and screen:
                    from roof_junctions import joint
                    landing=joint(b,screen,self.buildings,self.sections.get(key,()))
                    if landing:
                        screen["roof_joint"]=landing
                options.append(screen)
            elif bounds(b,i):
                options.append(service(b,i,records,fields.get(key,[])))
            else:
                options.append(terminal(b,i,records))
            grade=self.layout.get(b["id"],{}).get("planes",{}).get(str(i),{}).get("grade")
            if b["walls"][i].get("porch") or balconies(b,i):
                line=measure(b,i,records,grade)
                if line:
                    if self.returns is not None and balconies(b,i) and not line["use_terrace_grade"]:
                        from yard_profiles import yard_profile
                        profile=yard_profile(records,line,frame(b,i)[-1])
                        if profile:
                            line["profile"]=profile
                            if self.connections:
                                from yard_cover import consensus
                                eyes={r["cam"]:r["eye"] for r in records}
                                cover=consensus(eyes,self.samples.get(key,()),profile)
                                if cover:
                                    line["cover"]=cover
                            if not any(f["kind"]=="lower_landing" for f in results.get(b["id"],[])):
                                options.append(self.returns.detect(b,i,records,fields.get(key,()),profile))
                    results.setdefault(b["id"],[]).append(line)
                    for item in floor_boxes(b,i,records,grade):
                        # Do not put inferred equipment where a supporting apron
                        # was not actually observed on both sides.
                        x0=line["first"]
                        x1=x0+(len(line["distances"])-1)*line["step"]
                        if x0+3.7<item["x"]<x1-2.1 and not line["use_terrace_grade"]:
                            options.append(item)
            for obj in options:
                if not obj or not acceptable(b,i,obj,self.buildings):
                    continue
                area=project_area(b,obj)
                if any(area.distance(project_area(b,f))<.045
                        for f in results.get(b["id"],[])if f["kind"]!="ground_border"):
                    continue
                results.setdefault(b["id"],[]).append(obj)
        self.terminal.finish(self.buildings,results)
        return results


def register(buildings,detected):
    for b in buildings:
        rows=detected.get(b["id"])
        if not rows:
            continue
        b["revisit_structures"]=rows
        for obj in rows:
            w=b["walls"][obj["edge"]]
            for op in apertures(obj):
                w.setdefault("apertures",[]).append(op)
                w.setdefault("opening_evidence",[]).append(dict(kind=op["kind"],x=op["x"],
                    evidence="partial_revisit",source=obj["kind"]))


def check(buildings,detected):
    stored={b["id"]:b["revisit_structures"]for b in buildings if b.get("revisit_structures")}
    if stored!=detected:
        raise ValueError("Revisited side structures do not match the survey")
    for b in buildings:
        for f in stored.get(b["id"],()):
            w=b["walls"][f["edge"]]
            for op in apertures(f):
                if (w.get("apertures",[]).count(op)!=1 or
                        any(g["opening"]==op for g in w.get("stereo_openings",()))):
                    raise ValueError("Missing or double-counted secondary opening")

