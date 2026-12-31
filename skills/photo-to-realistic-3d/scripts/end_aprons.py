"""Check continuous two-finish walls and the lawn between adjacent measured ends."""
from __future__ import annotations
import numpy as np

from facade_scan import PAD, PPM
from stereo_envelope import frame


def plinth(p,grade,height,length):
    if p.facing<.47 or p.quality<6. or height-grade<2.53:
        return
    lo=PAD+round(.13*length*PPM)
    hi=PAD+round(.87*length*PPM)
    base=PAD+round(grade*PPM)
    head=PAD+round((height-.83)*PPM)
    if hi-lo<80 or head-base<46:
        return
    # A clear, low-contrast band spanning the side of a garage is stronger
    # evidence than a generic equal spacing of windows. Exclude the eave.
    tone=p.gray[base:head,lo:hi].astype(float)
    clean=(p.valid&~p.blocked)[base:head,lo:hi]
    reach=.85*len(tone)
    ceiling=tone[round(reach)-11:round(reach)+5]
    mask=clean[round(reach)-11:round(reach)+5]
    if ceiling.size<900 or mask.mean()<.72 or np.mean(mask.mean(0)>.50)<.79:
        return
    if (np.std(np.median(ceiling,axis=0))>6.2 or
            max(np.ptp(np.percentile(row,[5,95])) for row in ceiling)>23.):
        return
    a,b=round(.65*PPM),min(round(1.56*PPM),round(reach)-11)
    if b-a<8:
        return
    # Look for a repeated horizontal cap, with relief below and a smooth upper finish.
    upper=np.median(tone,axis=1)
    candidates=[(np.median(upper[k+3:k+9])-np.median(upper[k-3:k]),k)for k in range(a,b)]
    change,k=max(candidates)
    if change<12. or change>.64*np.median(ceiling):
        return
    low=tone[k-10:k-2]
    texture=np.median(abs(np.diff(low,axis=1)))
    if texture<1. or clean[k-10:k-2].mean()<.45:
        return
    return dict(camera=p.camera,level=round((base+k-PAD)/PPM,3),clear=round(float(mask.mean()),3),
                step=round(float(change),2),texture=round(float(texture),2))


def continuous(b,i,patches,plane):
    w=b["walls"][i]
    # A continuous band alone is not evidence of a blind side. Require an
    # adjacent bank of measured garage bays and a separately triangulated wall.
    if (b["stories"]!=1 or len(b["walls"])!=4 or w.get("apertures") or w.get("opening_evidence")
            or w.get("registered_openings") or w.get("finish_source")=="reviewed"
            or w.get("belt_course") or w.get("role")=="party_wall"
            or not any(len(b["walls"][j].get("sectional_centers",[]))>=2 for j in ((i+1)%4,(i-1)%4))
            or plane.get("grade") is None or plane["cells"]<25 or plane["support"]<.39):
        return
    length=frame(b,i)[3]
    seen={}
    eyes={}
    for p in patches:
        hit=plinth(p,plane["grade"],b["height_m"],length)
        if hit:
            seen[p.camera]=hit
            eyes[p.camera]=p.eye
    if len(seen)<4:
        return
    level=float(np.median([v["level"] for v in seen.values()]))
    votes=[v for v in seen.values() if abs(v["level"]-level)<.103]
    extra=sum(v["camera"].startswith("revisit_") for v in votes)
    if (extra<2 or len(votes)-extra<2 or np.median([v["texture"] for v in votes])<1.4
            or np.max(np.ptp([eyes[q["camera"]] for q in votes],axis=0))<2.6):
        return
    return dict(kind="textured_base",edge=i,top=round(level,3),grade=plane["grade"],
                witnesses=votes,contrast=round(float(np.median([v["step"]for v in votes])),2),
                inferred=["block_size","surface_type","hidden_margins","lower_trim","mortar"])


def grade_curve(records,length,grade):
    """Check ground at separate offsets, outside the line of bushes."""
    if not records or grade is None or not .45<grade<1.57:
        return
    samples=[]
    for depth in (2.,2.85,3.75,4.75,5.70,6.55):
        votes=[]
        for r in records:
            x,d,y=r["x"],r["d"],r["y"]
            ok=(abs(d-depth)<.34)&(x>.12*length)&(x<length*.88)&(abs(y-grade)<.97)
            if ok.sum()<45 or np.ptp(x[ok])<.44*length:
                continue
            lo,h,hi=np.percentile(y[ok],[22,50,78])
            if hi-lo>.27:
                continue
            votes.append(dict(camera=r["cam"],n=int(ok.sum()),height_m=round(float(h),3)))
        if len(votes)<3:
            continue
        median=np.median([q["height_m"]for q in votes])
        keep=[q for q in votes if abs(q["height_m"]-median)<.14]
        if len(keep)<3 or not any(q["camera"].startswith("revisit_")for q in keep):
            continue
        eyes={r["cam"]:r["eye"] for r in records}
        if np.max(np.ptp([eyes[q["camera"]] for q in keep],axis=0))<1.35:
            continue
        samples.append(dict(distance_m=depth,height_m=round(float(median),3),witnesses=keep))
    if (len(samples)<5 or samples[0]["distance_m"]>2.1 or abs(samples[0]["height_m"]-grade)>.25
            or any(abs(q["height_m"]-r["height_m"])>.24*(r["distance_m"]-q["distance_m"])
                   for q,r in zip(samples,samples[1:]))):
        return
    return dict(grade=grade,profiles=samples)


class Ends:
    def __init__(self,buildings,layout,*,measure_shade=False):
        self.items=[]
        self.layout=layout
        self.measure_shade=measure_shade
        for b in buildings:
            if len(b.get("walls",()))!=4:
                continue
            planes=layout.get(b["id"],{}).get("planes",{})
            for i,w in enumerate(b["walls"]):
                if (i==b.get("end_transition",{}).get("edge")
                        or str(i) in planes and b["stories"]==1 and not w.get("apertures")
                        and any(len(q.get("sectional_centers",[]))>=2 for q in b["walls"])):
                    self.items.append((b,i,[]))

    def visit(self,cam,image,depth):
        from side_survey import backproject
        for b,i,rows in self.items:
            obs=backproject(cam,image,depth,b,i)
            if obs:
                rows.append(obs)

    def finish(self,buildings,fields,*,verify=False):
        expected={}
        wings={}
        finishes=[]
        measured={}
        for b,i,rows in self.items:
            bid=b["id"]
            pl=self.layout[bid]["planes"][str(i)]
            key=(bid,i)
            record=continuous(b,i,fields.get(key,[]),pl)
            heights=grade_curve(rows,frame(b,i)[3],pl.get("grade"))
            if record and heights:
                expected[key]=record
                measured[key]=heights
                finishes.append((b,i,heights))
            if heights and b.get("end_transition",{}).get("edge")==i:
                wings[bid]=dict(edge=i,**heights)
                if self.measure_shade:
                    from shaded_ground import shade
                    cells=shade(rows,heights,frame(b,i)[3],pl["offset"])
                    if cells:
                        wings[bid]["shade"]=cells
        for b in buildings:
            bid=b["id"]
            w=wings.get(bid)
            if w:
                a,u,n,length=frame(b,w["edge"])
                for other,i,heights in finishes:
                    p,v,out,size=frame(other,i)
                    x,d=(p-a)@np.stack((u,n)).T
                    if (other is not b and u@v>.990 and n@out>.990 and
                            .8<x-length<3.8 and -3.45<d<-.6 and .3*length<size<length):
                        w["adjacent"]=dict(building=other["id"],edge=i,
                            x=round(float(x),4),d=round(float(d),4),width=round(size,4),**heights)
                        break
                w["inferred"]=["perimeter_taper","under_shrubs","between_heights","building_interiors"]
            if verify:
                if b.get("end_apron")!=w:
                    raise ValueError("Unsupported grade at the end of the wing")
            elif w:
                b["end_apron"]=w
            for i,wall in enumerate(b["walls"]):
                plinth_=expected.get((bid,i))
                if verify:
                    if wall.get("textured_base")!=plinth_ or plinth_ and wall.get("apertures")!=[]:
                        raise ValueError("Changed continuous garage side or invented opening")
                elif plinth_:
                    wall.update(textured_base=plinth_,apertures=[])
        return dict(aprons=sorted(wings),bases=[dict(building=bid,edge=i)for bid,i in sorted(expected)])
