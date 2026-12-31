"""Measure a raised timber landing, its opening and the lower side of a stepped terrace."""
from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy.signal import find_peaks
from shapely.geometry import Polygon

from facade_scan import PAD, PPM
from stereo_envelope import frame
from wing_extension import votes


def landing(b,entry,points,pairs):
    """Do not fill the gap between two homes with a guessed balcony."""
    growth=entry.get("wing_growth")
    if not growth:
        return None
    i=growth["edge"]
    a,u,n,length=frame(b,i)
    along,out=((points[:,::2]-a)@np.stack((u,n)).T).T
    y=points[:,1]
    sign=growth["sign"]
    # x starts at the junction, toward the exterior corner of the low wing.
    x=length-along if sign==1 else along
    grade=entry["planes"][str(i)]["grade"]
    if grade is None or not .08<grade<1.4 or not 4.8<length<18.:
        return None
    zone=(x>.18)&(x<min(.66*length,5.6))
    slab=zone&(out>.43)&(out<1.78)&(y>grade+.29)&(y<grade+1.12)
    if slab.sum()<85:
        return None
    # Vertical posts and planter boxes bias the median upwards. Fit the densest horizontal slice.
    heights=y[slab]
    heights=np.sort(heights)
    bins=np.arange(grade+.32,grade+1.03,.035)
    counts=np.searchsorted(heights,bins+.105)-np.searchsorted(heights,bins-.105)
    peak=bins[counts.argmax()]
    top=float(np.median(heights[abs(heights-peak)<.14]))
    floor=slab&(abs(y-top)<.16)
    board=votes(pairs,floor,10)
    if (len(board)<2 or floor.sum()<.52*slab.sum() or np.ptp(np.percentile(out[floor],[5,95]))<.68
            or not .32<top-grade<1.0):
        return None
    far=float(np.percentile(x[floor],89))
    if not 2.4<=far<=5.3:
        return None
    upper=(y>top+.40)&(y<top+1.22)
    front=upper&(out>1.74)&(out<3.31)&(x>-.25)&(x<far+.76)
    if front.sum()<33:
        return None
    depth=float(np.median(out[front]))
    lip=front&(abs(out-depth)<.27)
    guard=votes(pairs,lip,6)
    if len(guard)<2 or np.ptp(np.percentile(x[lip],[4,96]))<far*.54:
        return None
    side=upper&(out>.48)&(out<depth-.18)&(abs(x-far)<.68)
    if side.sum()<18:
        return None
    position=float(np.median(x[side]))
    side &= abs(x-position)<.31
    rails=votes(pairs,side,5)
    if len(rails)<2 or np.ptp(np.percentile(out[side],[5,95]))<.50:
        return None
    width=float(np.median(x[side]))
    if width>length-.96 or width<2.35 or abs(width-far)>.40:
        return None
    rail=float(np.clip(np.percentile(y[side|lip],90)-top,.77,1.13))
    # Take account of a slight rail overhang outside the floor.
    left=.075 if sign<0 else length-width-.045
    right=width+.045 if sign<0 else length-.075
    surface=round(top,3)
    stair_count=int(np.ceil((surface-grade)/.185))
    run=round((stair_count-1)*.285,3)
    if min(left if sign>0 else length-right, length-width)<run+.08:
        return None
    return dict(kind="porch",edge=i,x=round((left+right)/2,3),width=round(right-left,3),
                depth=round(depth+.06,3),top=surface,grade=round(grade,3),
                rail=round(rail,3),stair_side=-sign,steps=stair_count,run=run,
                evidence=board,front=guard,return_rail=rails,
                access_source="estimated_from_platform_and_wall",step_source="inferred_from_rise")


def track_access(f,patches,length,height):
    """Require a persistent dark jamb, two dividers and a horizontal head above the landing."""
    left=f["x"]-.5*f["width"]
    right=f["x"]+.5*f["width"]
    observations=[]
    for p in sorted(patches,key=lambda p:p.camera):
        if p.facing<.55 or p.quality<7. or any(q["camera"]==p.camera for q in observations):
            continue
        low=PAD+round((f["top"]+.59)*PPM)
        high=PAD+round(min(height-.57,f["top"]+1.84)*PPM)
        if high-low<.67*PPM:
            continue
        score=np.median(p.gray[low:high].astype(float),axis=0)
        peaks=find_peaks(-score,prominence=19.,distance=round(.42*PPM))[0]
        bars=[int(k)for k in peaks if left+.10<(k-PAD)/PPM<right-.1 and score[k]<210.]
        opts=[]
        for a,b,c in combinations(bars,3):
            if not .52*PPM<=b-a<=.94*PPM or abs((b-a)-(c-b))>.19*(b-a):
                continue
            step=.5*(c-a)
            # A partially hidden final jamb is inferred from the observed pitch.
            end=round(c+step)
            if (a-PAD)/PPM < left+.1 or (end-PAD)/PPM > min(length-.20,right+.04):
                continue
            levels=[np.median(score[j+3:k-2])for j,k in ((a,b),(b,c),(c,end))]
            if (min(levels)<146. or min(levels[1:])<198.
                    or min(levels[0]-score[a],levels[1]-score[b],levels[2]-score[c])<20.):
                continue
            sl=np.s_[low:high,a:end]
            good=p.valid[sl]&~p.blocked[sl]
            if good.mean()<.50 or np.mean(p.blocked[sl])>.23:
                continue
            distinct=len(np.unique(np.rint(p.uv[sl][good]),axis=0))
            if distinct<98:
                continue
            y0=PAD+round((f["top"]+1.76)*PPM)
            y1=PAD+round(min(height-.16,f["top"]+2.34)*PPM)
            profile=np.median(p.gray[:,a:end].astype(float),axis=1)
            heads=find_peaks(-profile,prominence=17.)[0]
            heads=heads[(heads>=y0)&(heads<=y1)]
            if not len(heads) or profile[high-5:high].mean()-profile[heads[0]]<20.:
                continue
            head=int(heads[0])
            opts.append(dict(camera=p.camera,jambs=[a,b,c],left=round((a-PAD)/PPM,3),
                right=round((end-PAD)/PPM,3),head=round((head-PAD)/PPM,3),pixels=distinct,
                visible=round(float(good.mean()),4),
                polygon=p.uv[[low,low,head,head],[a,end,end,a]].astype(float).round(2).tolist()))
        if len(opts)==1:
            observations.extend(opts)
    if len(observations)<3:
        return None
    values=np.array([[r[k]for k in ("left","right","head")]for r in observations])
    keep=(abs(values-np.median(values,0))<[.19,.25,.13]).all(axis=1)
    obs=[row for row,ok in zip(observations,keep)if ok]
    if len(obs)<3:
        return None
    cameras={p.camera:p.eye for p in patches}
    gap=max(np.linalg.norm(cameras[u["camera"]]-cameras[v["camera"]])for u,v in combinations(obs,2))
    if gap<1.25:
        return None
    lo,hi,head=np.median(values[keep],axis=0)
    base=f["top"]+.026
    if not 1.71<head-base<=2.38 or lo<.22 or hi>length-.22:
        return None
    op=dict(kind="door",x=round(float((lo+hi)*.5),3),width=round(float(hi-lo),3),
            bottom=round(base,3),height=round(float(head-base),3),depth=.18)
    return dict(opening=op,witnesses=obs,gap_m=round(float(gap),3),
                inferred=["far_jamb_from_spacing","sill_from_landing","recess","slider_hardware"])


def propose(buildings,layout,cloud,seen,obstacles):
    from stereo_structures import project_area
    from yard_grade import yard
    obstacles=list(obstacles)
    grades=[]
    aprons=[]
    for b in buildings:
        bid=b["id"]
        entry=layout.get(bid,{})
        growth=entry.get("wing_growth")
        if not growth:
            continue
        i=growth["edge"]
        wall=b["walls"][i]
        if (wall["role"]=="party_wall" or wall.get("registered_openings") or wall.get("opening_evidence")
                or wall.get("apertures")):
            continue
        feature=landing(b,entry,cloud["xyz"],cloud["pairs"])
        if not feature:
            continue
        area=project_area(b,feature)
        if any(area.distance(Polygon(o.get("roof_xz",o["footprint_xz"])))<.10 for o in buildings if o is not b):
            continue
        if any(area.distance(p)<.10 for p in obstacles):
            continue
        access=track_access(feature,seen.get((bid,i),[]),frame(b,i)[3],b["height_m"])
        if access:
            other=[Polygon(o.get("roof_xz",o["footprint_xz"])) for o in buildings if o is not b]
            grade=yard(b,feature,cloud["xyz"],cloud["pairs"],obstacles+other)
            if not grade:
                continue
            from shapely.geometry import MultiPoint
            apron=MultiPoint(np.array(grade["points"])[:,::2]).convex_hull
            if any(apron.intersects(p) for p in aprons):
                continue
            aprons.append(apron)
            wall["porch"]=dict(feature,access=access)
            obstacles.append(area)
            grades.append(dict(building=bid,edge=i,**grade))
    return grades


def validate(b,i,wall,patches,entry,pairs):
    f=wall["porch"]
    length=frame(b,i)[3]
    if (not entry.get("wing_growth") or entry["wing_growth"]["edge"]!=i or f["edge"]!=i
            or f not in b.get("stereo_structures",[]) or f["access"]["opening"] not in wall["apertures"]
            or f["stair_side"]!=-entry["wing_growth"]["sign"] or not 1.75<f["depth"]<3.4
            or not .31<f["top"]-f["grade"]<1.01 or not .76<f["rail"]<1.14
            or not 2.15<f["width"]<length or f["run"]!=round((f["steps"]-1)*.285,3)
            or f['steps']!=int(np.ceil((f["top"]-f["grade"])/.185))):
        raise ValueError("Inconsistent terrace registration")
    if track_access(f,patches,length,b["height_m"])!=f["access"]:
        raise ValueError("Patio door does not match the original photographs")
    for k,minimum in (("evidence",10),("front",6),("return_rail",5)):
        votes_=f[k]
        if (len(votes_)<2 or len({v["pair_index"]for v in votes_})!=len(votes_) or
            any(not 0<=v["pair_index"]<len(pairs) or not minimum<=v["samples"]<=pairs[v['pair_index']]["kept"]
                for v in votes_)):
            raise ValueError("Insufficient platform and railing support")
