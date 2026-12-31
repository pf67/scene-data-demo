"""Survey a clipped hipped wing ending at a taller aligned block.

Use wall height *above local grade* and the outer roof slope to distinguish
one high-basement level from an extra storey inferred from absolute elevation.
The shared return is a separate solid. No facade is copied from another house.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from stereo_envelope import frame, roof_profile, unreviewed
from wing_extension import votes


def opposite(b, edge, other):
    """Locate the measured receiving wall in the outer end's coordinates."""
    if (other is b or len(other["footprint_xz"])!=4 or other.get("height_source")!="stereo"
            or other["height_m"]<b["height_m"]+.35 or other.get("roof_xz")):
        return
    a,u,n,width=frame(b,edge)
    depth=frame(b,(edge+1)%4)[3]
    for j,w in enumerate(other["walls"]):
        q,v,r,size=frame(other,j)
        if (n@r<.996 or not .94*width<size<1.20*width or other["ridge_axis"]==j%2
                or w["role"]=="party_wall" or w.get("apertures") or w.get("opening_evidence")):
            continue
        pos=sorted([(q-a)@u,(q+v*size-a)@u])
        distance=np.array([(a-q)@r,(a+u*width-q)@r])/(n@r)
        gap=distance-depth
        if (min(gap)<1.65 or max(gap)>4.8 or abs(gap[0]-gap[1])>.48
                or abs(pos[0])>.75 or abs(pos[1]-width)>1.38):
            continue
        return j,distance


def section(x,d,y,pairs,length,start,reach,hip,taller):
    """Recover intermediate heights where two ridges of different heights meet."""
    h,rise=hip["height_m"],hip["ridge_rise"]
    fractions=[0.,.25,.5,.75,1.]
    out=[]
    # Centre and side returns need independent support. The outer two margins
    # may be hidden, so bound them between the measured adjoining eaves.
    for step in (0.,.40,.72,1.):
        profile=[]
        for f in fractions:
            target=f*length
            finish=reach[0]+f*(reach[1]-reach[0])
            z=start+step*(finish-start)
            t=1.-abs(2*f-1.)
            lower=h+rise*t
            upper=taller["height_m"]+taller["ridge_rise"]*t
            if upper<lower+.13:
                return
            baseline=lower+step*(upper-lower)
            height=baseline
            support=[]
            if step:
                inside=(abs(x-target)<.51)&(abs(d-z)<.34)&(y>lower-.55)&(y<upper+.65)
                support=votes(pairs,inside,4)
                if len(support)>=2:
                    value=float(np.median(y[inside]))
                    height=float(np.clip(value,lower,upper))
                elif f==.5:
                    return
                else:
                    support=[]
            profile.append(dict(x=round(target,5),d=round(float(z),5),h=round(height,4),
                                support=support))
        if step and sum(bool(q["support"]) for q in profile)<3:
            return
        out.append(profile)
    if out[-1][2]["h"]-out[0][2]["h"]<.35:
        return
    return out


def propose(b,i,target,plane,nearby,buildings,obstacles):
    a,u,n,width=frame(b,i)
    depth=frame(b,(i+1)%4)[3]
    if (not 6.<width<17. or not .34*width<depth<.60*width or plane["grade"] is None
            or plane["cells"]<50 or plane["support"]<.42 or plane["lateral_m"]<.67*width
            or plane["vertical_m"]<1.95 or abs(plane["offset"])>.4 or abs(plane["slope"])>.05):
        return
    result=opposite(b,i,target)
    if result is None:
        return
    j,reach=result
    start=.61*width
    if not .92<min(reach)-start<3.55 or start-depth<.26:
        return
    p=np.asarray(b["footprint_xz"],float)
    end=(i+2)%4
    updated=p.copy()
    updated[[(i-1)%4,end]]-=n*(start-depth)
    span=updated.copy()
    span[[(i-1)%4,end]]=p[[i,(i+1)%4]]-n*reach[:,None]
    cover=Polygon(span)
    if (not cover.is_valid or any(cover.distance(g)<.12 for g in obstacles)
            or any(cover.distance(Polygon(o.get("roof_xz",o["footprint_xz"])))<.32
                   for o in buildings if o is not b and o is not target)):
        return
    trial=dict(b,stories=1,footprint_xz=updated.round(6).tolist())
    points,pairs=nearby
    fit=roof_profile(trial,points)
    side=int(i in (1,2))
    if (not fit or fit["axis"]!=b["ridge_axis"] or fit["support"][side]<35
            or fit["insets_m"][1-side] or fit["test_cells"]<48
            or not 2.48<fit["height_m"]-plane["grade"]<3.72
            or b["height_m"]-fit["height_m"]<.42 or fit["after_m"]>.34
            or fit["after_m"]>.63*fit["before_m"] or not .38*width<fit["insets_m"][side]<.57*width):
        return
    x,d=((points[:,::2]-a)@np.array([u,-n]).T).T
    y=points[:,1]
    wall=(abs(d+plane["offset"])<.23)&(x>.12)&(x<width-.12)
    support=[]
    for lo in (.75,1.55,2.35):
        rows=wall&(y>plane["grade"]+lo)&(y<plane["grade"]+lo+.5)
        match=votes(pairs,rows,8)
        if len(match)<2 or np.ptp(x[rows])<.54*width:
            return
        support.append(match)
    # Confirm a continuous rising surface, not two unrelated eaves that
    # happen to be close together in a top-down mask.
    strips=[]
    limit=fit["insets_m"][side]
    for start_d,stop_d in zip(np.linspace(.2,start,9)[:-1],np.linspace(.2,start,9)[1:]):
        crown=np.minimum(d/limit,1.-abs(2*x/width-1.))
        selected=((d>=start_d)&(d<stop_d)&(x>.15*width)&(x<.85*width)
                  &(abs(y-(fit["height_m"]+fit["ridge_rise"]*crown))<.47))
        match=votes(pairs,selected,8)
        if len(match)<2 or np.ptp(x[selected])<.22*width:
            return
        strips.append(match)
    joint=section(x,d,y,pairs,width,start,reach,fit,target)
    if not joint:
        return
    row=dict(kind="end_transition",edge=i,receiving=target["id"],opposite=j,
             previous=b["footprint_xz"],old_height=b["height_m"],old_rise=b["ridge_rise"],
             old_stories=b["stories"],corners=trial["footprint_xz"],grade=plane["grade"],
             wall=support,slope=strips,sections=joint,
             inferred=["interior","wall_returns","thin_flashings","margins_without_pairs"])
    return row,fit


def restore(buildings,links,layout,cloud,obstacles,cameras,maps):
    from scipy.spatial import cKDTree
    from clipped_ends import carry_plane
    tree=None
    records=[]
    for b in buildings:
        rec=layout.get(b["id"])
        if (not rec or b.get('return_edge') is not None or b["stories"]!=2 or b.get("height_source")!="stereo"
                or not unreviewed(b,links) or b.get("aligned_group") or b.get("roof_xz")
                or b.get("hip_insets_m") or b.get("ridge_axis") not in (0,1)
                or rec.get("paired") or rec.get("extension") or rec.get("wall_insets_m")
                or rec.get("hip") or b["ridge_rise"]<.6 or len(rec["planes"])!=1):
            continue
        e,plane=next(iter(rec["planes"].items()))
        i=int(e)
        if i%2==b["ridge_axis"]:
            continue
        if tree is None:
            tree=cKDTree(cloud["xyz"][:,::2])
        q=np.asarray(b["footprint_xz"])
        ids=tree.query_ball_point(q.mean(0), np.linalg.norm(q-q.mean(0),axis=1).max()+6.)
        nearby=cloud["xyz"][ids],cloud["pairs"][ids]
        options=[]
        for target in buildings:
            if (not unreviewed(target,links) or target.get("return_edge") is not None
                    or not layout.get(target["id"],{}).get("paired")):
                continue
            fit=propose(b,i,target,plane,nearby,buildings,obstacles)
            if fit:
                options.append((target,fit))
        if len(options)!=1:
            continue
        target,(row,hip)=options[0]
        old=dict(b)
        trial=dict(b,footprint_xz=row["corners"],stories=1,height_m=hip["height_m"],ridge_rise=hip["ridge_rise"],
                 hip_insets_m=hip["insets_m"],roof_profile_source="stereo_hip",end_transition=row,
                 return_edge=(i+2)%4)
        row["witnesses"]=depth_support(trial,plane,cameras,maps)
        if not row["witnesses"]:
            continue
        b.update(trial)
        target["return_edge"]=row["opposite"]
        b["points_3d"]=[[x,b["height_m"],z]for x,z in b["footprint_xz"]]
        rec["planes"][e]=carry_plane(old,b,i,plane)
        rec.update(hip=hip)
        records.append(b["id"])
    return records


def depth_support(b,plane,cam_list,maps):
    """Independently intersect the recorded roof and wall with registered fit depth maps."""
    from projection import project
    r=b["end_transition"]
    a,u,n,width=frame(b,r["edge"])
    cut=max(b["hip_insets_m"])
    bands={"end":[],"hip":[],"join":[]}
    def point(name,x,h,d):
        X,Z=a+x*u-d*n
        bands[name].append((X,h,Z))
    for x in np.arange(.40,width-.35,.26):
        for h in np.arange(r["grade"]+.72,b["height_m"]-.28,.24):
            point("end",x,h,-plane["offset"]-plane["slope"]*(x-width*.5))
        for d in np.arange(.24,cut,.23):
            if d/cut<1.-abs(2*x/width-1.):
                point("hip",x,b["height_m"]+d*b["ridge_rise"]/cut,d)
    for near,far in zip(r["sections"],r["sections"][1:]):
        for k in range(len(near)-1):
            for s in (.15,.45,.75):
                for t in (.1,.3,.5,.7,.9):
                    sample=[]
                    for tag in ("x","h","d"):
                        low=near[k][tag]*(1-t)+near[k+1][tag]*t
                        high=far[k][tag]*(1-t)+far[k+1][tag]*t
                        sample.append((1-s)*low+s*high)
                    point("join",*sample)
    support={}
    for label,points in bands.items():
        rows=[]
        xyz=np.asarray(points)
        eyes=[]
        for c in cam_list:
            cid=c["cam_key"]
            depth=maps.get(cid)
            if depth is None or c.get("holdout") or c.get("provenance","photo")!="photo":
                continue
            eye=-np.asarray(c["r_cw"]).T@c["t_cw"]
            if label=="end" and (eye[::2]-a)@n<.25*np.linalg.norm(eye-xyz.mean(0)):
                continue
            uv,z=project(xyz,c)
            valid=(z>1.) & np.all((uv>=.5)&(uv<np.array(depth.shape[::-1])-1.),axis=1)
            x,y=np.rint(uv[valid]).astype(int).T
            dz=np.abs(depth[y,x]-z[valid])
            matches=dz<(.48 if label=="end" else .58)
            if matches.sum()<.19*len(points) or len(np.unique(y[matches]*depth.shape[1]+x[matches]))<16:
                continue
            rows.append(dict(camera=cid,n=int(matches.sum()),median_m=round(float(np.median(dz[matches])),3)))
            eyes.append(eye)
        if len(rows)<2 or np.max(np.linalg.norm(np.array(eyes)[:,None,:]-np.array(eyes),axis=-1))<1.8:
            return
        support[label]=rows
    return support


def verify(buildings,layout,stored,pairs,cameras,maps):
    """Recheck the actual tie-in, grade, training pair references and depth samples."""
    by_id={b["id"]:b for b in buildings}
    actual=[bid for bid,b in by_id.items() if b.get("end_transition")]
    if actual!=stored or len(by_id)!=len(buildings):
        raise ValueError("Changed end transition list")
    attached={}
    for bid in stored:
        b=by_id[bid]
        row=b["end_transition"]
        i=row["edge"]
        entry=layout[bid]
        plane=entry["planes"][str(i)]
        hip=entry["hip"]
        target=by_id[row["receiving"]]
        j=row["opposite"]
        attached[bid]=(i+2)%4
        attached[target["id"]]=j
        if (row["kind"]!="end_transition" or b["stories"]!=1 or row["old_stories"]!=2
                or row["corners"]!=b["footprint_xz"] or i not in range(4)
                or row["grade"]!=plane["grade"] or not 2.48<b["height_m"]-plane["grade"]<3.72
                or b["height_m"]+.42>row["old_height"] or not layout[target["id"]].get("paired")
                or not hip or hip["support"][int(i in (1,2))]<35 or hip["test_cells"]<48
                or hip["after_m"]>.34 or hip["after_m"]>.63*hip["before_m"]):
            raise ValueError("Unverified storey or incomplete outer slope")
        a,u,n,width=frame(b,i)
        q,v,r,size=frame(target,j)
        old=np.asarray(row["previous"])
        old_shape=dict(footprint_xz=old)
        outer=frame(old_shape,i)
        depth=frame(b,(i+1)%4)[3]
        inn=(i+2)%4
        expected=old.copy()
        expected[[inn,(inn+1)%4]]=old[[(i+1)%4,i]]-depth*n
        if (not np.allclose(expected,b["footprint_xz"],rtol=0.,atol=.00001)
                or not np.allclose(outer[0],a) or abs(depth-.61*width)>.00002
                or n@r<.996 or len(row["sections"])!=4 or len(row["wall"])!=3 or len(row["slope"])!=8):
            raise ValueError("Unexpected wing displacement")
        def support(records,n):
            indices={p["pair_index"] for p in records}
            if (len(indices)!=len(records) or len(indices)<2 or any(not 0<=p["pair_index"]<len(pairs)
                    or not n<=p["samples"]<=pairs[p["pair_index"]]["kept"] for p in records)):
                raise ValueError("Missing independent stereo witnesses for wing")
        for records in row["wall"]+row["slope"]:
            support(records,8)
        for step,section_ in zip((0.,.40,.72,1.),row["sections"]):
            if len(section_)!=5 or step and sum(bool(t["support"]) for t in section_)<3:
                raise ValueError("Missing connection profile")
            for k,pt in enumerate(section_):
                f=k*.25
                finish=((a+u*width*f-q)@r)/(n@r)
                t=1-abs(2*f-1.)
                lower=b["height_m"]+b["ridge_rise"]*t
                upper=target["height_m"]+target["ridge_rise"]*t
                if (abs(pt["x"]-width*f)>.00002 or abs(pt["d"]-(depth+step*(finish-depth)))>.00002
                        or not lower-.0001<=pt["h"]<=upper+.0001 or not .92<finish-depth<3.55):
                    raise ValueError("Nonphysical end transition")
                if pt["support"]:
                    support(pt["support"],4)
                elif (step and k==2 or abs(pt["h"]-(lower+step*(upper-lower)))>.0001):
                    raise ValueError("Unmarked extrapolated join")
        if not row["witnesses"] or row["witnesses"]!=depth_support(b,plane,cameras,maps):
            raise ValueError("Registered depth disagrees with roof connection")
    if attached!={b["id"]:b["return_edge"] for b in buildings if "return_edge" in b}:
        raise ValueError("Missing or unexpected shared end")
    for bid,i in attached.items():
        if by_id[bid]["walls"][i].get("apertures"):
            raise ValueError("Cut through a linked interior wall")
