"""Recover a clipped one-storey wing up to a separately measured, taller neighbour."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from clipped_ends import carry_plane
from stereo_envelope import frame, roof_profile, unreviewed


def votes(pairs, mask, minimum):
    labels, counts=np.unique(pairs[mask],return_counts=True)
    return [dict(pair_index=int(k),samples=int(n)) for k,n in zip(labels,counts) if n>=minimum]


def extend(b,i,sign,entry,points,pairs,buildings,obstacles):
    """Require adjacent heights and two-camera-pair evidence in both wall and slope strips."""
    from layout_fit import GAP
    pl=entry["planes"].get(str(i))
    if (not pl or pl["grade"] is None or abs(pl["offset"])>.40 or abs(pl["slope"])>.06
            or pl["support"]<.38 or pl["cells"]<18 or i%2!=b["ridge_axis"]):
        return None
    a,u,n,length=frame(b,i)
    if not 3.6<=length<=14.:
        return None
    end=(i+sign)%4
    if b["walls"][end]["role"]=="party_wall":
        return None
    footprint=np.array(b["footprint_xz"],float)
    edge=[end,(end+1)%4]
    depth=frame(b,end)[3]
    origin=a+(length*u if sign>0 else 0.)
    fwd=sign*u
    candidates=[]
    for other in buildings:
        if (other is b or other["height_m"]<b["height_m"]+.7 or
                other.get("height_source")!="stereo" or len(other["footprint_xz"])!=4):
            continue
        q=np.array(other["footprint_xz"])
        along,across=((q-origin)@np.array([fwd,n]).T).T
        if (not 1.65<=along.min()<=5.5 or abs(across.max())>1.15 or
                across.min()>-.7*depth or abs(np.dot(frame(other,int(along.argmin()))[1],u))>.18 and
                abs(np.dot(frame(other,(int(along.argmin())-1)%4)[1],u))>.18):
            continue
        candidates.append((float(along.min()),other["id"]))
    if not candidates:
        return None
    gap,neighbour=min(candidates)
    x,d=((points[:,::2]-origin)@np.array([fwd,n]).T).T
    y=points[:,1]
    wall=(abs(d)<.38)&(y>pl["grade"]+.65)&(y<b["height_m"]-.45)
    dz=y-(b["height_m"]-d*(2*b["ridge_rise"]/depth))
    slope=(d<-.50)&(d>-min(.39*depth,4.2))&(abs(dz)<.63)
    bins=[]
    step=.4
    for j in range(int((gap-GAP)/step)):
        lo=j*step
        strip=(x>=lo)&(x<lo+step)
        w=votes(pairs,wall&strip,4)
        r=votes(pairs,slope&strip,5)
        if len(w)<2 or len(r)<2:
            break
        height=np.ptp(np.percentile(y[wall&strip],[7,93]))
        run=np.ptp(np.percentile(d[slope&strip],[7,93]))
        if height<.77 or run<1.3:
            break
        bins.append(dict(wall=w,slope=r,vertical_m=round(float(height),3),run_m=round(float(run),3)))
    support=len(bins)*step
    if len(bins)<4 or gap-support>1.50:
        return None
    # A covered junction can contain the last post or an expansion joint. Never
    # fuse two buildings. Bound the unmeasured margin and retain a clearance.
    amount=round(min(support+.45,gap-GAP-.04),3)
    updated=footprint.copy()
    updated[edge]+=amount*fwd
    polygon=Polygon(updated)
    if (not polygon.is_valid or any(polygon.distance(p)<.12 for p in obstacles)
            or any(polygon.distance(Polygon(o.get("roof_xz",o["footprint_xz"])))<GAP
                   for o in buildings if o is not b)):
        return None
    trial=dict(b,footprint_xz=updated.round(6).tolist())
    fit=roof_profile(trial,points)
    if (not fit or fit["axis"]!=b["ridge_axis"] or fit["test_cells"]<28 or
            fit["after_m"]>=.76*fit["before_m"] or fit["after_m"]>.39 or
            fit["height_m"]-pl["grade"]<2.48):
        return None
    report=dict(edge=i,end=end,sign=sign,previous=b["footprint_xz"],corners=trial["footprint_xz"],
                before_height=b["height_m"],old_rise=b["ridge_rise"],neighbour=neighbour,
                gap_m=round(gap,3),growth_m=amount,step_m=step,observed_m=round(support,3),
                inferred_m=round(amount-support,3),bins=bins)
    return report,fit


def restore(buildings,links,layout,cloud,obstacles):
    from scipy.spatial import cKDTree
    evidence=[]
    tree=None
    for b in buildings:
        row=layout.get(b["id"])
        if (not row or b["stories"]!=1 or b.get("height_source")!="stereo" or b.get("aligned_group")
                or b.get("roof_xz") or b.get("hip_insets_m") or b.get("ridge_axis") not in (0,1)
                or not unreviewed(b,links) or row.get("paired") or row.get("extension")
                or row.get("hip") or row.get("wall_insets_m") or b["ridge_rise"]<.9):
            continue
        if tree is None:
            tree=cKDTree(cloud["xyz"][:,::2])
        q=np.asarray(b["footprint_xz"])
        ids=np.asarray(tree.query_ball_point(q.mean(0), np.linalg.norm(q-q.mean(0),axis=1).max()+6.),int)
        if len(ids)<400:
            continue
        options=[]
        for i in (b["ridge_axis"],b["ridge_axis"]+2):
            for sign in (-1,1):
                match=extend(b,i,sign,row,cloud["xyz"][ids],cloud["pairs"][ids],buildings,obstacles)
                if match:
                    options.append(match)
        if len({q["end"] for q,_ in options})!=1:
            continue
        r,hip=max(options,key=lambda x:x[0]["observed_m"])
        old=dict(b)
        b.update(footprint_xz=r["corners"],height_m=hip["height_m"],ridge_rise=hip["ridge_rise"],
                 hip_insets_m=hip["insets_m"],roof_profile_source="stereo_hip")
        b["points_3d"]=[[x,b["height_m"],z]for x,z in b["footprint_xz"]]
        row["planes"].pop(str(r["end"]),None)
        for key,plane in list(row["planes"].items()):
            row["planes"][key]=carry_plane(old,b,int(key),plane)
        row.update(hip=hip,wing_growth=r)
        evidence.append(dict(building=b["id"],**r))
    return evidence


def verify(b,entry,pairs,buildings):
    r=entry["wing_growth"]
    if (r["sign"] not in (-1,1) or r["end"]!=(r["edge"]+r["sign"])%4 or
            b["stories"]!=1 or not entry.get("hip") or r["corners"]!=b["footprint_xz"] or
            r["step_m"]!=.4 or len(r["bins"])<4 or
            abs(r["observed_m"]-.4*len(r["bins"]))>.0001 or
            not 0.<=r["inferred_m"]<=.45 or
            abs(r["growth_m"]-r["observed_m"]-r["inferred_m"])>.0001):
        raise ValueError("Invalid wing extension evidence")
    old=dict(footprint_xz=r["previous"])
    a,u,n,length=frame(old,r["edge"])
    expected=np.array(r["previous"],float)
    expected[[r["end"],(r["end"]+1)%4]]+=r["growth_m"]*r["sign"]*u
    other=next((o for o in buildings if o["id"]==r["neighbour"]),None)
    if (not np.allclose(expected,r["corners"],atol=.00001) or not other or
            Polygon(expected).distance(Polygon(other["footprint_xz"]))<.32):
        raise ValueError("Invalid or intersecting wing extent")
    for item in r["bins"]:
        for key,minimum in (("wall",4),("slope",5)):
            source=item[key]
            if (len({v["pair_index"]for v in source})!=len(source) or len(source)<2 or
                    any(not 0<=v["pair_index"]<len(pairs) or
                        not minimum<=v["samples"]<=pairs[v["pair_index"]]["kept"]for v in source)
                    or item["vertical_m"]<.77 or item["run_m"]<1.30):
                raise ValueError("Insufficient wall or pitched roof measurements")
