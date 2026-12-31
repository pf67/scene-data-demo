"""Rejoin a spuriously detached piece of a sloping roof using multi-baseline returns."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from stereo_envelope import frame, measure_wall, roof_profile, unreviewed


def candidate(leader, piece, edge, xyz, pairs, index, barriers):
    """Require the new wall, the whole hip and a measured bridge across the apparent gap."""
    from layout_fit import GAP
    a,u,n,width=frame(leader,edge)
    axis=1-edge%2
    span=frame(leader,(edge+1)%4)[3]
    if (width<4.5 or span<width or leader.get("ridge_axis",axis)!=axis or
            abs(piece["height_m"]-leader["height_m"])>max(1.25,.53*leader["ridge_rise"])):
        return
    along,out=((np.asarray(piece["footprint_xz"])-a)@np.array([u,n]).T).T
    length=float(out.max())
    if (not .12<=out.min()<=1.85 or not 1.9<=length<=min(7.3,.40*span) or
            not .63*width<=np.ptp(along)<=1.06*width or along.min()<-.32 or along.max()>width+.32 or
            np.ptp(out)<1.2 or np.ptp(out)>.58*width or
            np.max(np.minimum(length-out,out-out.min()))>.28):
        return
    corners=np.asarray(leader["footprint_xz"],float).copy()
    corners[[edge,(edge+1)%4]]+=length*n
    site=Polygon(corners)
    if any(site.distance(p)<GAP+.002 for p in barriers):
        return
    trial=dict(leader,footprint_xz=corners.round(6).tolist())
    wall=measure_wall(index,xyz,trial,edge)
    if (not wall or not -1.52<=wall["offset"]<=-.12 or wall["lateral_m"]<.55*width or
            wall["vertical_m"]<1.45 or wall["cells"]<32 or wall["median_m"]>.155):
        return
    ctr=corners.mean(0)
    ids=np.asarray(index.query_ball_point(ctr,np.linalg.norm(corners-ctr,axis=1).max()+.15),int)
    pts=xyz[ids]
    fit=roof_profile(trial,pts)
    tip=int(edge in (1,2))
    if not fit or fit["axis"]!=axis or fit["support"][tip]<24 or fit["after_m"]>.36:
        return
    cut=fit["insets_m"][tip]
    x,d=((pts[:,::2]-a)@np.array([u,n]).T).T
    y=pts[:,1]
    ridge=fit["ridge_rise"]
    plane=np.minimum(1.-abs(2.*x/width-1.),(length-d)/cut)
    predicted=fit["height_m"]+ridge*plane
    seen=((x>.12)&(x<width-.12)&(d>-.50)&(d<length-.05)&
          (y>fit["height_m"]-1.1)&(y<fit["height_m"]+ridge+1.3))
    on=seen&(np.abs(y-predicted)<.51)
    if on.sum()<230 or on.sum()<.76*seen.sum():
        return
    grid=np.histogram2d(d[on],x[on],bins=(9,8),range=((-0.5,length),(0,width)))[0]>=3
    if grid.sum()<55 or grid.sum(1).min()<4:
        return
    # Paired returns must independently span both sides of the suspected seam.
    proof=[]
    for tag in np.unique(pairs[ids][on]):
        valid=on&(pairs[ids]==tag)
        dense=np.histogram(d[valid],bins=8,range=(-.5,length))[0]>=4
        if (valid.sum()>=64 and dense.sum()>=6 and np.all(dense[:3]) and
                (valid&(d>out.min()+.55)).sum()>=22):
            proof.append(dict(pair_index=int(tag),samples=int(valid.sum()),strips=int(dense.sum())))
    if len(proof)<2:
        return
    return dict(building=leader["id"],absorbed=piece["id"],edge=edge,
                previous=leader["footprint_xz"],fragment=piece["footprint_xz"],
                corners=trial["footprint_xz"],gap_m=round(float(out.min()),4),
                extension_m=round(length,4),slope_cells=int(grid.sum()),evidence=proof,wall=wall,
                sampled=int(seen.sum()),on_slope=int(on.sum()),hip_support=fit["support"][tip])


def rejoin(buildings, links, record, cloud, obstacles):
    """Keep manual geometry and individual region histories intact. No label rewriting."""
    if "pairs" not in cloud:
        return []
    xyz=cloud["xyz"]
    index=cKDTree(xyz[:,::2])
    def eligible(b):
        return (b.get("height_source")=="stereo" and not b.get("protected") and
                not b.get("measured") and unreviewed(b,links) and
                not set(links.get(b["id"],{}))-{"id","score","polygon"})
    fragments=[b for b in buildings if eligible(b) and b["ridge_rise"]<=.05]
    matched=[]
    for b in list(buildings):
        if not eligible(b) or b["ridge_rise"]<.85:
            continue
        options=[]
        for other in fragments:
            barriers=[Polygon(x["footprint_xz"]) for x in buildings if x is not b and x is not other]
            for edge in range(4):
                row=candidate(b,other,edge,xyz,cloud["pairs"],index,[*barriers,*obstacles])
                if row:
                    options.append((row,other))
        if len(options)!=1:
            continue
        row,part=options[0]
        b["footprint_xz"]=row["corners"]
        b["points_3d"]=[[x,b["height_m"],z] for x,z in row["corners"]]
        buildings.remove(part)
        fragments.remove(part)
        old=part["id"]
        removed=links.pop(old,None)
        record["assignment"].pop(old,None)
        if removed:
            row["region"]=removed["id"]
            if b["id"] not in links:
                links[b["id"]]=removed
                record["assignment"][b["id"]]=removed["id"]
                b["roof_observation"]=removed["id"]
            else:
                record["unmatched"].append(removed["id"])
        matched.append(row)
    return matched
