"""Estimate eaves, ridge orientation, metal vs slate and merged roof volumes from measured stereo points."""
from __future__ import annotations

import math
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from layout_fit import aligned, plan_params, rectangle


def measured_patch(mark, cam, depth):
    """Intersect an image label with triangulated pixels, without assuming a common roof height."""
    if depth is None or mark.get("score",1.) < .25:
        return None
    ring = np.int32(np.rint(mark["polygon"]))
    mask = np.zeros(depth.shape,np.uint8)
    cv2.fillPoly(mask, [ring], 1)
    mask = cv2.erode(mask,np.ones((3,3),np.uint8))
    y,x = np.where((mask>0)&(depth>0))
    if len(y) < max(110,.23*mask.sum()):
        return None
    stride = max(1,len(y)//6500)
    x,y = x[::stride],y[::stride]
    rays = np.column_stack([(x-cam["cx"])/cam["fx"], (y-cam["cy"])/cam["fy"], np.ones(len(x))])
    p = (rays*depth[y,x,None] - cam["t_cw"]) @ cam["r_cw"]
    elevated = (p[:,1] > 2.15) & (p[:,1] < 22.)
    if elevated.mean() < .7:
        return None
    p = p[elevated]
    median = np.median(p,axis=0)
    keep = (np.abs(p[:,1]-median[1]) <= 4.5) & (np.linalg.norm((p-median)[:,::2],axis=1)<55.)
    if keep.mean() < .75:
        return None
    p = p[keep]
    xz = p[:,::2]
    # Quantiles avoid the enormous rectangle caused by a single parallax mismatch.
    best = None
    for theta in np.arange(0.,90.,2.)*math.pi/180.:
        axes = np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
        lo,hi = np.percentile(xz@axes.T, [1.,99.], axis=0)
        area = float(np.prod(hi-lo))
        if best is None or area<best[0]:
            best = area, rectangle((lo+hi)@axes*.5, hi-lo+.28, theta)
    area, rect = best
    sides = np.linalg.norm(rect-np.roll(rect,1,axis=0),axis=1)
    if not 15. < area < 1600. or min(sides)<3. or max(sides)>60.:
        return None
    return dict(id=mark["id"], camera=cam["cam_key"], rect=rect, points=p, area=area,
                score=mark.get("score",1.))


def shape_profile(points, corners):
    """Compare flat and two ridge hypotheses. Fit with robust residual weights in metric space."""
    p = np.asarray(corners,float)
    axes = np.array([p[1]-p[0],p[3]-p[0]])
    lengths = np.linalg.norm(axes,axis=1)
    local = (points[:,::2]-p.mean(0))@axes.T / lengths**2
    valid = (np.abs(local)<.50).all(axis=1) & (points[:,1]>1.9) & (points[:,1]<22.)
    y = points[valid,1]
    if len(y)<65:
        return None
    local = local[valid]
    # Require spatial support; a narrow patch of a chimney or gable is insufficient.
    grid = np.floor((local+.5)*7).astype(int)
    filled = len(np.unique(grid,axis=0))
    if filled < 17:
        return None
    center = float(np.median(y))
    mad = float(np.median(np.abs(y-center)))
    best = None
    for along in (0,1):
        t = 1.-2.*np.abs(local[:,1-along])
        if np.ptp(np.percentile(t,[8,92])) < .40:
            continue
        a = np.column_stack([np.ones(len(t)),t])
        weight = np.ones(len(y))
        for _ in range(5):
            h,rise = np.linalg.lstsq(a*weight[:,None],y*weight,rcond=None)[0]
            err = np.abs(h+t*rise-y)
            weight = np.minimum(1.,.30/np.maximum(.02,err))**.5
        loss = float(np.median(err))
        if (h<2.4 or not .50<=rise<=min(5.5,.56*lengths[1-along]) or
                loss > .70 or loss > .78*mad or mad-loss<.09):
            continue
        if best is None or loss < best["median_error_m"]:
            best = dict(height_m=round(float(h),3), ridge_rise=round(float(rise),3),
                        ridge_axis=along,median_error_m=round(loss,3), cells=filled)
    if best is None and mad < .28 and center>=2.4:
        best = dict(height_m=round(center,3),ridge_rise=0.,ridge_axis=int(lengths[1]>lengths[0]),
                    median_error_m=round(mad,3),cells=filled)
    return best


def adjust_profile(b, record, patch, xyz, colors):
    if "height_m" in record or "ridge_rise" in record:
        return None
    points = np.array(b["footprint_xz"])
    center = points.mean(axis=0)
    radius = np.linalg.norm(points-center,axis=1).max()+.15
    ids = xyz.query_ball_point(center,radius)
    if len(ids)<65:
        return None
    raw = colors["xyz"][ids]
    axes = np.array([points[1]-points[0],points[3]-points[0]])
    st = (raw[:,::2]-center)@axes.T / np.sum(axes*axes,axis=1)
    inside = np.all(np.abs(st)<.49,axis=1)&(raw[:,1]>2.1)
    if inside.sum()<65:
        return None
    raw = raw[inside]
    rgb = colors["rgb"][ids][inside].astype(float)
    fit = shape_profile(raw,points)
    if fit is None and patch is not None:
        fit = shape_profile(patch["points"],points)
    changed = False
    if fit:
        height = fit["height_m"]
        if "stories" in record and height<2.3*record["stories"]:
            return None
        slope = fit["ridge_rise"]>.05
        for v in b["points_3d"]:
            v[1] = height
        b.update(height_m=height, height_source="stereo", ridge_rise=fit["ridge_rise"],
                 ridge_axis=fit["ridge_axis"], roof_profile_source="stereo",
                 has_eave_overhang=slope,has_parapet=not slope)
        b["stories"] = record.get("stories", max(1,min(3,int(height/2.55))))
        if not slope:
            b["archetype"]="flat_parapet"
            if "roof_swatch" not in record:
                b["roof_swatch"]="concrete_roof"
        elif b["archetype"]=="flat_parapet":
            b["archetype"]="gable_slate_tile"
            if "roof_swatch" not in record:
                b["roof_swatch"]="slate_roof"
        changed = True
    if "roof_swatch" not in record and b["ridge_rise"]>.05:
        # A shaded slate surface often looks blue in the reference. Test sunlit samples
        # from the same measured envelope before choosing blue sheet metal.
        y = rgb.mean(axis=1)
        bright = rgb[(y>=np.percentile(y,64)) & (y<=np.percentile(y,93))]
        if len(bright)>=24:
            c = np.median(bright,axis=0)
            blue_cast = (b["roof_swatch"] == "corrugated_blue" and
                         (max(c)<117. or c[2]-c[0]<23. or c[2]-c[1]<12.))
            # A small warm fragment can set the archetype before a whole roof
            # is assembled. Recheck the measured roof, not nearby tree colours.
            r,g,blue = rgb.T
            red = (r-g > 19.) & (r-blue > 29.) & (r > 1.24*g)
            neutral_tile = (b["roof_swatch"] == "terracotta_tile" and fit and
                            fit["cells"] >= 26 and red.mean() < .08 and np.ptp(c) < 22. and
                            54. < c.mean() < 182.)
            if blue_cast or neutral_tile:
                b.update(roof_swatch="slate_roof",archetype="gable_slate_tile",
                         observed_roof_rgb=c.round(1).tolist(),roof_color_source="stereo")
                changed = True
    if changed:
        return dict(building=b["id"],samples=len(raw),profile=fit,material=b["roof_swatch"])
    return None


def patches(data,cameras,bev):
    primary,additional = {},[]
    if "stereo_cloud" not in bev:
        return primary, additional
    for i,v in enumerate([data]+data["views"]):
        if i and (v["role"]!="fit" or v["provenance"]!="photo"):
            continue
        c = cameras[i]
        field = bev["primary_stereo"] if not i else bev["supplement_depth"].get(c["cam_key"])
        for row in v.get("roofs",[]):
            p = measured_patch(row,c,field)
            if p is not None:
                if i:
                    additional.append(p)
                else:
                    primary[row["id"]] = p
    return primary,additional


def trimmed_neighbor(building, obstacle):
    """Keep a separate attached wing when a measured roof overlaps one side of its footprint."""
    from layout_fit import GAP
    original = np.array(building["footprint_xz"])
    choices = []
    for axis in (0,1):
        p = np.roll(original,axis,axis=0)
        for sign in (-1,1):
            for fraction in (.96,.90,.84,.78,.72,.66,.60,.54,.48,.42):
                q = p.copy()
                fixed, moving = ((0,3),(1,2)) if sign>0 else ((1,2),(0,3))
                for a,b in zip(fixed,moving):
                    q[b] = p[a]+(p[b]-p[a])*fraction
                poly = Polygon(q)
                if poly.area<16. or min(plan_params(q)[1])<3.1:
                    break
                if poly.distance(obstacle)>=GAP+.002:
                    choices.append((fraction,np.roll(q,-axis,axis=0).round(6)))
                    break
    return max(choices,key=lambda x:x[0]) if choices else None


def consolidate(buildings, links, record, additional, road, cars, sheds, trees):
    """Join fragments only when another measured image covers the whole roof."""
    from vehicle_evidence import _footprint
    from layout_fit import GAP
    obstacles = [Polygon(road[k]).buffer(0) for k in ("road_polygon_xz","road_apron_polygon_xz") if road.get(k)]
    obstacles += [Polygon(b["footprint_xz"]) for b in sheds]
    obstacles += [Polygon(_footprint(np.asarray(c["xz"]), c["yaw_rad"], .10)) for c in cars]
    obstacles += [Point(t["xz"]).buffer(.4) for t in trees]
    blocked = unary_union(obstacles)
    joined = []
    for patch in sorted(additional,key=lambda x:-x["area"]):
        if patch["score"]<.30 or patch["area"]<60:
            continue
        target = Polygon(patch["rect"])
        parts, other = [], []
        for b in buildings:
            p = Polygon(b["footprint_xz"])
            overlap = target.intersection(p).area
            if (overlap > .50*p.area and p.area < .83*target.area and
                    not set(links.get(b["id"],{}))-{"id","score","polygon"}):
                parts.append((overlap,b))
            else:
                other.append((b,p))
        if len(parts)<2 or sum(k for k,_ in parts)<.31*target.area:
            continue
        sample = patch["points"]
        # Reject visually merged rows separated by a gap in the measured depth.
        center,dims,theta = plan_params(patch["rect"])
        x = ((sample[:,::2]-center) @ np.array([math.cos(theta),math.sin(theta)])) / dims[0]
        hist = np.histogram(x,bins=12,range=(-.5,.5))[0]
        if np.min(hist) < max(3, np.median(hist)*.065):
            continue
        possibilities = []
        for factors in ((1.,1.),(.96,.96),(.9,1.),(.84,1.),(.92,.84),(.8,.86)):
            rect = rectangle(center,dims*factors,theta)
            p = Polygon(rect)
            if not blocked.is_empty and p.distance(blocked)<.14:
                continue
            trims = []
            for b,q in other:
                if p.distance(q)>=GAP+.002:
                    continue
                if set(links.get(b["id"],{}))-{"id","score","polygon"}:
                    break
                cut = trimmed_neighbor(b,p)
                if cut is None:
                    break
                trims.append((b,cut))
            else:
                score = p.area - .45*sum(Polygon(b["footprint_xz"]).area*(1-fraction)
                                         for b,(fraction,_) in trims)
                possibilities.append((score,rect,trims))
        if not possibilities:
            continue
        _,shape,trims = max(possibilities,key=lambda q:q[0])
        for b,(_,rect) in trims:
            before = b["footprint_xz"]
            b["footprint_xz"] = rect.tolist()
            b["points_3d"] = [[float(x),b["height_m"],float(z)] for x,z in rect]
            record["changed"][b["id"]] = dict(method="measured_adjacent_roof",old=before,new=rect.tolist())
        leader = max(parts,key=lambda pair:pair[0])[1]
        q = aligned(shape,np.asarray(leader["footprint_xz"])).round(6)
        removed = []
        for _, b in parts:
            if b is leader:
                continue
            buildings.remove(b)
            removed.append(b["id"])
            record["assignment"].pop(b["id"],None)
            dropped = links.pop(b["id"],None)
            if dropped:
                record["unmatched"].append(dropped["id"])
        old = leader["footprint_xz"]
        leader["footprint_xz"] = q.tolist()
        leader["points_3d"] = [[float(x),leader["height_m"],float(z)] for x,z in q]
        joined.append(dict(building=leader["id"],absorbed=removed,source=patch["camera"],region=patch["id"],
                           trimmed_neighbors=[b["id"] for b,_ in trims],
                           previous=old,measured_vertices=len(sample)))
    return joined


def refine(buildings, links, record, primary, additional, bev, road, cars, sheds, trees):
    from scipy.spatial import cKDTree
    if "stereo_cloud" not in bev:
        return
    record["joined"] = consolidate(buildings,links,record,additional,road,cars,sheds,trees)
    cloud = bev.pop("stereo_cloud")
    tree = cKDTree(cloud["xyz"][:,::2])
    profiles = []
    for b in buildings:
        row = links.get(b["id"],{})
        result=adjust_profile(b,row,primary.get(row.get("id")),tree,cloud)
        if result:
            profiles.append(result)
    record["stereo_profiles"] = profiles
    return cloud
