"""Convert thin upright masks to physical, obstruction-checked street poles. Never guess cable routes."""
from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from projection import project, unproject_to_height


def poles(regions, camera, buildings, road, cars, trees, bounds):
    from vehicle_evidence import _footprint
    records = [q for q in regions if q["kind"]=="pole"]
    if not records:
        return []
    x0,x1,z0,z1 = bounds
    excluded = [Polygon(b["footprint_xz"]).buffer(.45) for b in buildings]
    if road.get("detected"):
        excluded.append(Polygon(road["road_polygon_xz"]).buffer(.18))
    excluded.extend(Polygon(_footprint(np.asarray(c["xz"]),c["yaw_rad"],.25)) for c in cars)
    excluded.extend(Point(t["xz"]).buffer(.5) for t in trees)
    obstacles = unary_union(excluded)
    accepted = []
    for row in sorted(records,key=lambda r:-r.get("score",1.)):
        p = np.asarray(row["polygon"],float)
        x,y = p.T
        h = np.ptp(y)
        if (h<23 or h<3.*np.ptp(x) or row.get("score",1.)<.25 or
                min(y)<2 or max(y)>camera["height"]-3):
            continue
        # Use end caps of a narrow actual mask, not the centre of its detection box.
        base = [np.median(x[y>=max(y)-.08*h]),max(y)]
        tip = np.array([np.median(x[y<=min(y)+.08*h]),min(y)])
        back = unproject_to_height([base],camera,0.)
        if back is None:
            continue
        u,v = back[0]
        if not (x0<=u<=x1 and z0<=v<=z1) or obstacles.intersects(Point(u,v)):
            continue
        heights = np.arange(2.5,19.,.05)
        xyz = np.column_stack((np.full_like(heights,u),heights,np.full_like(heights,v)))
        uv,z = project(xyz,camera)
        err = np.linalg.norm(uv-tip,axis=1)
        idx = err.argmin()
        if err[idx]>max(5., h*.11) or z[idx]<2.:
            continue
        if any(np.linalg.norm(back[0]-old["xz"])<3.2 or
               abs(old["base_pixel"][0]-base[0])<.11*h and abs(old["base_pixel"][1]-base[1])<.40*h
               for old in accepted):
            continue
        accepted.append(dict(id=row["id"], xz=back[0].round(4).tolist(), base_pixel=list(map(float,base)),
                             height_m=round(float(heights[idx]),2), reprojection_px=round(float(err[idx]),2),
                             score=row.get("score",1.)))
    return accepted


def clear_kerbs(segments, street):
    """Discard weak inferred kerb fragments that cross the measured carriageway."""
    if not street:
        return segments, []
    center = LineString(street["centers"])
    keep, removed = [], []
    for row in segments:
        line = LineString([row["a_xz"],row["b_xz"]])
        if row["kind"]=="kerb" and center.distance(line)<street["half_width_m"]-.25:
            removed.append(row)
        else:
            keep.append(row)
    return keep, removed
