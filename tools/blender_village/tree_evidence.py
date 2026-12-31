"""Conservative reconstruction of individually detected tree crowns, in calibrated world space."""
from __future__ import annotations

import numpy as np


def estimate_crown(row, eye, r_cw, intrinsics, image_size):
    """Intersect the likely trunk contact with the ground and infer the crown's scale."""
    x0, y0, x1, y1, score = row
    width, height = image_size
    if (score < .25 or min(x1-x0,y1-y0) < 10 or y1 >= height - 1
            or min(x0,y0,width-x1) < 1 or not .35 < (x1-x0)/(y1-y0) < 2.0):
        return None
    center = (x0+x1)*.5
    foot = y1 - (y1-y0)*.08
    ray = np.linalg.solve(intrinsics, [center,foot,1.]) @ r_cw
    if ray[1] >= -.1 or eye[1] <= 2.:
        return None
    depth = -eye[1]/ray[1]
    base = eye + ray*depth
    crown_diameter = (x1-x0)*depth / intrinsics[0,0]
    if not 1.7 <= crown_diameter <= 14.:
        return None
    # A high angle sees the far edge of the crown above the actual highest branch.
    tip = y0 + min(.24*(y1-y0), .37*(x1-x0)*abs(r_cw[2,1]))
    v = (tip-intrinsics[1,2])/intrinsics[1,1]
    dy = r_cw[1,1] - v*r_cw[2,1]
    if dy > -.15:
        return None
    h = (tip-foot)*depth/(intrinsics[1,1]*dy)
    if not 2.2 <= h <= 19. or not .60 < h/crown_diameter < 4.:
        return None
    return base[[0,2]], min(h,15.), min(.45*crown_diameter,5.2)


def add_observed_trees(bev, rows, pose, intrinsics, image_size, geometry, trees, shrubs, cars, road, walls):
    """Retain source-aligned trees when an open 3D footprint is supported by the photo."""
    from shapely.geometry import LineString, Point, Polygon
    obstacles = [Polygon(b["footprint_xz"]) for b in geometry]
    obstacles += [Polygon(road[k]) for k in ("road_polygon_xz","road_apron_polygon_xz") if road.get(k)]
    obstacles += [LineString([w["a_xz"], w["b_xz"]]) for w in walls]
    obstacles += [Point(c["xz"]).buffer(2.5) for c in cars]
    eye = np.asarray(pose["eye_w"])
    rotation = np.asarray(pose["r_cw"])
    x0,x1,z0,z1 = bev["bounds_xz"]
    totals = dict(candidates=len(rows), weak_or_unscaled=0, outside=0, obstructed=0,
                  duplicate=0, placed=0)
    for row in sorted(rows, key=lambda row: row[4], reverse=True):
        guess = estimate_crown(row, eye, rotation, intrinsics, image_size)
        if guess is None:
            totals["weak_or_unscaled"] += 1
            continue
        xz, height, radius = guess
        x,z = xz
        if not (x0+radius < x < x1-radius and z0+radius < z < z1-radius):
            totals["outside"] += 1
            continue
        point = Point(xz)
        gap = min((shape.distance(point) for shape in obstacles), default=radius+1.)
        if gap < max(.95, radius*.56):
            totals["obstructed"] += 1
            continue
        radius = min(radius, gap-.16)
        if any(np.linalg.norm(np.array(t["xz"])-xz)< .90*(t['radius_m']+radius) for t in trees):
            totals["duplicate"] += 1
            continue
        trees.append(dict(id=f"tree_{len(trees):03d}", source_box=row[:4], confidence=float(row[-1]),
                          xz=xz.round(3).tolist(), height_m=round(float(height),2), radius_m=round(float(radius),2),
                          species="poplar" if height>2.8*radius else "broadleaf"))
        shrubs[:] = [p for p in shrubs if np.linalg.norm(np.array(p["xz"])-xz)>p['radius_m']+.32]
        totals["placed"] += 1
    return totals
