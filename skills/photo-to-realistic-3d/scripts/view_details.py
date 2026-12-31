"""Transfer observations through measured camera geometry, never by attaching an image plane."""
from __future__ import annotations

from dataclasses import asdict
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely import STRtree

from details import wall_projection
from projection import region_mask
from facade_geometry import wall_openings


def rectified_observation(poly, uv, length, height):
    local = np.float32([[0,0], [length,0], [length,height], [0,height]])
    matrix = cv2.getPerspectiveTransform(np.float32(uv), local)
    p = cv2.perspectiveTransform(np.float32(poly.exterior.coords).reshape(-1,1,2),matrix).reshape(-1,2)
    x0,y0 = p.min(axis=0)
    x1,y1 = p.max(axis=0)
    return tuple(float(t) for t in ((x0+x1)*.5, y0, x1-x0, y1-y0))


def install_opening(building, i, kind, coords, source):
    """Replace only intersecting rule-based windows. Measurements have precedence over hypotheses."""
    wall = building["walls"][i]
    if wall.get("opening_evidence") == "reviewed" or wall["role"] == "party_wall":
        return False
    x, base, width, h = coords
    length = float(np.linalg.norm(np.subtract(building["footprint_xz"][i],building["footprint_xz"][(i+1)%4])))
    height = building["points_3d"][i][1]
    if not np.isfinite(coords).all():
        return False
    if kind in ("door","shutter"):
        if not (-.25 <= base < .62 and 1.4<h+base<3.6 and .65<width<(6. if kind=="shutter" else 2.1)):
            return False
        h, base = h+base-.10, .10
    elif not (.34<base and .38<width<3.6 and .43<h<2.6):
        return False
    depth = {"window": .145,"door": .19,"shutter": .15}[kind]
    proposed = dict(kind=kind, x=round(x,3), bottom=round(base,3), height=round(h,3),
                    width=round(width,3), depth=depth)
    previous = wall.get("apertures")
    profile = wall_openings(building,i,length,height)
    remaining = []
    for opening in profile:
        if (abs(opening.x-x) < (opening.width+width)/2+.14 and
                min(opening.bottom+opening.height,base+h)>max(base,opening.bottom)-.12):
            if (any(abs(q["x"]-opening.x)<.002 and abs(q["bottom"]-opening.bottom)<.002
                    for q in wall.get("registered_openings", [])) or
                    (kind == "window" and opening.kind in ("door","shutter"))):
                return False
            continue
        remaining.append(asdict(opening))
    wall["apertures"] = remaining+[proposed]
    try:
        holes = wall_openings(building,i,length,height)
        from photo3d_geometry import count_window_rows
        bands = [(o.bottom,o.bottom+o.height) for o in holes if o.kind=="window"]
        if count_window_rows(bands) > building["stories"]:
            raise ValueError("Does not agree with the number of storeys")
    except ValueError:
        if previous is None:
            wall.pop("apertures")
        else:
            wall["apertures"] = previous
        return False
    measured = dict(**proposed, camera=source["camera"], region=source["region"])
    wall.setdefault("registered_openings", []).append(measured)
    wall.setdefault("opening_evidence", []).append(dict(kind=kind,x=proposed["x"],evidence=source["region"],
                                                        camera=source["camera"]))
    return True


def fit_regions(buildings, view, camera, depth):
    """Require a near-frontal, unoccluded wall and confirm its distance from stereo when available."""
    patches, owners = [], []
    for building in buildings:
        for i,wall in enumerate(building["walls"]):
            if wall["role"] == "party_wall":
                continue
            frame = wall_projection(building,i,camera)
            if frame is None:
                continue
            uv, xyz = frame
            poly = Polygon(uv)
            if not poly.is_valid:
                continue
            patches.append(poly)
            owners.append((building,i,uv,xyz))
    tree = STRtree(patches)
    eye = -np.asarray(camera["r_cw"]).T @ camera["t_cw"]
    fitted = []
    for item in sorted(view.get("regions", []), key=lambda q:-q.get("score",1.)):
        kind = item["kind"]
        if kind not in ("door","shutter","window") or item.get("score",1.)<.34:
            continue
        poly = Polygon(item["polygon"])
        x,y = poly.centroid.coords[0]
        ray = np.array([(x-camera["cx"])/camera["fx"], (y-camera["cy"])/camera["fy"], 1.]) @ camera["r_cw"]
        hits = []
        for j in tree.query(poly):
            if not patches[j].covers(poly.centroid):
                continue
            b,i,uv,xyz = owners[j]
            n = np.array(b["walls"][i]["outward_xz"])
            distance = ((xyz[0]-eye)[[0,2]]@n) / min(-.0001, ray[[0,2]]@n)
            if distance > 1.:
                hits.append((distance,j))
        if not hits:
            continue
        distance,j = min(hits)
        if patches[j].intersection(poly).area < .84*poly.area:
            continue
        if depth is not None:
            xx,yy = int(round(x)),int(round(y))
            patch = depth[max(0,yy-3):yy+4,max(0,xx-3):xx+4]
            measured = patch[patch>0]
            if len(measured)<6 or abs(float(np.median(measured))-distance)>1.6:
                continue
        b,i,uv,xyz = owners[j]
        length = float(np.linalg.norm(xyz[1]-xyz[0]))
        coords = rectified_observation(poly, uv, length, b["points_3d"][i][1])
        src = dict(region=item["id"], camera=camera["cam_key"])
        if install_opening(b,i,kind,coords,src):
            fitted.append(dict(**src, building=b["id"], edge=i, kind=kind))
    return fitted


def registered_details(buildings, survey, cameras, extra_depth):
    fitted, masks = [], {}
    for view,c in zip(survey["views"],cameras):
        if c["holdout"] or not (view.get("regions") or view.get("roofs")):
            continue
        key = c["cam_key"]
        ignored = {"car","road","window","door","tree","solar_panel","pole","shutter","exclude","sign"}
        masks["exclude_"+key] = region_mask(view.get("regions",[]),view["size"],ignored)
        if view.get("roofs"):
            masks["roof_"+key] = region_mask([{**r,"kind":"roof"} for r in view["roofs"]],view["size"],{"roof"})
        if view["provenance"] == "photo":
            fitted.extend(fit_regions(buildings,view,c,extra_depth.get(key)))
    return fitted, masks
