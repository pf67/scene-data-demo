"""Group raw machine roof pieces using the primary stereopair. No built geometry or evaluation images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from shapely.geometry import Polygon


def sample_height(poly, depth, camera):
    """Robust height interval of a polygon, measured in the primary stereo image."""
    x0, y0, x1, y1 = np.rint(poly.bounds).astype(int)
    x1, y1 = min(depth.shape[1]-1, x1), min(depth.shape[0]-1, y1)
    mask = np.zeros((y1-y0+1, x1-x0+1), np.uint8)
    ring = np.rint(poly.exterior.coords).astype(np.int32)-[x0,y0]
    cv2.fillPoly(mask, [ring.astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((3,3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    y, x = np.where((mask > 0) & (depth[y0:y1+1, x0:x1+1] > 0.))
    if len(x) < max(48, .25 * mask.sum()):
        return None
    x, y = x+x0, y+y0
    fx, fy, cx, cy = camera["intrinsics"]
    rays = np.column_stack([(x-cx)/fx, (y-cy)/fy, np.ones(len(x))])
    heights = (rays*depth[y, x, None] - camera["translation"]) @ np.asarray(camera["rotation"])[:, 1]
    return np.percentile(heights, [10.,50.,90.]).round(3).tolist()


def group_rows(rows, depth, camera):
    """Keep neighbouring homes separate. Only embedded masks or small attached roof pieces can join."""
    shapes = [Polygon(row["polygon"]) for row in rows]
    heights = [sample_height(p, depth, camera) for p in shapes]
    h, w = depth.shape
    gap = max(1., .002*max(w,h))
    dropped, representatives, joins = [], [], []
    order = sorted(range(len(rows)), key=lambda i: -shapes[i].area)
    for i in order:
        p, z = shapes[i], heights[i]
        a,b,c,d = p.bounds
        clipped = min(a,b,w-1-c,h-1-d) <= 1.
        if (z is None and clipped) or (z is not None and z[2] < 1.8):
            dropped.append(dict(id=rows[i]["id"], reason="clipped_unmeasured" if z is None else "ground",
                                height_interval=z))
            continue
        options = []
        for parent in representatives:
            q, other = shapes[parent], heights[parent]
            if z is None or other is None or min(z[1],other[1]) < 2.2 or p.distance(q) > gap:
                continue
            overlap = p.intersection(q).area / p.area
            # A new floor or a separate wing must not be absorbed merely because a mask touches it.
            common = min(z[2], other[2]) - max(z[0], other[0])
            if common < -.25 or abs(z[1]-other[1]) > 1.65:
                continue
            partial = p.area < .13*q.area and p.buffer(gap).intersection(q.buffer(gap)).area > .04*p.area
            embedded = overlap > .27 and p.area < .85*q.area
            if not (partial or embedded):
                continue
            union = p.union(q).buffer(gap).buffer(-gap)
            if (union.geom_type != "Polygon" or not union.is_valid or
                    union.area < .7*union.convex_hull.area or union.area > 1.06*(p.area+q.area)):
                continue
            union = union.simplify(.3*gap)
            if len(union.exterior.coords) > 129 or not union.is_valid or len(union.interiors):
                continue
            options.append((overlap, parent, union))
        if not options:
            representatives.append(i)
            continue
        _, parent, shapes[parent] = max(options, key=lambda opt:opt[0])
        joins.append(dict(part=rows[i]["id"], parent=rows[parent]["id"],
                          height_interval=z, parent_interval=heights[parent]))
    joined = {r["parent"] for r in joins}
    result = []
    for i in sorted(representatives):
        row = rows[i]
        if row["id"] in joined:
            ring = np.asarray(shapes[i].exterior.coords[:-1]).round(3).clip([0,0],[w-1,h-1])
            if not Polygon(ring).is_valid:
                raise ValueError("Unable to retain a valid exterior ring after joining")
            row = dict(row, polygon=ring.tolist())
        result.append(row)
    if not result:
        raise ValueError("No supported roof remains. Preserve the input and request new evidence.")
    return result, dict(raw=rows, joined=joins, set_aside=dropped)


def assemble(photo, survey, out):
    from photo3d_geometry import sha
    from stereo_capture import prepare as cameras, stereo_map, stereo_pairs, view_depth
    from survey import prepare, validate
    if out.exists() or out.parent.resolve() != survey.parent.resolve():
        raise ValueError("Write a new survey next to the input")
    src = json.loads(survey.read_text("utf-8-sig"))
    if (src.get("source") != "machine" or not src.get("calibration") or not src.get("roofs") or
            "roof_intake" in (src.get("detector") or {})):
        raise ValueError("Supply the original calibrated machine masks, before any grouping")
    if any(v.get("provenance") != "photo" for v in src["views"] if v["role"] == "fit"):
        raise ValueError("Use real photographs for stereo measurements")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        data = prepare(survey, photo, path)
        shutil.copyfile(photo, path/"ref_clean.png")
        views = cameras(path, data)
        clouds, pairs = [], []
        for i, j in stereo_pairs(views):
            if i != 0:
                continue
            result = stereo_map(views[i], views[j])
            if result is not None:
                clouds.append(result[0])
                pairs.append([i,j])
        if not clouds:
            raise ValueError("No reliable primary stereopair. Leave the original survey unchanged.")
        depth = view_depth(np.vstack(clouds), views[0])
    grouped, intake = group_rows(src["roofs"], depth, src["calibration"])
    intake.update(source_sha256=sha(survey), pairs=pairs)
    detector = dict(src.get("detector") or {}, roof_intake=intake)
    result = validate(dict(src, roofs=grouped, detector=detector), photo)
    with out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(len(src["roofs"]), "raw,", len(intake["joined"]), "attached,", len(intake["set_aside"]),
          "set aside,", len(grouped), "retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("photo", "survey", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    assemble(args.photo, args.survey, args.out)
