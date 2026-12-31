"""Validated image-space constraints. Never import geometry, executable content or model paths from a survey."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil

from photo3d_geometry import sha
from stages import save

FORMAT = "photo3d-survey/1"
MAX_SUPPLEMENTAL = 18
ROOFS = {"terracotta_tile", "slate_roof", "concrete_roof", "corrugated_blue", "corrugated_silver"}
WALLS = {"plaster_grey", "plaster_white", "plaster_warm", "red_brick"}
REGIONS = {"window", "door", "wall", "solar_panel", "tree", "road", "sign", "exclude",
           "car", "shutter", "pole"}


def number(x, lo, hi):
    if type(x) not in (float, int) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"Invalid number, expected {lo}..{hi}")
    return x


def point(pt, size):
    if not isinstance(pt, list) or len(pt) != 2:
        raise ValueError("Expected a pixel pair")
    return [number(v, 0, bound) for v, bound in zip(pt, size)]


def identifier(key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", key):
        raise ValueError("Expected an ID of up to 48 letters, digits, hyphens or underscores")
    return key


def template(photo, labels=None, source="reviewed"):
    from PIL import Image
    with Image.open(photo) as image:
        size = list(image.size)
    rows = [] if labels is None else json.loads(labels.read_text("utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("Supply an explicit list of roof outlines")
    roofs = []
    for i, row in enumerate(rows):
        if isinstance(row, list):
            row = {"polygon": row}
        # Project import intentionally discards all unrelated shape, material and layout fields.
        if "roof_uv" in row or "roof" in row:
            row = dict(id=row.get("id", f"roof-{i+1}"), polygon=row.get("roof_uv", row.get("roof")))
        roofs.append({"id": f"roof-{i+1}", **row})
    data = dict(format=FORMAT, source_sha256=sha(photo), size=size, source=source,
                roofs=roofs, regions=[], views=[])
    validate(data, photo)
    return data


def combine_capture(photo, capture, masks, destination, extra=()):
    """Join the rectified capture and primary photo masks without changing any camera or label."""
    if capture.parent.resolve() != destination.parent.resolve():
        raise ValueError("Keep the new survey next to the capture so photo paths remain valid")
    base = validate(json.loads(capture.read_text("utf-8-sig")), photo)
    seen = validate(json.loads(masks.read_text("utf-8-sig")), photo)
    if not base["views"] or base["regions"] or base["roofs"] or "detector" in base:
        raise ValueError("Expected a capture with views but no primary labels")
    if seen["views"] or "calibration" in seen:
        raise ValueError("Provide the primary photo labels separately from the camera data")
    joined = dict(base,source=seen["source"],roofs=seen["roofs"],regions=seen["regions"])
    if "detector" in seen:
        joined["detector"] = seen["detector"]
    attached = set()
    for key, filename in extra:
        matched = [v for v in joined["views"] if key in (v["id"],v["file"])]
        if (len(matched)!=1 or matched[0]["role"]!="fit" or matched[0]["id"] in attached):
            raise ValueError("Provide one mask per unique fit view ID or rectified filename. Holdouts are not eligible.")
        view = matched[0]
        path = (capture.parent / view["file"]).resolve()
        if not path.is_relative_to(capture.parent.resolve()) or sha(path)!=view["sha256"]:
            raise ValueError("Unexpected fit photograph")
        records = validate(json.loads(Path(filename).read_text("utf-8-sig")),path)
        if records["views"] or "calibration" in records:
            raise ValueError("Fit-view mask input must contain image regions only")
        view["regions"] = records["regions"]
        view["roofs"] = [{k:v for k,v in r.items() if k in ("id","polygon","score")} for r in records["roofs"]]
        attached.add(view["id"])
    return validate(joined,photo)


def check_overrides(row):
    if "building" in row:
        identifier(row["building"])
    for key, lo, hi in [("height_m", 2.4, 24), ("ridge_rise", 0, 6), ("stories", 1, 3)]:
        if key in row:
            number(row[key], lo, hi)
    if "stories" in row and type(row["stories"]) is not int:
        raise ValueError("stories must be an integer")
    for k, catalog in (("roof_swatch", ROOFS), ("wall_swatch", WALLS)):
        if k in row and row[k] not in catalog:
            raise ValueError(f"Unknown {k}")
    walls = row.get("facades", [])
    if not isinstance(walls, list) or len(walls) > 4:
        raise ValueError("Expected up to four facade overrides")
    used = set()
    for wall in walls:
        if not isinstance(wall, dict) or set(wall) - {"edge", "swatch", "openings"}:
            raise ValueError("Unknown facade override")
        edge = wall.get("edge")
        if type(edge) is not int or edge not in range(4) or edge in used:
            raise ValueError("Expected a distinct edge in 0..3")
        used.add(edge)
        if wall.get("swatch", "plaster_grey") not in WALLS:
            raise ValueError("Unknown wall finish")
        holes = wall.get("openings", [])
        if not isinstance(holes, list) or len(holes) > 64:
            raise ValueError("Invalid opening list")
        for h in holes:
            if not isinstance(h, dict) or h.get("kind") not in ("door", "window", "shutter"):
                raise ValueError("Unknown opening")
            for k in ("x", "sill", "width", "height"):
                number(h.get(k), .02, 100)


def validate(data, photo):
    from PIL import Image
    with Image.open(photo) as image:
        size = list(image.size)
    if (not isinstance(data, dict) or data.get("format") != FORMAT or
            data.get("size") != size or data.get("source_sha256") != sha(photo)):
        raise ValueError("Survey does not match the exact photograph, size or schema")
    return validate_annotations(data, size)


def validate_annotations(data, size):
    """Validate polygon constraints against the dimensions of an already bound survey."""
    from shapely.geometry import Polygon
    if data.get("source") not in ("machine", "reviewed", "project"):
        raise ValueError("Declare survey source: machine, reviewed or project")
    if set(data) - {"format", "source_sha256", "size", "source", "roofs", "regions", "views", "detector", "calibration", "revisits"}:
        raise ValueError("Unknown survey fields")
    ids, locked = set(), set()
    for k, maximum in (("roofs", 800), ("regions", 6000), ("views", MAX_SUPPLEMENTAL)):
        rows = data.setdefault(k, [])
        if not isinstance(rows, list) or len(rows) > maximum:
            raise ValueError(f"Invalid number of {k}")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Expected survey records")
            key = identifier(row.get("id"))
            if key in ids:
                raise ValueError("Duplicate survey ID: " + key)
            ids.add(key)
            if k == "views":
                continue
            number(row.get("score", 1.), 0., 1.)
            ring = row.get("polygon")
            if not isinstance(ring, list) or not 3 <= len(ring) <= 128:
                raise ValueError("Invalid exterior ring: " + key)
            shape = Polygon([point(p, size) for p in ring])
            if not shape.is_valid or shape.area < (12 if k == "roofs" else 1):
                raise ValueError(f"Invalid or tiny {k} polygon: {key}")
            allowed = {"id", "polygon", "score"}
            if k == "regions":
                allowed.add("kind")
                if row.get("kind") not in REGIONS:
                    raise ValueError("Unknown region type")
            elif data["source"] != "machine":
                allowed.update(("building", "height_m", "ridge_rise", "stories", "roof_swatch", "wall_swatch", "facades"))
                check_overrides(row)
                if "building" in row:
                    if row["building"] in locked:
                        raise ValueError("Repeated building override")
                    locked.add(row["building"])
            if set(row) - allowed:
                raise ValueError(f"Unknown or disallowed {k} field on {key}")
    return data


def prepare(path, photo, folder):
    """Copy only declared photographs. Reject duplicate pixels even when the file encoding differs."""
    from PIL import Image
    import hashlib
    data = validate(json.loads(path.read_text("utf-8-sig")), photo) if path else template(photo)
    if not path:
        data["source"] = "none"
    def signature(p):
        with Image.open(p) as im:
            return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    hashes = {signature(photo)}
    for i, v in enumerate(data["views"]):
        if (v.get("role") not in ("fit", "holdout") or not isinstance(v.get("file"), str) or
                v.get("provenance") not in ("photo","synthetic") or
                set(v) - {"id", "file", "sha256", "role", "provenance", "intrinsics", "control", "check", "calibration", "regions", "roofs"}):
            raise ValueError("Declare supplementary photo role, calibration points and source hash")
        f = (path.parent / v["file"]).resolve()
        if not f.is_relative_to(path.parent.resolve()) or not f.is_file() or sha(f) != v.get("sha256"):
            raise ValueError("Supplementary photo changed or outside the survey directory")
        with Image.open(f) as image:
            if image.format not in ("JPEG", "PNG") or min(image.size) < 128:
                raise ValueError("Use full-size JPEG or PNG images")
            v["size"] = list(image.size)
            ext = ".png" if image.format == "PNG" else ".jpg"
        if "regions" in v or "roofs" in v:
            if v["role"] != "fit":
                raise ValueError("Holdouts are for independent inspection only")
            validate(dict(format=FORMAT,source_sha256=v["sha256"],size=v["size"],source="machine",
                          regions=v.get("regions",[]),roofs=v.get("roofs",[])), f)
        if ("calibration" in v) != ("calibration" in data):
            raise ValueError("Do not mix calibrated tracks and manual control points")
        digest = signature(f)
        if digest in hashes:
            raise ValueError("Reused image in fit or holdout evidence")
        hashes.add(digest)
        v["file"] = f"survey_{i:02d}{ext}"
        shutil.copyfile(f, folder / v["file"])
        if sha(folder / v["file"]) != v["sha256"]:
            raise ValueError("View changed during copy")
    if "calibration" in data:
        from metric_pose import verify_capture
        verify_capture(data)
    if "revisits" in data:
        from capture_revisits import stage
        stage(data,path.parent,folder,hashes)
    save(folder / "survey.json", data)
    return data


def register_views(survey, folder, reference, depth):
    """Fit a pinhole pose without ever using the independent check points for estimation."""
    if "calibration" in survey:
        from metric_pose import camera_records
        return camera_records(survey, folder)
    import numpy as np
    import cv2
    from blender_bridge_addon import colmap_pose_to_blender_matrix, colmap_intrinsics_to_blender_camera
    r0, t0 = np.asarray(reference["r_cw"]), np.asarray(reference["t_cw"])
    cameras = []
    for index, row in enumerate(survey.get("views", [])):
        w, h = row["size"]
        intr = row.get("intrinsics")
        if not isinstance(intr, list) or len(intr) != 4:
            raise ValueError("Expected [fx, fy, cx, cy] in pixels")
        fx, fy = [number(v, .1*max(w, h), 20*max(w, h)) for v in intr[:2]]
        cx, cy = point(intr[2:], [w, h])
        k = np.asarray([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        def pairs(items, minimum):
            if not isinstance(items, list) or not minimum <= len(items) <= 2048:
                raise ValueError(f"Need {minimum} distinct camera correspondences")
            xyz, uv = [], []
            for pair in items:
                uv.append(point(pair["pixel"], [w, h]))
                if "world" in pair and "reference" not in pair:
                    if len(pair["world"]) != 3:
                        raise ValueError("Expected X,Y,Z")
                    xyz.append([number(t, -10000, 10000) for t in pair["world"]])
                elif "reference" in pair and "world" not in pair:
                    x, y = point(pair["reference"], [depth.shape[1]-1, depth.shape[0]-1])
                    z = number(float(depth[round(y), round(x)]), .1, 10000.)
                    ray = [(x-reference["cx"])/reference["fx"], (y-reference["cy"])/reference["fy"], 1.]
                    xyz.append((r0.T @ (z*np.array(ray)-t0)).tolist())
                else:
                    raise ValueError("Choose exactly one source for each 3D control")
            return np.asarray(xyz, np.float64), np.asarray(uv, np.float64)
        pts, image = pairs(row.get("control"), 6)
        check, targets = pairs(row.get("check"), 3)
        for a in (np.vstack([pts, check]), np.vstack([image, targets])):
            if len(np.unique(a.round(3), axis=0)) != len(a):
                raise ValueError("Camera controls overlap independent check points")
        limit = max(3., .006*max(w, h))
        if cv2.contourArea(cv2.convexHull(image.astype(np.float32))) < .025*w*h:
            raise ValueError("Camera anchors cover too little image area")
        ok, rv, tv, inliers = cv2.solvePnPRansac(pts, image, k, None, iterationsCount=500,
                                                 reprojectionError=limit, confidence=.999)
        if not ok or inliers is None or len(inliers) < max(6, .65*len(pts)):
            raise ValueError("Cannot establish supplementary camera: " + row["id"])
        idx = inliers.ravel()
        rv, tv = cv2.solvePnPRefineLM(pts[idx], image[idx], k, None, rv, tv)
        r, t = cv2.Rodrigues(rv)[0], tv.ravel()
        err = np.linalg.norm(cv2.projectPoints(check, rv, tv, k, None)[0].reshape(-1, 2)-targets, axis=1)
        if (not np.isfinite(err).all() or np.median(err) > limit or err.max() > 2.*limit or
                np.min((np.vstack([pts[idx], check]) @ r.T + t)[:, 2]) <= .2):
            raise ValueError("Independent projection check failed: " + row["id"])
        eye, _, matrix = colmap_pose_to_blender_matrix(r.tolist(), t.tolist())
        holdout = row["role"] == "holdout"
        cameras.append(dict(cam_key=f"survey_{index:02d}", source_clip="survey", survey_view=True,
                            provenance=row["provenance"],
                            survey_id=row["id"], image_path=str((folder / row["file"]).resolve()),
                            width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy,
                            r_cw=r.tolist(), t_cw=t.tolist(), blender_eye=list(eye), blender_mat4=matrix,
                            blender_intrinsics=colmap_intrinsics_to_blender_camera(fx, fy, cx, cy, w, h),
                            gain_rgb=[1., 1., 1.], watermark_box=[1., 1., 1., 1.],
                            allow_facade_bake=not holdout, holdout=holdout, priority=0. if holdout else 1.6,
                            registration=dict(inliers=len(idx), checks=len(err), median_px=round(float(np.median(err)), 4),
                                              max_px=round(float(err.max()), 4))))
    return cameras
