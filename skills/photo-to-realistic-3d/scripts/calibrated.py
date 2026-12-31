"""Convert a metric Z-up COLMAP text capture to a photo3d survey. No point cloud or mesh is imported."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from photo3d_geometry import sha
from survey import MAX_SUPPLEMENTAL, template


def camera_table(file):
    table = {}
    models = {"PINHOLE": 4, "SIMPLE_PINHOLE": 3, "SIMPLE_RADIAL": 4,
              "RADIAL": 5, "OPENCV": 8, "FULL_OPENCV": 12}
    for line in file.read_text("utf8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, model, w, h, *params = line.split()
        if model not in models:
            continue
        if key in table or len(params) != models[model]:
            raise ValueError("Inconsistent camera parameter table")
        values = [float(t) for t in params]
        if model.startswith("SIMPLE_") or model == "RADIAL":
            values.insert(0, values[0])
        fx, fy, cx, cy, *dist = values
        if (not np.isfinite(values).all() or not 128 <= min(int(w), int(h)) or
                int(w)*int(h) > 80_000_000 or min(fx, fy) < .1*max(int(w), int(h))):
            raise ValueError("Invalid lens or resolution")
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        table[key] = (int(w), int(h), k, np.array(dist+[0.]*(8-len(dist))))
    return table


def extrinsics(file, requested, scale):
    table = {}
    lines = iter(file.read_text("utf8").splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split(maxsplit=9)
        next(lines, None)  # feature tracks are deliberately ignored
        if len(fields) != 10:
            raise ValueError("Expected image pose followed by a point line")
        name = fields[-1]
        if name not in requested:
            continue
        q = [float(fields[i]) for i in (2,3,4,1)]
        t = np.asarray(fields[5:8], float) * scale
        if name in table or not np.isfinite(t).all() or not abs(np.linalg.norm(q)-1.) < .001:
            raise ValueError("Invalid or repeated camera pose")
        r = Rotation.from_quat(q).as_matrix()
        table[name] = dict(camera=fields[8], r=r, t=t, eye=-r.T@t)
    if set(requested) != set(table):
        raise ValueError("Not in images.txt: "+", ".join(sorted(set(requested)-set(table))))
    return table


def normalize(source, camera, long_edge, dest):
    """Use the original lens equation and a zero-border rectilinear output camera."""
    w, h, k, dist = camera
    stream = np.fromfile(source, np.uint8)
    image = cv2.imdecode(stream, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != (h, w):
        raise ValueError("Source resolution disagrees with camera record: "+source.name)
    scale = min(1., long_edge/max(w, h))
    out = round(w*scale), round(h*scale)
    new = k.copy()
    new[:2] *= scale
    if np.any(dist):
        new, _ = cv2.getOptimalNewCameraMatrix(k, dist, (w, h), 0., out)
    x, y = cv2.initUndistortRectifyMap(k, dist, None, new, out, cv2.CV_32FC1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid rectified camera")
    if scale < .75:
        image = cv2.GaussianBlur(image, (0,0), .4/scale)
    view = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if dest.exists():
        raise FileExistsError(dest)
    ok, data = cv2.imencode(".png", view)
    if not ok:
        raise ValueError("Cannot encode rectified image")
    with dest.open("xb") as f:
        f.write(data.tobytes())
    return new, cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)


def landmarks(grey):
    sift = cv2.SIFT_create(nfeatures=11500, contrastThreshold=.022, edgeThreshold=12)
    points, desc = sift.detectAndCompute(grey, None)
    if len(points) < 80:
        raise ValueError("Too few trackable image features")
    uv = np.array([p.pt for p in points])
    # SIFT can report the same location with multiple orientations.
    _, unique = np.unique(np.round(uv, 1), axis=0, return_index=True)
    desc = desc[unique]
    roots = np.sqrt(desc / np.maximum(1., desc.sum(axis=1, keepdims=True)))
    return uv[unique], np.ascontiguousarray(roots, np.float32)


def pair_matches(a, b):
    """Track indices in a to b. Require a unique descriptor match in each direction."""
    def nearest(x, y):
        candidates = y["matcher"].knnMatch(x["desc"], k=2)
        return {u.queryIdx:u.trainIdx for u, v in candidates if u.distance < .78*v.distance}
    forward, backward = nearest(a,b), nearest(b,a)
    return {p:q for p,q in forward.items() if backward.get(q) == p}


def triangulate(a, b, uv_a, uv_b):
    """Only a and b participate in the 3D measurement. A third photo may independently check it."""
    def matrix(cam):
        return cam["k"] @ np.column_stack((cam["r"], cam["t"]))
    xyz = cv2.triangulatePoints(matrix(a), matrix(b), uv_a.T, uv_b.T).T
    good = np.abs(xyz[:, 3]) > 1e-9
    p = xyz[:, :3]/np.where(good, xyz[:, 3], 1.)[:, None]
    for c, pix in ((a, uv_a), (b, uv_b)):
        x = (p @ c["r"].T + c["t"]) @ c["k"].T
        good &= (x[:, 2] > 2.) & (x[:, 2] < 1500.)
        xy = x[:, :2]/np.maximum(x[:, 2:], 1.e-6)
        good &= np.linalg.norm(xy-pix, axis=1) <= 1.8
    dirs = [p-c["eye"] for c in (a,b)]
    sin = np.linalg.norm(np.cross(*dirs),axis=1) / np.maximum(
        1e-6, np.linalg.norm(dirs[0], axis=1)*np.linalg.norm(dirs[1], axis=1))
    return p, good & (sin > .035)


def neighbors(views, key):
    target = views[key]
    pool = [j for j,c in enumerate(views) if j != key and c["role"] != "holdout"]
    def distance(j):
        other = views[j]
        return np.linalg.norm(target["eye"]-other["eye"])*(2.-target["r"][2]@other["r"][2])
    return sorted(pool, key=distance)


def camera_checks(views, key, matches):
    """Build validation tracks from other fit cameras. No scene point comes from a held-out photo."""
    target = views[key]
    points = {}
    def get(i, j):
        if (i,j) not in matches:
            a, b = sorted((i,j))
            pair = pair_matches(views[a], views[b])
            matches[a,b] = pair
            matches[b,a] = {v:k for k,v in pair.items()}
        return matches[i,j]
    for a, b in itertools.combinations(neighbors(views,key)[:4], 2):
        m1, m2 = get(key,a), get(key,b)
        pair = get(a,b)
        common = sorted(k for k,v in m1.items() if k in m2 and k not in points and pair.get(v) == m2[k])
        if len(common) < 3:
            continue
        uv_a = views[a]["uv"][[m1[j] for j in common]]
        uv_b = views[b]["uv"][[m2[j] for j in common]]
        xyz, keep = triangulate(views[a],views[b],uv_a,uv_b)
        for j, p, good in zip(common, xyz, keep):
            if good:
                points[j] = (target["uv"][j], p, a, b)
        if len(points) >= 220:
            break
    if len(points) < 12:
        raise ValueError(f"{target['name']}: only {len(points)} independent tracks. Include two nearer fit frames.")
    return list(points.values())


def camera_basis(reference, floor):
    """Place the optical axis' ground intercept at the origin; Y up, X to image right."""
    up = np.array([0., 0., 1.])
    axis = reference["r"][2]
    if not -.999 < axis[2] < -.12 or reference["eye"][2] < floor+4:
        raise ValueError("Reference must be an oblique, downward-looking aerial photo in a Z-up world")
    z = -(axis-up*axis[2])
    z /= np.linalg.norm(z)
    basis = np.column_stack((np.cross(up,z), up, z))
    origin = reference["eye"] + axis*((floor-reference["eye"][2])/axis[2])
    return basis, origin


def pose_record(c, tracks, basis, origin):
    k = c["k"]
    r = c["r"] @ basis
    t = c["r"] @ origin + c["t"]
    # Keep the fitted camera parameters fixed. Check landmarks never enter the pose solve.
    return dict(intrinsics=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                rotation=r.tolist(), translation=t.tolist(),
                tracks=[dict(pixel=uv.round(4).tolist(), world=((point-origin)@basis).round(6).tolist(),
                             pair=[a,b]) for uv,point,a,b in tracks[:1800]])


def infer_ground(views, checks):
    """Choose a substantial lower height cluster from fit-only triangulated tracks."""
    heights = []
    for c, tracks in zip(views, checks):
        if c["role"] == "holdout":
            continue
        for xy, p, _, _ in tracks:
            q = c["k"] @ (c["r"]@p+c["t"])
            if q[2] > 1. and np.linalg.norm(xy-q[:2]/q[2]) < 3.:
                heights.append(p[2])
    if len(heights) < 40:
        raise ValueError("Insufficient stereo support for automatic ground level")
    z = np.asarray(heights)
    lo, hi = np.percentile(z,[2,70])
    band = z[(z >= lo) & (z <= hi)]
    if len(band)<15:
        raise ValueError("Cannot measure a ground band")
    low = np.percentile(band, 18.)
    near = band[np.abs(band-low) < .9]
    if len(near)<8:
        raise ValueError("No stable ground-height cluster")
    return float(np.median(near))


def create(args):
    cv2.setNumThreads(3)
    cv2.setRNGSeed(174)
    names = [args.reference, *args.fit, *args.holdout]
    if len(set(names)) != len(names) or not 3 <= len(names) <= MAX_SUPPLEMENTAL + 1:
        raise ValueError(f"Supply one reference, at least two fit views and at most {MAX_SUPPLEMENTAL+1} distinct images in total")
    if len(args.fit) < 2 or not 512 <= args.max_side <= 3000 or not .0001 <= args.meters_per_unit <= 1e4:
        raise ValueError("Check view count, image size and scene scale")
    table = camera_table(args.cameras)
    poses = extrinsics(args.images, names, args.meters_per_unit)
    views, digests = [], set()
    args.out.mkdir(parents=True, exist_ok=False)
    for idx,name in enumerate(names):
        image = (args.directory/name).resolve()
        if not image.is_relative_to(args.directory.resolve()) or not image.is_file():
            raise ValueError("Missing photo or unsafe path")
        role = "reference" if idx == 0 else "fit" if name in args.fit else "holdout"
        file = "input.png" if not idx else f"view-{idx:02d}.png"
        c = poses[name]
        if c["camera"] not in table:
            raise ValueError("Missing or unsupported camera model")
        k, grey = normalize(image, table[c["camera"]], args.max_side, args.out/file)
        digest = sha(args.out/file)
        if digest in digests:
            raise ValueError("Duplicate photo")
        digests.add(digest)
        uv, desc = landmarks(grey)
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=72))
        matcher.add([desc])
        matcher.train()
        views.append(dict(**c, k=k, uv=uv, desc=desc, matcher=matcher, name=name, role=role, file=file,
                          source_sha256=sha(image), sha256=digest))
        print(role, file, len(uv), "features", flush=True)
    # Compute all fit-only tracks before looking at a held-out target's correspondences.
    checks, cache = [], {}
    for key, c in enumerate(views):
        cv2.setRNGSeed(174+key)
        tracks = camera_checks(views,key,cache)
        print(c["file"],len(tracks),"tracks",flush=True)
        checks.append(tracks)
    floor = infer_ground(views, checks) if args.ground_m is None else args.ground_m
    basis, origin = camera_basis(views[0], floor)
    data = template(args.out/"input.png")
    data["source"] = "machine"
    rows = []
    for i,(c,tracks) in enumerate(zip(views,checks)):
        pose = pose_record(c,tracks,basis,origin)
        if i == 0:
            data["calibration"] = pose
        else:
            data["views"].append(dict(id=f"shot-{i:02d}", role=c["role"], file=c["file"], sha256=c["sha256"],
                                      provenance=args.provenance, calibration=pose))
        rows.append({k:c[k] for k in ("name","file","role","sha256","source_sha256")})
    record = dict(cameras_sha256=sha(args.cameras), images_sha256=sha(args.images), images=rows,
                  ground_m=floor, origin=origin.tolist(), basis=basis.tolist(), meters_per_unit=args.meters_per_unit)
    for name, item in (("survey.json",data), ("capture.json",record)):
        (args.out/name).write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print("Prepared",len(rows),"views at ground level",round(floor,3))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cameras","images","directory","out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--reference",required=True)
    p.add_argument("--fit",nargs="+",required=True)
    p.add_argument("--holdout",nargs="+",default=[])
    p.add_argument("--provenance",choices=["photo","synthetic"],required=True)
    p.add_argument("--max-side", type=int, default=1536)
    p.add_argument("--meters-per-unit",type=float,default=1.)
    p.add_argument("--ground-m",type=float)
    return p


if __name__ == "__main__":
    create(parser().parse_args())
