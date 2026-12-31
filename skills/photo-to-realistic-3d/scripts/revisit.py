"""Prioritize real capture pairs for missing walls. Never open a photo or alter an acceptance result."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def priorities(angular, limit=4):
    """Maximize visible unmeasured wall area, without recommending the same wall repeatedly."""
    weak = set(angular.get("weak_angles", []))
    views = [v for v in angular.get("views", []) if v["degrees"] in weak and v.get("targets")]
    result, covered = [], set()
    while views and len(result) < limit:
        def missing(v):
            return [r for r in v["targets"] if (r["building"], r["edge"]) not in covered]

        chosen = max(views, key=lambda v: sum(x["fraction"] for x in missing(v)))
        targets = missing(chosen)[:3]
        if not targets:
            break
        result.append(dict(degrees=chosen["degrees"], local=chosen["local"], walls=targets))
        covered.update((q["building"], q["edge"]) for q in targets)
        views = [v for v in views if abs((v["degrees"] - chosen["degrees"] + 180) % 360 - 180) >= 45]
    return result


def wall_probes(angular, faces):
    weights = Counter()
    for v in angular["views"]:
        if v["degrees"] in angular["weak_angles"]:
            for t in v.get("targets", []):
                weights[t["building"], t["edge"]] += t["fraction"]
    origins, normals, ids, values = [], [], [], []
    uv = np.array([[a,b] for a in (.2, .5, .8) for b in (.2, .5, .8)])
    for f in faces:
        key = (f["building_id"], f["edge_index"])
        if f["wall_role"] != "facade" or weights[key] <= 0.:
            continue
        origins.append(np.array(f["origin_3d"]) + uv @ np.array([f["u_span_3d"], f["v_span_3d"]]))
        normals.append(f["normal_world"])
        ids.append(key)
        values.append(weights[key])
    return np.asarray(origins), np.asarray(normals), ids, np.asarray(values)


def candidates(pose_file, camera_file, capture, spec, probes):
    """Rank by potential resolution on the same missing charts in two cameras. No pixel-based promises."""
    from calibrated import camera_table, extrinsics
    from fidelity import pose_separation
    from photo3d_geometry import sha
    if sha(pose_file) != capture["images_sha256"] or sha(camera_file) != capture["cameras_sha256"]:
        raise ValueError("Use the original camera tables for this calibrated capture")
    lens = camera_table(camera_file)
    items = iter(pose_file.read_text("utf8").splitlines())
    existing = {c["name"] for c in capture["images"]}
    names = set()
    for line in items:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split(maxsplit=9)
        next(items, None)
        if len(fields) != 10:
            raise ValueError("Malformed camera record")
        if fields[-1] not in existing:
            names.add(fields[-1])
    xyz, normals, keys, weights = probes
    if not keys or not names:
        return []
    basis = np.array(capture["basis"])
    origin = np.array(capture["origin"])
    poses = extrinsics(pose_file, names, capture["meters_per_unit"])
    center = np.median([np.mean(b["points_3d"], axis=0) for b in spec["buildings"]], axis=0)
    held = [c for c in spec["cameras"] if c.get("holdout")]
    options = []
    for name, c in poses.items():
        if c["camera"] not in lens:
            continue
        w, h, k, _ = lens[c["camera"]]
        r = c["r"] @ basis
        eye = (c["eye"]-origin) @ basis
        if eye[1] < 2.:
            continue
        camera = dict(r_cw=r, t_cw=-r@eye)
        if any(pose_separation(camera, other, center) < 12. for other in held):
            continue
        # Pinhole preselection with a margin for lens rectification. The
        # eventual build still checks actual line of sight, colour and depth.
        delta = eye - xyz
        distance = np.linalg.norm(delta, axis=2)
        cosine = np.sum(delta*normals[:, None], axis=2) / np.maximum(distance, .01)
        uvw = -delta @ r.T @ k.T
        z = uvw[:,:,2]
        u, v = (uvw[:,:,:2]/np.maximum(uvw[:,:,2:], .01)).transpose(2,0,1)
        resolution = min(k[0,0], k[1,1]) * min(1., 1536./max(w,h)) * cosine / np.maximum(z, .1)
        usable = ((cosine > .48) & (z > 2.) & (resolution > 2.25) &
                  (u > .05*w) & (u < .95*w) & (v > .05*h) & (v < .95*h))
        quality = (np.where(usable, np.minimum(resolution/12., 1.)*cosine, 0.)).mean(axis=1)
        quality[usable.sum(axis=1) < 5] = 0.
        if quality.any():
            options.append(dict(name=name, r=r, eye=eye, quality=quality, size=(w,h),
                                score=float(weights@quality)))
    # Limit quadratic pair enumeration on surveys with thousands of similar poses.
    options.sort(key=lambda o: (-o["score"], o["name"]))
    result = []
    for i, a in enumerate(options[:180]):
        for b in options[i+1:180]:
            if a["size"] != b["size"] or a["r"][2]@b["r"][2] <= .93:
                continue
            delta = b["eye"]-a["eye"]
            gap = np.linalg.norm(delta)
            if not (.04 < gap/max(a["eye"][1], b["eye"][1]) and
                    gap/min(a["eye"][1], b["eye"][1]) < .48):
                continue
            if min(abs(v["r"][0]@delta) for v in (a,b)) <= .82*gap:
                continue
            support = np.minimum(a["quality"], b["quality"]) * weights
            if not support.any():
                continue
            targets = [dict(building=keys[j][0], edge=keys[j][1])
                       for j in np.argsort(-support)[:8] if support[j] > 0.]
            result.append(dict(names=[a["name"],b["name"]], baseline_m=round(float(gap),3),
                               ranking_weight=round(float(support.sum()),5), walls=targets))
    return sorted(result, key=lambda p: (-p["ranking_weight"], p["names"]))[:12]


def recommend(folder, capture=None, poses=None, cameras=None):
    from fidelity import read, angles
    spec = read(folder/"village_spec.json")
    faces = read(folder/"uv_atlas_map.json")["faces"]
    evidence = read(folder/"surface_evidence.json")["faces"]
    frames = read(folder/"orbit/views.json")["frames"]
    if len(frames) < 24:
        raise ValueError("A complete orbit is needed to identify missing directions")
    angular = angles(spec, faces, evidence, frames)
    report = dict(status="planning_only", weak_angles=angular["weak_angles"], directions=priorities(angular),
                  note="Predicted wall coverage only. Verify availability, occlusion, calibration and holdout separation again.")
    if any(x is not None for x in (capture, poses, cameras)):
        if not all((capture, poses, cameras)):
            raise ValueError("Provide capture.json and both original camera tables together")
        meta = read(capture)
        survey = read(folder/"survey.json")
        prior = [(r["role"],r["sha256"]) for r in meta["images"]]
        expected = [("reference",survey["source_sha256"])] + [(r["role"],r["sha256"]) for r in survey["views"]]
        if prior != expected or not spec.get("metric_capture"):
            raise ValueError("Capture, roles and run must describe the same calibrated images")
        report["candidate_pairs"] = candidates(poses, cameras, meta, spec, wall_probes(angular, faces))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("attempt", "out", "capture", "images", "cameras"):
        parser.add_argument("--"+key, type=Path, required=key in ("attempt", "out"))
    args = parser.parse_args()
    data = recommend(args.attempt, args.capture, args.images, args.cameras)
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print(len(data["directions"]), "priority directions,", len(data.get("candidate_pairs", [])), "candidate pairs")
