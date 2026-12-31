"""Check exported apertures against independently drawn, held-out photo regions.

Diagnostic only. No output is fed into the estimator or used to change the run verdict.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,box

from fidelity import score_roofs
from photo3d_geometry import check_model, sha
from preflight import runtime
from projection import project
from stereo_envelope import frame
from survey import validate
from validate import check_run, code_of, read


def visible_openings(spec,meshes,camera,size):
    """Project the welded shell returns. Require both outer and recessed inner corners."""
    sys.path.insert(0,str(runtime()/"tools/blender_village"))
    try:
        from facade_geometry import wall_openings
    finally:
        sys.path.pop(0)
    clip = box(0.,0.,size[0]-1,size[1]-1)
    eye = -np.array(camera["r_cw"]).T@camera["t_cw"]
    candidates = defaultdict(dict)
    for b in spec["buildings"]:
        bid = b["id"]
        verts = np.unique(meshes[bid].reshape(-1,3),axis=0)
        tree = cKDTree(verts)
        for i in range(4):
            a,u,n,L = frame(b,i)
            if (eye[::2]-a)@n<=.1:
                continue
            for j,op in enumerate(wall_openings(b,i,L,b["height_m"])):
                pts = np.array([[a[0]+u[0]*x,y,a[1]+u[1]*x] for x,y in op.corners()])
                delta,ids = tree.query(np.vstack([pts,pts-np.array([n[0],0.,n[1]])*op.depth]))
                if np.max(delta)>.003 or len(np.unique(ids))!=8:
                    raise ValueError(f"Unverified recess {bid}/{i}/{j}")
                uv,z = project(verts[ids[:4]],camera)
                if z.min()<=.1:
                    continue
                poly = Polygon(uv)
                if not poly.is_valid or not poly.intersects(clip):
                    continue
                section = poly.intersection(clip)
                if section.area>2:
                    candidates[op.kind][f"{bid}/{i}/{j}"] = section
    return candidates


def compare(candidates,labels):
    kinds,rows = {},[]
    for kind in sorted({region["kind"] for region in labels}):
        marks = [r for r in labels if r["kind"]==kind]
        shapes = candidates.get(kind,{})
        result = score_roofs(shapes,marks)
        kinds[kind] = {k:v for k,v in result.items() if k!="rows"}
        for mark,r in zip(marks,result["rows"]):
            key = r.pop("building")
            shape = shapes.get(key)
            center_error = (round(shape.centroid.distance(Polygon(mark["polygon"]).centroid),2)
                            if shape is not None else None)
            rows.append(dict(**r,kind=kind,opening=key,center_error_px=center_error,
                             observed=mark["polygon"],
                             projected=[] if shape is None else np.round(shape.exterior.coords,2).tolist()))
    return dict(kinds=kinds,regions=rows)


def reserve_camera(plan,survey,raw):
    from new_views import validate_plan
    data=read(plan)
    validate_plan(data,plan.parent,survey)
    rows=[(i,v) for i,v in enumerate(data["views"]) if v["sha256"]==raw["source_sha256"]]
    if len(rows)!=1 or rows[0][1]["verification"]["method"]!="calibrated_tracks":
        raise ValueError("Use one additional image with checked feature correspondences")
    index,record=rows[0]
    pose=record["calibration"]
    c=dict(r_cw=pose["rotation"],t_cw=pose["translation"],
           **dict(zip(("fx","fy","cx","cy"),pose["intrinsics"])))
    return f"extra-{index:02d}",c,plan.parent/record["file"]


def holdout_camera(folder,spec,survey,digest):
    ids = [i for i,v in enumerate(survey["views"]) if v["sha256"]==digest]
    if len(ids)!=1 or digest==survey["source_sha256"]:
        raise ValueError("Expected a single independent photograph")
    v = survey["views"][ids[0]]
    key = f"survey_{ids[0]:02d}"
    camera = next(c for c in spec["cameras"] if c["cam_key"]==key)
    if (v["role"]!="holdout" or v["provenance"]!="photo" or not camera["holdout"] or
            camera["allow_facade_bake"] or v["file"] not in (key+".png",key+".jpg") or
            camera["survey_id"]!=v["id"] or (folder/v["file"]).resolve().parent!=folder.resolve()):
        raise ValueError("Only an original held-out photograph is eligible")
    return key,camera,folder/v["file"]


def verify(run, labels, plan=None):
    job = read(run/"run.json")
    audit = check_run(run)
    if audit["status"]!="pass":
        raise ValueError("Opening comparison requires a complete independently checked export")
    folder = run/job["selected"]
    survey = read(folder/"survey.json")
    spec = read(folder/"village_spec.json")
    raw = read(labels)
    digest = raw["source_sha256"]
    key,camera,image=(reserve_camera(plan,survey,raw) if plan is not None else
                      holdout_camera(folder,spec,survey,digest))
    validate(raw,image)
    if (raw["source"]!="reviewed" or raw.get("roofs") or not raw["regions"] or raw.get("views") or
            set(raw)-{"format","source_sha256","source","size","roofs","regions","views"} or
            any(set(r)!={"kind","id","polygon"} or r["kind"] not in ("window","door","shutter")
                for r in raw["regions"])):
        raise ValueError("Use only reviewed door, window and shutter polygons")
    meshes = {}
    glb = folder/(code_of(job["settings"]["code"])+".glb")
    geo = check_model(glb,require_clearance=True,mesh_output=meshes)
    if geo["errors"] or geo["sha256"]!=audit["geometry"]["sha256"]:
        raise ValueError("Unverified GLB")
    candidates = visible_openings(spec,meshes,camera,raw["size"])
    return dict(scope="diagnostic_only",camera=key,image_sha256=digest,labels_sha256=sha(labels),
                plan_sha256=sha(plan) if plan else None,
                glb_sha256=geo["sha256"],size=raw["size"],manual_review="pending",
                caveat="Selected visible examples only. Matches each same-kind opening once. No occlusion subtraction or false positive rate.",
                **compare(candidates,raw["regions"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run","labels","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--plan",type=Path,help="Optional new_views.py plan for a separately calibrated photo")
    args = parser.parse_args()
    result = verify(args.run,args.labels,args.plan)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result["kinds"]))
