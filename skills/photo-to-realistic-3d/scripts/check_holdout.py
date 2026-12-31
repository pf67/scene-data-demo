"""Read-only projection of exported roofs into separately annotated, held-out photographs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from shapely.geometry import box

from fidelity import actual_roofs, score_roofs
from photo3d_geometry import check_model, sha
from survey import validate
from validate import check_run, code_of, evaluate, read


def bind(rows, survey):
    """An annotation may only refer to a declared holdout, never the main or any fit image."""
    digest = rows["source_sha256"]
    indices = [i for i,v in enumerate(survey["views"]) if v["sha256"] == digest]
    if digest == survey["source_sha256"] or len(indices) != 1:
        raise ValueError("Expected exactly one independent photograph for these labels")
    i = indices[0]
    view = survey["views"][i]
    if view["role"] != "holdout" or view["provenance"] != "photo":
        raise ValueError("Only a held-out real photograph is eligible")
    if (rows["source"] != "reviewed" or not rows.get("roofs") or rows.get("regions") or rows.get("views")
            or set(rows) - {"format","source_sha256","size","source","roofs","regions","views"}
            or any(set(q) != {"polygon","id"} for q in rows["roofs"])):
        raise ValueError("Use reviewed roof outlines only. No building IDs, scores or overrides.")
    return i


def measure_view(folder, spec, survey, meshes, labels):
    raw = read(labels)
    i = bind(raw, survey)
    view = survey["views"][i]
    key = f"survey_{i:02d}"
    if view["file"] not in (key+".png", key+".jpg"):
        raise ValueError("Invalid stored camera path")
    photo = folder/view["file"]
    if photo.resolve().parent != folder.resolve():
        raise ValueError("Camera image is outside the attempt")
    validate(raw, photo)
    cameras = [q for q in spec["cameras"] if q["cam_key"] == key]
    if (len(cameras) != 1 or not cameras[0].get("holdout") or cameras[0].get("allow_facade_bake") or
            cameras[0].get("survey_id") != view["id"] or cameras[0].get("provenance") != "photo"):
        raise ValueError("Held-out camera metadata mismatch")
    w, h = raw["size"]
    clip = box(0.,0.,w-1,h-1)
    projected = actual_roofs(dict(spec,cameras=cameras),meshes)
    shapes = {k:v.intersection(clip) for k,v in projected.items() if v.intersects(clip)}
    result = score_roofs(shapes,raw["roofs"])
    for row in result["rows"]:
        shape = shapes.get(row["building"])
        row["projected"] = []
        if shape is not None:
            for poly in getattr(shape,"geoms",[shape]):
                if poly.geom_type == "Polygon" and not poly.is_empty:
                    row["projected"].append([[round(x,2),round(y,2)] for x,y in poly.exterior.coords])
    return dict(camera=key,image_sha256=view["sha256"],labels_sha256=sha(labels),size=raw["size"],**result)


def verify(run, labels):
    job = read(run/"run.json")
    last = job["attempts"][-1]
    attempt = job.get("selected",last["folder"])
    if (not re.fullmatch(r"attempt-\d{2}",attempt) or last["folder"] != attempt or
            job["status"] not in ("pass","fail") or job["settings"].get("evidence_version") != 7):
        raise ValueError("Expected a finished V7 run")
    folder = run/attempt
    if folder.resolve().parent != run.resolve():
        raise ValueError("Unexpected attempt path")
    complete = job["status"] == "pass"
    audit = check_run(run) if complete else evaluate(folder,job["settings"])
    if (audit["status"] != job["status"] or audit["errors"] != last["errors"] or
            "angular" not in audit.get("fidelity",{}) or
            not set(audit["errors"]).issubset(audit["fidelity"]["errors"])):
        raise ValueError("Requires a verified geometry export and an intact orbit")
    spec, survey = read(folder/"village_spec.json"), read(folder/"survey.json")
    meshes = {}
    glb = folder/(code_of(job["settings"]["code"])+".glb")
    geom = check_model(glb,mesh_output=meshes,require_clearance=True)
    if geom["errors"] or geom["sha256"] != audit["geometry"]["sha256"]:
        raise ValueError("The model could not be verified")
    results = [measure_view(folder,spec,survey,meshes,p) for p in labels]
    if len({row["camera"] for row in results}) != len(results):
        raise ValueError("Provide only one set of outlines per camera")
    return dict(scope="diagnostic_only",run_status=job["status"],errors=audit["errors"],
                glb_sha256=geom["sha256"],manual_review="pending",views=results,
                caveat="Projected roof envelopes clipped to the frame. Trees, dormers and other occluders are not removed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.run,args.labels)
    with args.out.open("x",encoding="utf8") as output:
        json.dump(report,output,ensure_ascii=False,indent=2,allow_nan=False)
    print("Run status unchanged:",report["run_status"])
    for row in report["views"]:
        print(row["camera"],row["count"],"labels, median overlap",row["median"])
