"""Read-only pairwise evaluation of two verified exports on a single original. Never run a reconstruction."""
from __future__ import annotations

import json

from shapely.geometry import Polygon
from shapely import STRtree

from fidelity import actual_roofs, dropped, read, score_roofs
from photo3d_geometry import check_model, sha
from projection import iou
from validate import check_run


def conflicts(shapes, marks):
    """Flag likely splits and merges. An overlapping piece is a cue to inspect, not proof of an error."""
    keys = list(shapes)
    index = STRtree([shapes[k] for k in keys])
    splits, merged = {}, {}
    for row in marks:
        poly = Polygon(row["polygon"])
        hits = []
        for j in sorted(index.query(poly)):
            key = keys[j]
            shape = shapes[key]
            overlap = shape.intersection(poly).area
            if overlap >= .15*poly.area and overlap >= .4*shape.area:
                hits.append(key)
            if overlap >= .15*shape.area and overlap >= .4*poly.area:
                merged.setdefault(key, []).append(row["id"])
        if len(hits) >= 2:
            splits[row["id"]] = hits
    return dict(possible_splits=splits, possible_merges={k:v for k,v in merged.items() if len(v)>1})


def export_record(root, manifest, marks):
    info = check_run(root)
    if info["status"] != "pass":
        raise ValueError("Unverified or changed run: "+", ".join(info["errors"]))
    folder = root/manifest["selected"]
    spec = read(folder/"village_spec.json")
    evidence = info.get("fidelity", {})
    angles = evidence.get("angular", {}).get("views", [])
    data = dict(job_sha256=sha(root/"run.json"), glb_sha256=info["geometry"]["sha256"],
                buildings=info["geometry"]["closed"], reference=info["reference"],
                local_walls=read(folder/"bake.json")["photo_facade_faces"],
                direct_wall_by_angle={str(v["degrees"]):v["local"] for v in angles},
                weak_angles=evidence.get("angular",{}).get("weak_angles"),
                review=evidence.get("review",[]), held_out=evidence.get("holdouts",{}),
                objects=info["geometry"]["objects"])
    if marks:
        meshes = {}
        check_model(folder/(manifest["settings"]["code"]+".glb"), mesh_output=meshes)
        actual = actual_roofs(spec, meshes)
        data["outlines"] = score_roofs(actual, marks)
        data["outlines"].update(conflicts(actual,marks))
        data["used_marks"] = []
        if (folder/"survey.json").is_file():
            survey = read(folder/"survey.json")
            detector = survey.get("detector")
            raw = detector.get("roof_intake", {}).get("raw", []) if isinstance(detector, dict) else []
            used = [Polygon(q["polygon"]) for q in survey["roofs"] + raw]
            tree = STRtree(used)
            for m in marks:
                shape = Polygon(m["polygon"])
                if any(iou(shape, used[j]) > .9999 for j in tree.query(shape)):
                    data["used_marks"].append(m["id"])
    return data, spec


def compare(before, after, annotations=None):
    prior, current = read(before/"run.json"), read(after/"run.json")
    src = prior["source_sha256"]
    if current["source_sha256"] != src:
        raise ValueError("Before and after use different source files")
    marks = []
    if annotations:
        rows = read(annotations)
        if (rows.get("source_sha256") != src or rows.get("format") != "photo3d-survey/1"
                or rows.get("source") not in ("reviewed","project") or not rows.get("roofs")):
            raise ValueError("Provide a reviewed reference survey for this original")
        seen = set()
        for q in rows["roofs"]:
            poly = Polygon(q["polygon"])
            if (q["id"] in seen or not poly.is_valid or poly.area < 12 or "building" in q
                    or set(q)-{"id","polygon"}):
                raise ValueError("Comparison requires independent outlines only, without a forced building ID")
            seen.add(q["id"])
            marks.append(q)
    a, old = export_record(before,prior,marks)
    b, new = export_record(after,current,marks)
    result = dict(source_sha256=src,before=a,after=b,photorealism="unverified",
                  adjustments=dict(luma_corr=round(b["reference"]["luma_corr"]-a["reference"]["luma_corr"],5),
                                   mae_luma=round(b["reference"]["mae_luma"]-a["reference"]["mae_luma"],3),
                                   local_walls=b["local_walls"]-a["local_walls"]))
    result["lost_boxes"] = {k:dropped([t["source_box"] for t in old[k] if t.get("source_box")],new[k])
                            for k in ("parked_cars","trees")}
    if any(c.get("source_view") for c in old["parked_cars"]):
        from fidelity import supplemental_boxes
        prev = supplemental_boxes(old, read(before/prior["selected"]/"survey.json"))
        dest = after/current["selected"]/"survey.json"
        later = supplemental_boxes(new, read(dest) if dest.is_file() else {})
        result["lost_boxes"]["side_cars"] = [r for r in prev if r not in later]
    if marks:
        size = list(old["imageSize"])
        if list(new["imageSize"])!=size or rows["size"]!=size:
            raise ValueError("Reference size mismatch")
        for m in marks:
            x0,y0,x1,y1 = Polygon(m["polygon"]).bounds
            if x0<0 or y0<0 or x1>size[0] or y1>size[1]:
                raise ValueError("Reference polygon outside photograph")
        if a["used_marks"] or b["used_marks"] or sha(annotations) in (prior.get("survey_sha256"),current.get("survey_sha256")):
            raise ValueError("An evaluation outline was already used to build a candidate")
        result["annotations"] = dict(sha256=sha(annotations), count=len(marks),
            scope="separate annotations of the same photograph, not another camera")
        result["adjustments"]["roof_median"] = round(b["outlines"]["median"]-a["outlines"]["median"],5)
        result["buildings"] = sorted((dict(id=x["id"],before=x["building"],after=y["building"],
                                          change=round(y["iou"]-x["iou"],5))
                                      for x,y in zip(a["outlines"]["rows"], b["outlines"]["rows"])),
                                     key=lambda q:q["change"])
    return result


def write_result(args):
    data = compare(args.before, args.after, args.labels)
    with args.out.open("x", encoding="utf8") as fp:
        json.dump(data, fp, allow_nan=False, indent=2, ensure_ascii=False)
    print(json.dumps(data["adjustments"], ensure_ascii=False))
