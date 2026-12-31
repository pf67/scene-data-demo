"""Apply explicitly reviewed wall changes after modelling. A base digest guards unrelated structures."""
from __future__ import annotations

import hashlib
import json
import math
import sys

from photo3d_geometry import sha
from preflight import runtime
from survey import check_overrides, identifier


def fingerprint(spec):
    """Keep only an equality check. Earlier meshes and scene coordinates cannot seed the next build."""
    def records(key, fields):
        return [[item.get(k) for k in fields] for item in spec.get(key, [])]

    layout = {
        "buildings": records("buildings", ("id", "footprint_xz", "points_3d", "height_m", "stories",
                                           "ridge_rise", "ridge_axis", "roof_observation")),
        "walls": [[w["role"] for w in b["walls"]] for b in spec["buildings"]],
        "cars": records("parked_cars", ("id","xz","yaw_rad")),
        "trees": records("trees", ("id","xz","radius_m","height_m")),
        "sheds": records("outbuildings", ("id","footprint_xz","height_m")),
    }
    if any(b.get("roof_xz") or b.get("hip_insets_m") for b in spec["buildings"]):
        layout["stereo_roofs"] = records("buildings",("id","roof_xz","hip_insets_m"))
    return hashlib.sha256(json.dumps(layout,sort_keys=True,allow_nan=False,
                                     separators=(",",":")).encode("utf8")).hexdigest()


def unchanged_walls(spec, changes):
    """Hash every non-edited wall and the untouched fields of edited walls."""
    skip = {}
    for entry in changes:
        for edit in entry["facades"]:
            fields = set()
            if "swatch" in edit:
                fields.update(("swatch","observed_rgb","finish_source","coating_hint","field_paint"))
            if "openings" in edit:
                fields.update(("apertures","opening_evidence","registered_openings","sectional_centers","stereo_openings",
                               "partial_openings","service_layout","dark_bays","belt_course","field_paint",
                               "repeated_openings"))
            skip[entry["building"],edit["edge"]] = fields
    kept = [(b["id"], i, {k:v for k,v in wall.items() if k not in skip.get((b["id"],i),())})
            for b in spec["buildings"] for i,wall in enumerate(b["walls"])]
    return hashlib.sha256(json.dumps(kept,sort_keys=True,allow_nan=False,
                                     separators=(",",":")).encode("utf8")).hexdigest()


def review_rows(data, survey):
    if (not isinstance(data, dict) or set(data) != {"format","changes"} or
            data["format"] != "photo3d-facades/1" or not isinstance(data["changes"],list) or
            not 1 <= len(data["changes"]) <= 800):
        raise ValueError("Expected a photo3d-facades/1 document with a nonempty changes list")
    cameras = {"ref"} | {v["id"] for v in survey["views"] if v["role"]=="fit" and v["provenance"]=="photo"}
    used = set()
    for entry in data["changes"]:
        if (not isinstance(entry,dict) or set(entry) != {"building","camera","facades"} or
                identifier(entry["camera"]) not in cameras or not entry["facades"]):
            raise ValueError("Each wall revision needs a building, a source camera and facades. Holdouts cannot be used.")
        check_overrides(entry)
        for wall in entry["facades"]:
            key = entry["building"],wall["edge"]
            if key in used or len(wall)==1:
                raise ValueError("Duplicate or empty facade correction")
            for h in wall.get("openings",[]):
                if set(h)-{"kind","x","sill","width","height","style"}:
                    raise ValueError("Unknown opening attributes")
                if "style" in h and (h["style"] != "sectional_white" or h["kind"] != "shutter"
                                     or h["width"]<1.8 or h["height"]<1.5):
                    raise ValueError("Use sectional_white only on a confirmed garage opening")
            used.add(key)
            yield entry["building"],entry["camera"],wall


def prepare_revision(args, settings):
    from validate import read
    if not args.baseline or not args.survey:
        raise ValueError("Use --baseline and its exact --survey when applying --facade-edits")
    baseline = settings["baseline"]
    job = read(args.baseline/"run.json")
    if (not baseline.get("survey_sha256") or baseline["survey_sha256"] != settings["survey_sha256"]
            or sha(args.baseline/"run.json") != baseline["manifest_sha256"]):
        raise ValueError("The original survey or verified run differs. Keep the survey and edits separate.")
    if job["settings"]["quality"] != settings["quality"] or not set(job["settings"]["expect"]) <= set(settings["expect"]):
        raise ValueError("Keep the original quality and required object categories")
    origin = args.baseline/job["selected"]
    spec = read(origin/"village_spec.json")
    source = args.facade_edits.read_bytes()
    data = json.loads(source.decode("utf-8-sig"))
    revision = dict(request=data, sha256=hashlib.sha256(source).hexdigest(),
                    base=baseline["manifest_sha256"], layout=fingerprint(spec))
    # Validate all corners and occupied edges before starting the expensive estimate.
    source_survey = read(origin/"survey.json")
    list(review_rows(data,source_survey))
    revision["unchanged_walls"] = unchanged_walls(spec, data["changes"])
    apply(spec, source_survey, revision)
    return revision


def apply(spec, survey, revision, *, check=False):
    """Reconcile a reviewed override with an identical, freshly computed neighbourhood."""
    if fingerprint(spec) != revision["layout"]:
        raise ValueError("Reconstructed site layout changed. Recheck the building and edge IDs.")
    if unchanged_walls(spec, revision["request"]["changes"]) != revision["unchanged_walls"]:
        raise ValueError("An unrelated wall changed. Preserve the original inputs and include prior facade edits.")
    sys.path.insert(0,str(runtime()/"tools/blender_village"))
    try:
        from facade_geometry import wall_openings
    finally:
        sys.path.pop(0)
    by_id = {b["id"]:b for b in spec["buildings"]}
    result = []
    for bid,camera,edit in review_rows(revision["request"],survey):
        i = edit["edge"]
        if bid not in by_id or i >= len(by_id[bid]["walls"]):
            raise ValueError("Unknown building or wall in revision")
        b = by_id[bid]
        wall = b["walls"][i]
        if wall["role"] != "facade":
            raise ValueError(f"Cannot change a shared wall: {bid}/{i}")
        fields = {}
        if "swatch" in edit:
            fields.update(swatch=edit["swatch"],finish_source="reviewed")
        if "openings" in edit:
            fields["opening_evidence"] = "reviewed"
            sectional = [o["x"] for o in edit["openings"] if o.get("style")=="sectional_white"]
            if sectional:
                fields["sectional_centers"] = sectional
            fields["apertures"] = [dict(kind=o["kind"], x=o["x"], bottom=o["sill"], height=o["height"],
                                          width=o["width"], depth={"door":.19,"window":.145,"shutter":.15}[o["kind"]])
                                    for o in edit["openings"]]
        if check:
            if (any(wall.get(k)!=v for k,v in fields.items()) or
                    ("swatch" in edit and "observed_rgb" in wall) or
                    ("openings" in edit and wall.get("sectional_centers",[])!=sectional) or
                    ("openings" in edit and "registered_openings" in wall)):
                raise ValueError(f"Facade correction missing or changed: {bid}/{i}")
        else:
            if "swatch" in edit or "openings" in edit:
                wall.pop("field_paint",None)
            if "swatch" in edit:
                wall.pop("observed_rgb",None)
                wall.pop("coating_hint",None)
            if "openings" in edit:
                wall.pop("registered_openings",None)
                wall.pop("stereo_openings",None)
                wall.pop("partial_openings",None)
                wall.pop("repeated_openings",None)
                wall.pop("belt_course",None)
                wall.pop("service_layout",None)
                wall.pop("dark_bays",None)
                wall.pop("sectional_centers",None)
            wall.update(fields)
        length = math.dist(b["footprint_xz"][i],b["footprint_xz"][(i+1)%len(b["walls"])])
        holes = wall_openings(b,i,length,b["points_3d"][i][1])
        result.append(dict(building=bid,edge=i,source=camera,openings=len(holes),reviewed=list(sorted(fields))))
    return dict(sha256=revision["sha256"],base=revision["base"],layout=revision["layout"],
                unchanged_walls=revision["unchanged_walls"],walls=result)


def revise_estimate(folder, settings):
    from validate import read, framing_errors
    from stages import save
    evidence = read(folder/"input_evidence.json")
    if framing_errors(evidence.get("source_coverage")):
        return
    spec = read(folder/"village_spec.json")
    revision = settings["facade_revision"]
    record = apply(spec, read(folder/"survey.json"), revision)
    spec["detail_evidence"]["facade_revision"] = record
    evidence["fit"]["details"] = spec["detail_evidence"]
    save(folder/"village_spec.json",spec)
    save(folder/"input_evidence.json",evidence)


def verify_revision(spec, survey, settings):
    revision = settings.get("facade_revision")
    recorded = spec["detail_evidence"].get("facade_revision")
    if not revision and not recorded:
        return
    if (not revision or revision["base"] != settings.get("baseline",{}).get("manifest_sha256") or
            recorded != apply(spec,survey,revision,check=True)):
        raise ValueError("Facade review does not match the verified baseline")
