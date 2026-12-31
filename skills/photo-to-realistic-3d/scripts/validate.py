"""Read-only acceptance of a delivered photo3d run. No renderer or network access."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image

from photo3d_geometry import check_model, sha


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def code_of(value):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,47}", value):
        raise ValueError("Use a scene ID starting with a letter and containing only letters, digits, _ and -")
    return value


def required_files(code):
    files = [code_of(code) + ext for ext in (".glb", ".json", ".topology.json")]
    files += ["village_master.blend", "village_spec.json", "input_evidence.json", "ref_clean.png",
              "qc/qc_metrics.json", "qc/01_ref_raw.png", "orbit/views.json"]
    return files


def frame_coverage(shells, frames):
    """Union of projected building silhouettes on a 240 x 150 grid, from GLB vertices."""
    import cv2
    area = []
    for frame in frames[:24]:
        eye = np.asarray(frame["eye"], float)
        view = np.asarray(frame["target"], float) - eye
        view /= max(np.linalg.norm(view), 1.e-9)
        right = np.cross(view, [0., 1., 0.])
        right /= max(np.linalg.norm(right), 1.e-9)
        basis = np.stack([right, np.cross(view, right), view], axis=1)
        scale = frame["lens_mm"] * 240. / 36.
        mask = np.zeros((150, 240), np.uint8)
        for points in shells:
            xyz = (points - eye) @ basis
            xyz = xyz[xyz[:, 2] > .1]
            if len(xyz) < 3:
                continue
            uv = xyz[:, :2] * (scale / xyz[:, 2:3]) + [120., 75.]
            if (uv.max(axis=0) < 0).any() or (uv.min(axis=0) > [239,149]).any():
                continue
            hull = cv2.convexHull(np.rint(np.clip(uv, -4096, 4096)).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
        area.append(round(float(mask.mean()), 5))
    return dict(minimum=min(area), maximum=max(area), fractions=area,
                sparse_angles=[i*15 for i, value in enumerate(area) if value < .08])


def framing_errors(coverage):
    if not isinstance(coverage, dict):
        return ["missing_coverage"]
    if (not all(0. <= coverage[key] <= 1. for key in ("in_bounds", "used", "foreground")) or
            coverage["used"] < .65 or coverage["foreground"] < .70 or coverage["outside_cars"] != 0):
        return ["insufficient_photo_coverage"]
    return []


def inspect_orbit(directory, model_hash, width, samples, *, shells=None, strict=True):
    data = read(directory / "views.json")
    issues = []
    if (data.get("glb_sha256") != model_hash or data.get("from_export") is not True or
            data.get("renderer") != "CYCLES"):
        issues.append("orbit_source_mismatch")
    expected = [f"view_{i:03d}.jpg" for i in range(24)] + ["street.jpg", "top.jpg"]
    frames = data["frames"]
    if [f["filename"] for f in frames] != expected:
        issues.append("incomplete_orbit")
        return dict(errors=issues, count=len(frames), frames=[])
    if (data["width"] != width or data["height"] != round(width * .625)
            or data["samples"] != samples):
        issues.append("render_settings_changed")
    small = []
    metrics = []
    for i, (name, item) in enumerate(zip(expected, frames)):
        path = directory / name
        if sha(path) != item["sha256"]:
            issues.append("frame_changed:" + name)
        with Image.open(path) as img:
            if img.size != (width, round(width * .625)):
                issues.append("frame_size:" + name)
            pixels = np.asarray(img.convert("L").resize((144, 90)), dtype=float)
        deviation = float(pixels.std())
        clipped = float(((pixels <= 3) | (pixels >= 252)).mean())
        if deviation < 4 or clipped > .88:
            issues.append("empty_or_clipped:" + name)
        metrics.append(dict(name=name, std=round(deviation, 2), clipped=round(clipped, 4)))
        if i < 24:
            if item["degrees"] != 15*i or item["lens_mm"] != 36:
                issues.append("camera_sequence")
            small.append(pixels)
    # Confirm a constant-radius physical orbit, not 24 labels on the same camera.
    eyes = np.asarray([f["eye"] for f in frames[:24]], dtype=float)
    targets = np.asarray([f["target"] for f in frames[:24]], dtype=float)
    if eyes.shape != (24, 3) or targets.shape != (24, 3):
        raise ValueError("Bad orbit vectors")
    delta = eyes - targets
    radius = np.hypot(delta[:, 0], delta[:, 2])
    angles = np.unwrap(np.arctan2(delta[:, 0], delta[:, 2]))
    if (not np.isfinite(delta).all() or not np.allclose(targets, targets[0], atol=1e-5)
            or radius.min() < 1 or np.ptp(radius) > .001 or np.ptp(eyes[:, 1]) > .001
            or not np.allclose(np.diff(angles), math.pi/12, atol=1e-5)):
        issues.append("camera_geometry")
    diffs = [float(np.abs(small[i] - small[i-1]).mean()) for i in range(24)]
    if min(diffs) < 1.0:
        issues.append("stationary_frames")
    if any(np.abs(small[i] - small[j]).mean() < .25 for i in range(24) for j in range(i)):
        issues.append("repeated_frames")
    framing = frame_coverage(shells, frames) if shells is not None and "camera_geometry" not in issues else {}
    if strict and framing.get("sparse_angles"):
        issues.append("buildings_out_of_frame")
    return dict(count=24, extras=2, errors=sorted(set(issues)), frames=metrics, framing=framing,
                min_adjacent_mae=round(min(diffs), 3), max_adjacent_mae=round(max(diffs), 3),
                degrees=[f["degrees"] for f in frames[:24]], device=data.get("device"))


def evaluate(folder, settings, *, check_frames=True):
    """All fatal conditions fail closed. Perceptual judgement is a separate review."""
    code = code_of(settings["code"])
    report = dict(errors=[], warnings=[], geometry={}, orbit={}, manual_review="pending")
    errors, warnings = report["errors"], report["warnings"]
    try:
        glb = folder / (code + ".glb")
        shells = [] if check_frames else None
        meshes = {} if settings.get("evidence_version")==7 else None
        geom = check_model(glb, expected=settings.get("expect", []),
                           require_clearance=settings.get("check_roofs", False), shells_for_views=shells,
                           mesh_output=meshes)
        report["geometry"] = geom
        errors.extend(geom["errors"])
        warnings.extend(geom["warnings"])
        meta = read(folder / (code + ".json"))
        spec = read(folder / "village_spec.json")
        report["storeys"] = dict(
            source_counts=dict(Counter(b.get("height_source", "unknown") for b in spec["buildings"])),
            declared_counts=dict(Counter(str(b.get("stories", "unknown")) for b in spec["buildings"])),
        )
        surplus = [b["id"] for b in spec["buildings"] if
                   geom["window_rows"].get(b["id"], math.inf) > b.get("stories", 3)]
        report["storeys"]["excess_window_rows"] = surplus
        if surplus:
            (errors if settings.get("check_storeys") else warnings).append("excess_window_rows")
        if settings.get("check_roofs"):
            expected_rims = sum(len(b["points_3d"]) == 4 and
                                (b["ridge_rise"] > .05 or b["archetype"] in ("metal_shed", "blue_shed"))
                                for b in spec["buildings"])
            if geom["roof_clearance"]["checked_rims"] != expected_rims:
                errors.append("missing_roof_rim")
        topo = read(folder / (code + ".topology.json"))
        if (topo["verdict"] != "pass" or topo["failure_count"] or topo["failures"] or
                topo["closed_buildings"] != geom["buildings"]):
            errors.append("topology_failed")
        if topo["warning_count"]:
            warnings.append("topology_warnings")
        if (len(spec["buildings"]) != geom["buildings"] or meta["building_count"] != geom["buildings"]
                or geom["objects"] != meta["modeled_objects"] or meta["code"] != code or
                any(len(spec[k]) != v for k, v in geom["objects"].items())):
            errors.append("scene_metadata_mismatch")
        if not (folder / "village_master.blend").is_file() or (folder / "village_master.blend").stat().st_size < 1000:
            errors.append("missing_blend")
        evidence = read(folder / "input_evidence.json")
        report["evidence"] = evidence
        if settings.get("check_framing"):
            errors.extend(framing_errors(evidence.get("source_coverage")))
            x0,x1,z0,z1 = spec["calibration"]["bev_bounds_xz"]
            if any(not (x0 <= c["xz"][0] < x1 and z0 <= c["xz"][1] < z1) for c in spec["parked_cars"]):
                errors.append("vehicles_outside_model")
        if settings.get("check_entrances"):
            from entrances import access_report
            recorded = read(folder / "entrances.json")
            access = access_report(spec)
            if access["blocked"]:
                errors.append("blocked_entrances")
            openings = geom["openings"]
            if (recorded["after"] != access or
                    access["entrances"] != openings.get("door", 0) + openings.get("shutter", 0) or
                    evidence["stats"]["shrubs"] != len(spec["shrubs"]) + len(recorded["excluded_shrubs"])):
                errors.append("entrance_record_mismatch")
        side_cars = [c for c in spec["parked_cars"] if c.get("source_view")]
        if side_cars or spec.get("layout_fit", {}).get("supplemental_cars"):
            from measured_objects import valid_car_sources
            if not valid_car_sources(spec, read(folder/"survey.json")):
                errors.append("supplemental_vehicle_record_mismatch")
        vehicle_filter = evidence.get("vehicle_filter")
        if vehicle_filter:
            rejected = sum(vehicle_filter[k] for k in ("weak_or_invalid", "clipped_or_small", "scale_mismatch",
                                                       "building_conflict", "car_conflict", "limited"))
            if (vehicle_filter["placed"] + len(side_cars) != len(spec["parked_cars"]) or
                    vehicle_filter["placed"] + rejected != evidence["vehicle_boxes"] or vehicle_filter["limited"]):
                errors.append("vehicle_record_mismatch")
        tree_filter = evidence.get("tree_filter")
        if tree_filter:
            rejected = sum(tree_filter[k] for k in ("weak_or_unscaled", "outside", "obstructed", "duplicate"))
            if (tree_filter["placed"] + rejected != tree_filter["candidates"] or
                    tree_filter["placed"] != sum("source_box" in t for t in spec["trees"])):
                errors.append("tree_record_mismatch")
        if evidence["vehicle_method"] == "height_color":
            warnings.append("weak_vehicle_evidence")
        if evidence["observations"] == "matched":
            warnings.append("explicit_vehicle_annotations")
        # Keep this statistic separate from acceptance: a high score can be obtained by billboarding.
        report["reference"] = read(folder / "qc/qc_metrics.json")["01_ref_compare"]
        if not all(math.isfinite(float(v)) for v in report["reference"].values()):
            errors.append("unusable_reference")
        if check_frames:
            report["orbit"] = inspect_orbit(folder / "orbit", geom["sha256"],
                                            settings["width"], settings["samples"], shells=shells,
                                            strict=settings.get("check_framing", False))
            errors.extend(report["orbit"]["errors"])
            if report["orbit"].get("framing", {}).get("sparse_angles") and not settings.get("check_framing"):
                warnings.append("buildings_out_of_frame")
        if meshes is not None and not errors:
            from fidelity import assess
            report["fidelity"] = assess(folder, settings, spec, meshes, check_frames)
            errors.extend(report["fidelity"]["errors"])
            warnings.extend(report["fidelity"]["review"])
    except (KeyError, IndexError, OSError, TypeError, ValueError, struct.error, OverflowError, AttributeError) as exc:
        stage = "orbit" if "reference" in report and check_frames else "model"
        errors.append(stage + "_invalid")
        report["detail"] = f"{type(exc).__name__}: {exc}"[:500]
    report["status"] = "fail" if errors else "pass" if check_frames else "geometry_only"
    return report


def check_run(root: Path):
    manifest = read(root / "run.json")
    folder = manifest.get("selected", "")
    if not isinstance(folder, str) or not re.fullmatch(r"attempt-\d{2}", folder):
        last = (manifest.get("attempts") or [{}])[-1]
        raise ValueError(f"No complete attempt in run.json. {last.get('stage', 'job')}: "
                         f"{', '.join(last.get('errors', [])) or manifest.get('status', 'unknown')}")
    output = root / folder
    if output.resolve().parent != root.resolve():
        raise ValueError("Attempt outside run directory")
    report = evaluate(output, manifest["settings"])
    attempts = manifest.get("attempts") or [{}]
    if (manifest.get("status") != "pass" or attempts[-1].get("folder") != folder or
            attempts[-1].get("status") != "pass" or attempts[-1].get("errors") != []):
        report["errors"].append("unfinished_run")
    files = manifest.get("files", {})
    required = required_files(manifest["settings"]["code"])
    if manifest.get("format")==2 and manifest["settings"].get("evidence_version")!=7:
        report["errors"].append("missing_evidence_version")
    if manifest["settings"].get("evidence_version")==7:
        from fidelity import extra_files
        required.extend(extra_files(output))
        if manifest["settings"].get("audit_revision", 1) >= 2:
            required.append("report.json")
            required.extend(f"qc/survey_{i:02d}_compare.png"
                            for i in range(len(read(output/"survey.json")["views"])))
        if manifest["settings"].get("survey_sha256")!=manifest.get("survey_sha256"):
            report["errors"].append("survey_manifest_mismatch")
        if read(output/"survey.json")["source_sha256"]!=manifest["source_sha256"]:
            report["errors"].append("survey_source_mismatch")
    if manifest["settings"].get("check_entrances"):
        required.append("entrances.json")
    if set(files) != set(required):
        report["errors"].append("incomplete_manifest")
    for name in required:
        target = (output / name).resolve()
        if not target.is_relative_to(output.resolve()) or not target.is_file() or sha(target) != files.get(name):
            report["errors"].append("artifact_changed:" + name)
    if report["errors"]:
        report["status"] = "fail"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = check_run(args.run)
    except (ValueError, TypeError, AttributeError, KeyError, OSError) as exc:
        result = {"status": "fail", "errors": ["invalid_run"], "detail": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "pass" else 2)
