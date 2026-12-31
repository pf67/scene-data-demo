"""Offline, versioned photo-to-3D job with bounded evidence-aware repairs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from photo3d_geometry import sha
from preflight import diagnose, SKILL
from stages import construct, estimate, event, freeze_estimate, render, reuse_estimate, save


def new_dir(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def limited(a, b):
    def convert(value):
        n = int(value)
        if n < a or n > b:
            raise argparse.ArgumentTypeError(f"Choose {a}–{b}")
        return n
    return convert


def choose_repair(errors, *, available, used, device, stage):
    """One meaningful change per retry. Preserve every error, never relax acceptance."""
    if not errors:
        return None
    fit_errors = {"weak_roof_alignment", "weak_photo_alignment", "no_local_paint",
                  "reference_regression", "wall_evidence_regression", "roof_evidence_regression",
                  "missing_protected_objects", "missing_tree_volume"}
    if set(errors) <= fit_errors:
        if "weak_roof_alignment" in errors and "refit_outlines" not in used:
            return "refit_outlines"
        if (set(errors) <= {"reference_regression", "wall_evidence_regression", "weak_photo_alignment",
                            "no_local_paint"} and "refit_finishes" not in used):
            return "refit_finishes"
        if "conservative_layout" not in used:
            return "conservative_layout"
        return None
    if "insufficient_photo_coverage" in errors or "buildings_out_of_frame" in errors:
        if not {"refit_frame", "refit_frame_with_vehicles"}.isdisjoint(used):
            return None
        if "unresolved_parked_cars" in errors and available and "vehicle_evidence" not in used:
            return "refit_frame_with_vehicles"
        return "refit_frame"
    if ("unresolved_parked_cars" in errors and available and
            {"vehicle_evidence", "refit_frame_with_vehicles"}.isdisjoint(used)):
        return "vehicle_evidence"
    if ("unresolved_trees" in errors and available and
            {"tree_evidence", "vehicle_evidence", "refit_frame_with_vehicles"}.isdisjoint(used)):
        return "tree_evidence"
    if errors == ["blocked_entrances"] and "clear_entrances" not in used:
        return "clear_entrances"
    if errors == ["intersecting_roof_rims"] and "shorten_overhangs" not in used:
        return "shorten_overhangs"
    missing_evidence = {"no_registered_supplement", "no_independent_views", "no_new_wall_observation",
                        "synthetic_fit", "synthetic_holdout", "weak_wall_angles", "repeated_viewpoint",
                        "weak_holdout_alignment", "no_roof_outlines", "unresolved_edits"}
    if set(errors).intersection(missing_evidence):
        return None
    if stage == "inspect" and "fresh_orbit" not in used:
        return "fresh_orbit"
    if stage in ("estimate", "construct") and device != "cpu" and "cpu" not in used:
        return "cpu"
    if stage == "geometry" and "rebuild" not in used and set(errors) <= {
        "missing_pbr", "missing_blend", "model_invalid", "scene_metadata_mismatch",
    }:
        return "rebuild"
    return None


def checksums(folder, code):
    from validate import required_files
    names = required_files(code)
    if (folder / "survey.json").exists():
        from fidelity import extra_files
        names += extra_files(folder)
    return {name: sha(folder / name) for name in names}


def rendering_args(args):
    return dict(width=args.width, samples=args.samples, threads=args.threads)


def record_error(error):
    # Keep traces in stage logs. The external report only needs the diagnosis.
    return str(error).strip()[-1000:]


def check_access(folder, evidence, repair, conservative=False):
    from entrances import access_report, clear_access
    from roof_clearance import fit_overhangs
    from roof_context import refine_roofs
    from validate import read
    spec_file = folder / "village_spec.json"
    spec = read(spec_file)
    roof_context = spec.get("roof_context") or refine_roofs(spec, folder / "ref_clean.png")
    evidence["roof_context"] = dict(depth_profiles=roof_context["depth_profiles"],
                                    measured_flat=roof_context["measured_flat"],
                                    adjusted=len(roof_context["adjusted"]))
    spec["roof_context"] = roof_context
    before = access_report(spec)
    removed = []
    if before["blocked"] and repair:
        removed = clear_access(spec, before)
    adjusted = fit_overhangs(spec, conservative=conservative)
    if removed or adjusted or roof_context["adjusted"]:
        save(spec_file, spec)
    after = access_report(spec) if removed else before
    save(folder / "entrances.json", dict(before=before, excluded_shrubs=removed, after=after))
    evidence["access"] = dict(entrances=after["entrances"], blocked_before=before["blocked"],
                              excluded_shrubs=len(removed), blocked=after["blocked"])
    evidence["roof_adjustments"] = dict(buildings=adjusted, conservative=conservative)
    save(folder / "input_evidence.json", evidence)
    return after["blocked"]


def build(args):
    if args.photo.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError("Provide an RGB photograph (PNG, JPEG, WebP)")
    if args.observations and args.recovery_observations:
        raise ValueError("Choose immediate or recovery observations")
    for path in (args.observations, args.recovery_observations):
        if path and not path.is_file():
            raise FileNotFoundError(path)
    info = diagnose(args.photo, args.detector, args.pbr)
    if not info["ok"]:
        print(json.dumps(info, ensure_ascii=False))
        return 2
    from gallery import make_gallery
    from validate import code_of, evaluate, read, framing_errors
    args.code = code_of(args.code)
    device = "cpu" if (args.device=="cpu" or os.getenv("PHOTO3D_CPU_ONLY")=="1"
                       or info["gpu_free_mib"]<5500) else "auto"
    settings = dict(**rendering_args(args), code=args.code, storeys=args.storeys,
                    expect=sorted({"parked_cars" if x == "cars" else x for x in args.expect}),
                    max_repairs=args.max_repairs, check_entrances=True, check_roofs=True,
                    check_framing=True, check_storeys=True)
    source_digest = sha(args.photo)
    survey_digest = sha(args.survey) if args.survey else None
    settings.update(evidence_version=7, quality=args.quality, survey_sha256=survey_digest, audit_revision=2)
    settings["stereo_detail"] = getattr(args,"stereo_detail","auto")
    settings["stereo_revision"] = 1
    if device=="cpu":
        settings["cpu_only"]=True
    if args.baseline:
        from fidelity import baseline_data
        settings["baseline"] = baseline_data(args.baseline, source_digest)
    if getattr(args,"facade_edits",None):
        from facade_revision import prepare_revision
        if settings["stereo_detail"]=="auto" and args.baseline:
            args.stereo_detail = settings["stereo_detail"] = read(
                args.baseline/"run.json")["settings"].get("stereo_detail","off")
        settings["facade_revision"] = prepare_revision(args,settings)
    root = new_dir(args.out)
    job = dict(format=2, status="running", settings=settings, attempts=[], source_sha256=source_digest,
               survey_sha256=survey_digest,
               started=datetime.now(timezone.utc).isoformat(), software=info, manual_review="pending")
    job["tool_sha256"] = {p.name: sha(p) for p in sorted((SKILL / "scripts").glob("*.py"))}
    save(root / "run.json", job)
    start = time.monotonic()
    event(root, "start", device=device, id=args.code)
    used = []
    action = "initial"
    previous = None
    prepared = None
    args.fit_profile = "balanced"
    for number in range(1 + args.max_repairs):
        folder = new_dir(root / f"attempt-{number:02d}")
        if action in ("vehicle_evidence", "tree_evidence", "refit_frame_with_vehicles"):
            args.observations = args.recovery_observations
        args.focus_observations = not {"refit_frame", "refit_frame_with_vehicles"}.isdisjoint(used)
        if action in ("fresh_orbit", "cpu"):
            device = "cpu"
        if action in ("refit_outlines","conservative_layout"):
            args.fit_profile = "outline" if action=="refit_outlines" else "conservative"
        if action == "refit_finishes":
            args.fit_profile = "finishes_" + args.fit_profile
        entry = dict(folder=folder.name, action=action, device=device, status="running")
        if args.observations:
            entry["observations_sha256"] = sha(args.observations)
        job["attempts"].append(entry)
        save(root / "run.json", job)
        event(root, "attempt", **entry)
        phase = "estimate"
        try:
            if sha(args.photo) != job["source_sha256"]:
                raise ValueError("Input changed during the job")
            if args.survey and sha(args.survey)!=survey_digest:
                raise ValueError("Survey changed during the job")
            if action == "fresh_orbit":
                # Only copy this job's own checked model. Never consume a user-supplied .blend.
                for name in [args.code + ext for ext in (".glb", ".json", ".topology.json")] + [
                    "village_master.blend", "village_spec.json", "input_evidence.json", "ref_clean.png", "bake.json",
                    "entrances.json",
                ]:
                    shutil.copyfile(previous / name, folder / name)
                shutil.copytree(previous / "qc", folder / "qc")
                if (previous / "survey.json").exists():
                    from fidelity import extra_files
                    for name in extra_files(previous, gallery=False):
                        if name != "bake.json" and not name.startswith("qc/"):
                            shutil.copyfile(previous / name, folder / name)
                report = evaluate(folder, settings, check_frames=False)
                phase = "geometry"
            else:
                event(root, phase, attempt=number)
                if prepared and action in ("shorten_overhangs","clear_entrances"):
                    reuse_estimate(prepared,folder)
                else:
                    estimate(folder, args, device, use_detector=bool(args.detector))
                    if settings.get("facade_revision"):
                        from facade_revision import revise_estimate
                        revise_estimate(folder,settings)
                    prepared = freeze_estimate(folder)
                evidence = read(folder / "input_evidence.json")
                event(root, "estimated", evidence=evidence)
                missing = [kind for kind in settings["expect"]
                           if not evidence["stats"].get("cars" if kind == "parked_cars" else kind)]
                issues = ["unresolved_" + k for k in missing] + framing_errors(evidence.get("source_coverage"))
                blocked = 0
                if issues:
                    report = dict(status="fail", errors=issues, evidence=evidence)
                    phase = "evidence"
                else:
                    phase = "access"
                    blocked = check_access(folder, evidence, "clear_entrances" in used, "shorten_overhangs" in used)
                    event(root, phase, **evidence["access"])
                    if blocked:
                        report = dict(status="fail", errors=["blocked_entrances"], evidence=evidence)
                if not issues and not blocked:
                    phase = "construct"
                    construct(folder, args.code, args.threads, device)
                    phase = "geometry"
                    report = evaluate(folder, settings, check_frames=False)
                    event(root, phase, errors=report["errors"], buildings=report["geometry"].get("closed"))
            if report.get("fidelity"):
                event(root, "evidence_check", profile=args.fit_profile,
                      roof_median=report["fidelity"]["roof_evidence"]["median"],
                      review=report["fidelity"]["review"], errors=report["errors"])
            diagnostic = (report.get("fidelity") and report["errors"] and
                          set(report["errors"]) == set(report["fidelity"]["errors"]) and
                          (number == args.max_repairs or not choose_repair(
                              report["errors"], available=bool(args.recovery_observations),
                              used=used, device=device, stage=phase)))
            if not report["errors"] or diagnostic:
                phase = "inspect"
                event(root, phase, attempt=number, images=26, diagnostic=bool(diagnostic))
                render(folder / (args.code + ".glb"), folder / "village_spec.json",
                       folder / "orbit", settings, device)
                report = evaluate(folder, settings)
                if report["status"] == "pass":
                    phase = "publish_local"
                    make_gallery(folder, report)
                    job["files"] = {**checksums(folder, args.code), "entrances.json": sha(folder / "entrances.json")}
                    for i in range(len(report.get("fidelity",{}).get("fit_views",{})) +
                                   len(report.get("fidelity",{}).get("holdouts",{}))):
                        name = f"qc/survey_{i:02d}_compare.png"
                        job["files"][name] = sha(folder/name)
                    job["selected"] = folder.name
                    job["status"] = "pass"
            if report.get("fidelity") and report["errors"]:
                if "angular" in report["fidelity"]:
                    make_gallery(folder, report)
                    entry["diagnostic_gallery"] = "index.html"
                else:
                    from building_review import publish
                    publish(folder, report)
        except (RuntimeError, subprocess.SubprocessError, OSError, KeyError, TypeError, ValueError) as exc:
            report = dict(status="fail", errors=[phase + "_failed"], detail=record_error(exc))
        entry.update(status=report["status"], errors=report["errors"], stage=phase)
        save(folder / "report.json", report)
        if report["status"]=="pass":
            job["files"]["report.json"] = sha(folder/"report.json")
        event(root, "result", **entry)
        if report["status"] == "pass":
            break
        next_action = choose_repair(report["errors"], available=bool(args.recovery_observations),
                                    used=used, device=device, stage=phase)
        if number == args.max_repairs or not next_action:
            job["status"] = "fail"
            job["reason"] = "repair_budget_exhausted" if next_action else "requires_new_evidence_or_fix"
            break
        entry["next"] = next_action
        action = next_action
        used.append(action)
        previous = folder
    job["elapsed_s"] = round(time.monotonic() - start, 2)
    save(root / "run.json", job)
    event(root, "finished", status=job["status"], elapsed=job["elapsed_s"], repairs=len(used))
    print(root / "run.json")
    return 0 if job["status"] == "pass" else 2


def inspect(args):
    # Independent re-render of an existing compatible export, no existing pictures copied.
    from validate import check_model, inspect_orbit
    shells = []
    geometry = check_model(args.glb, require_clearance=True, shells_for_views=shells)
    folder = new_dir(args.out)
    if geometry["errors"]:
        save(folder / "report.json", dict(status="fail", geometry=geometry))
        return 2
    render(args.glb, args.spec, folder / "orbit", rendering_args(args), args.device)
    orbit = inspect_orbit(folder / "orbit", geometry["sha256"], args.width, args.samples, shells=shells)
    report = dict(geometry=geometry, orbit=orbit, status="fail" if orbit["errors"] else "pass",
                  manual_review="pending")
    save(folder / "report.json", report)
    if not orbit["errors"]:
        from gallery import make_gallery
        make_gallery(folder, report)
    print(folder / "report.json")
    return 2 if orbit["errors"] else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    doctor = subs.add_parser("doctor", help="Inspect dependencies without downloading or installing")
    build_cmd = subs.add_parser("build", help="Start a new isolated, offline job")
    check = subs.add_parser("check", help="Repeat acceptance on the saved job, read-only")
    check.add_argument("--run", type=Path, required=True)
    compare = subs.add_parser("compare", help="Re-measure two verified GLBs against separate annotations")
    for name in ("before", "after", "out"):
        compare.add_argument("--"+name, type=Path, required=True)
    compare.add_argument("--labels", type=Path, help="Separate survey of reference roof polygons only")
    combine = subs.add_parser("combine", help="Combine a camera survey with same-photo masks")
    for name in ("photo", "capture", "masks", "out"):
        combine.add_argument("--"+name, type=Path, required=True)
    combine.add_argument("--fit-masks", nargs=2, action="append", default=[], metavar=("VIEW_ID","JSON"))
    inspect_cmd = subs.add_parser("inspect", help="Render an exported GLB with the matching specification")
    for cli in (doctor, build_cmd):
        cli.add_argument("--photo", type=Path, required=cli is build_cmd)
        cli.add_argument("--pbr", type=Path, help="Directory of cached material triplets")
        cli.add_argument("--detector", type=Path, help="Existing local GroundingDINO model directory")
    for cli in (build_cmd, inspect_cmd):
        cli.add_argument("--out", type=Path, required=True)
        cli.add_argument("--samples", type=limited(2, 128), default=6)
        cli.add_argument("--width", type=limited(480, 2880), default=960)
        cli.add_argument("--threads", type=limited(1, 128), default=8)
        cli.add_argument("--device", choices=("auto", "cpu"), default="auto")
    build_cmd.add_argument("--code", default="PHOTO3D")
    build_cmd.add_argument("--expect", nargs="+", choices=("cars", "trees"), default=[])
    build_cmd.add_argument("--observations", type=Path, help="Pixel-matched detection JSON")
    build_cmd.add_argument("--survey", type=Path, help="Image-bound roof outlines, wall corrections and calibrated views")
    build_cmd.add_argument("--quality", choices=("structure","reference","multiview"),default="structure",
                           help="Independent evidence requirements in addition to physical checks")
    build_cmd.add_argument("--baseline", type=Path, help="Compare against a verified run on the identical source")
    build_cmd.add_argument("--facade-edits", type=Path, help="Apply reviewed openings or finishes only to the same reconstructed layout")
    build_cmd.add_argument("--stereo-detail", choices=("auto","required","off"), default="auto",
                           help="Measure walls, openings and hip roofs on calibrated fit photos. Required fails without measurements.")
    survey_cmd = subs.add_parser("survey", help="Create a bound survey from explicit roof polygons or an empty template")
    survey_cmd.add_argument("--photo", type=Path, required=True)
    survey_cmd.add_argument("--out", type=Path, required=True)
    survey_cmd.add_argument("--labels", type=Path, help="List of polygons or reviewed roof records")
    survey_cmd.add_argument("--source", choices=("project","reviewed"), default="reviewed")
    build_cmd.add_argument("--recovery-observations", type=Path, help="Use matched observations on missing cars or trees")
    build_cmd.add_argument("--storeys", type=int, choices=(1, 2))
    build_cmd.add_argument("--max-repairs", type=limited(0, 3), default=2)
    inspect_cmd.add_argument("--glb", type=Path, required=True)
    inspect_cmd.add_argument("--spec", type=Path, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.command == "doctor":
        report = diagnose(args.photo, args.detector, args.pbr)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    if args.command == "build":
        return build(args)
    if args.command == "compare":
        from comparison import write_result
        write_result(args)
        return 0
    if args.command in ("survey","combine"):
        from survey import template, combine_capture
        data = (template(args.photo, args.labels, args.source) if args.command=="survey" else
                combine_capture(args.photo, args.capture, args.masks, args.out, args.fit_masks))
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        print(args.out)
        return 0
    if args.command == "inspect":
        return inspect(args)
    from validate import check_run
    report = check_run(args.run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, IndexError, ImportError, TypeError, AttributeError, OSError, ValueError,
            RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "fail", "reason": record_error(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
