"""Create an offline, model-neutral skill archive from this checkout, without user content."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "photo-to-realistic-3d"
SKILL = ROOT / "skills" / NAME
VILLAGE = ("reconstruct_from_photo", "reconstruct_bev_dsm", "prepare_evidence", "vehicle_evidence",
           "layout_solver", "fetch_pbr_assets", "site_features", "facade_geometry", "build_village", "tree_evidence",
           "bake_multiview", "surface_evidence", "export_bake_buffers", "export_village", "visual_qc",
           "render_inspection", "fit_sun", "structure_solids", "stereo_crowns", "render_policy", "layered_roof",
           "site_grades", "stepped_shell", "garden_litter", "border_plants")
HOST = ("photo3d", "preflight", "stages", "gallery", "photo3d_geometry", "validate", "render_glb", "detect",
        "entrances", "roof_clearance", "roof_context", "estimate_scene", "layout_fit", "projection",
        "survey", "segment", "details", "fidelity", "building_review", "eave_lines", "roof_recovery",
        "street_evidence", "calibrated", "metric_pose", "stereo_capture", "comparison", "view_details",
        "stereo_roofs", "canopy", "street_props", "ground_materials", "measure", "revisit", "measured_objects",
        "roof_groups", "check_holdout", "facade_revision", "stereo_envelope", "facade_scan", "facade_checks",
        "check_facades", "stereo_structures", "new_views", "stereo_basins", "roof_fragments", "field_paint",
        "matched_views", "cpu_run", "courtyard_visibility", "twig_layers", "mullions",
        "garage_pairs", "aligned_rows", "deck_probe", "clipped_ends", "gable_plane", "bright_panes",
        "plan_revisits", "capture_revisits", "revisit_depth", "wing_extension", "low_terrace", "end_returns",
        "wall_fusion", "yard_grade", "roof_courses", "side_survey", "coat_balance", "ground_border",
        "siding_rhythm", "pane_finish", "lawn_finish", "end_aprons", "screening", "shaded_ground",
        "secondary_landings", "revisit_frames", "wing_steps", "yard_profiles", "finish_fragments", "occluded_heads",
        "glass_samples", "yard_cover", "roof_junctions", "rail_finish", "ambient_probes", "terminal_returns",
        "terminal_platforms", "transverse_garage", "garage_frames")


def sources():
    for rel in ("SKILL.md", "agents/openai.yaml", "references/environment.md", "assets/point-viewer.html",
                "references/method.md", "references/acceptance.md", "references/survey.md", "references/capture.md",
                "references/facades.md", "references/revisits.md",
                *("scripts/" + s + ".py" for s in HOST)):
        yield rel, SKILL / rel
    for directory, names in [("blender_village", VILLAGE),
                             ("blender_bridge", ("bridge_client", "blender_bridge_addon"))]:
        for stem in names:
            rel = f"tools/{directory}/{stem}.py"
            yield "runtime/" + rel, ROOT / rel


def check_dependencies(entries):
    """Local imports, including optional branch imports, must survive packaging."""
    roots=(SKILL/"scripts", ROOT/"tools/blender_village", ROOT/"tools/blender_bridge")
    available={Path(key).stem for key in entries if key.endswith(".py")}
    for name,payload in entries.items():
        if not name.endswith(".py"):
            continue
        dependencies=set()
        for node in ast.walk(ast.parse(payload,filename=name)):
            if isinstance(node,ast.Import):
                dependencies.update(alias.name.split(".")[0] for alias in node.names)
            if isinstance(node,ast.ImportFrom) and node.module:
                dependencies.add(node.module.split(".")[0])
        for dep in sorted(dependencies-available):
            # The standalone reconstruction CLI also offers synthesized views.
            # The skill calls its measurement code only and never ships this provider.
            if (name,dep)==("runtime/tools/blender_village/reconstruct_from_photo.py","synthesize_multiview"):
                continue
            if any((folder/(dep+".py")).is_file() for folder in roots):
                raise ValueError(f"{name} requires an unpackaged local module {dep}")


def package(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    for rel, origin in sources():
        entries[rel] = origin.read_text(encoding="utf-8").encode("utf-8")
    check_dependencies(entries)
    manifest = {path: hashlib.sha256(value).hexdigest() for path, value in entries.items()}
    entries["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    with ZipFile(out, "x") as handle:
        for rel, payload in sorted(entries.items()):
            item = ZipInfo(NAME + "/" + rel, date_time=(2026, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            handle.writestr(item, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(json.dumps(dict(path=str(out), entries=len(entries), sha256=hashlib.sha256(out.read_bytes()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New ZIP path")
    package(parser.parse_args().out)
