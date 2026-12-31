"""Evaluate vertices on balcony fronts and triangular gables in independent photographs.

Use after freezing the export. This is an external review tool. It never updates
any run, feeds marks back to the estimator or assumes the rail is opaque.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"), str(ROOT / "tools/blender_village")]

from check_facades import compare, reserve_camera
from photo3d_geometry import check_model, sha
from projection import project
from structure_solids import basis, components, solids
from validate import check_run, code_of, read


_ORDERS = np.asarray(tuple(permutations(range(3))))
_SPLITS = {
    3: (((0, 1, 2),),),
    4: (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))),
}


class _Triangles:
    """Match a whole face against exported triangles, consuming each triangle at most once."""

    def __init__(self, mesh):
        self.xyz = np.asarray(mesh, float)
        if self.xyz.ndim != 3 or self.xyz.shape[1:] != (3, 3) or not np.isfinite(self.xyz).all():
            raise ValueError("Expected exported triangle coordinates")
        self.centres = cKDTree(self.xyz.mean(axis=1))
        self.used = set()

    def take(self, face, tolerance=.003):
        # Blender can triangulate a quad along either diagonal, and change vertex order.
        # A pair of overlapping triangles sharing a boundary edge cannot cover the quad.
        for split in _SPLITS[len(face)]:
            matched = set()
            worst = 0.
            for corners in split:
                target = face[list(corners)]
                candidates = self.centres.query_ball_point(target.mean(axis=0), tolerance)
                best = None
                for i in candidates:
                    if i in self.used or i in matched:
                        continue
                    errors = np.linalg.norm(self.xyz[i][_ORDERS] - target, axis=2)
                    error = float(errors.max(axis=1).min())
                    if error <= tolerance and (best is None or error < best[0]):
                        best = (error, i)
                if best is None:
                    break
                worst = max(worst, best[0])
                matched.add(best[1])
            else:
                self.used.update(matched)
                return worst
        raise ValueError("No complete triangle cover in the exported mesh")


def verify_structure_faces(spec, meshes):
    """Check actual surfaces of every measured balcony and cross gable, even out of view."""
    pool = {}
    counts = defaultdict(int)
    largest = 0.
    for building in spec["buildings"]:
        for row in components(building):
            if row["kind"] not in ("balcony", "porch", "cross_gable", "ridge_fittings", "service_return",
                                  "party_screen","end_deck","plant_box","revisit_frame","sampled_glass",
                                  "lower_landing","end_transition","textured_base","panel_ribs","screen_plant"):
                continue
            for material, points, faces in solids(building, row):
                name = "Measured_" + material
                if name not in pool:
                    if name not in meshes:
                        raise ValueError("Missing exported surface " + name)
                    pool[name] = _Triangles(meshes[name])
                for indices in faces:
                    try:
                        error = pool[name].take(points[list(indices)])
                    except ValueError as exc:
                        location = f"{building['id']}/{row['edge']}/{row['kind']}/{name}"
                        raise ValueError(f"Incomplete surface at {location}") from exc
                    largest = max(largest, error)
                    counts[material] += 1
    return dict(faces=sum(counts.values()), materials=dict(counts),
                triangles=sum(len(q.used) for q in pool.values()), max_error_m=largest)


def fronts(spec, meshes, camera, size, *, gables=False, separate=False):
    """Use verified GLB vertices from the slab, top handrail or triangular front."""
    clip = box(0., 0., size[0] - 1., size[1] - 1.)
    eye = -np.asarray(camera["r_cw"]).T @ camera["t_cw"]
    coordinates = meshes.get("Measured_Deck")
    tree = cKDTree(np.unique(coordinates.reshape(-1, 3), axis=0)) if coordinates is not None else None
    pediments = meshes.get("Measured_Gable")
    gable_tree = cKDTree(np.unique(pediments.reshape(-1, 3), axis=0)) if gables and pediments is not None else None
    shapes = defaultdict(dict)
    if separate:
        verify_structure_faces(spec,meshes)
    for b in spec["buildings"]:
        for index, ledge in enumerate([*b.get("stereo_structures", []),*b.get("revisit_structures", [])]):
            if gables and ledge["kind"] == "cross_gable":
                if gable_tree is None:
                    raise ValueError("Missing gable mesh")
                point, axes = basis(b, ledge)
                if (eye - point) @ axes[2] < .33:
                    continue
                solid, = [xyz for material, xyz, _ in solids(b, ledge) if material == "Gable"]
                delta, indices = gable_tree.query(solid[:3])
                if len(set(indices)) != 3 or max(delta) > .003:
                    raise ValueError("Missing gable front in exported mesh")
                uv, depth = project(gable_tree.data[indices], camera)
                if min(depth) <= .1:
                    continue
                poly = Polygon(uv)
                if poly.is_valid and poly.intersects(clip) and poly.intersection(clip).area > 2.:
                    shapes["gable"][f"{b['id']}/{ledge['edge']}/{index}"] = poly.intersection(clip)
                continue
            if ledge["kind"] not in ("balcony","porch","end_deck","lower_landing"):
                continue
            if tree is None:
                raise ValueError("Missing balcony mesh")
            point, axes = basis(b, ledge)
            if (eye - point) @ axes[2] < ledge["depth"] + .01:
                continue
            # Work in local wall coordinates. A central privacy divider and
            # posts extending to the ground do not form the balcony front.
            parts = [xyz for material, xyz, _ in solids(b, ledge) if material == "Deck"]
            local = (np.concatenate(parts) - point) @ axes.T
            span = np.abs(local[:, 0] - ledge["x"])
            edge = local[(abs(span - .5 * ledge["width"]) < .001) &
                         (local[:, 2] > ledge["depth"] - .12)]
            if len(edge) < 4:
                raise ValueError("Missing slab or handrail vertices")
            rect = []
            for extremes in (edge[:, 1].min(), edge[:, 1].max()):
                row = edge[abs(edge[:, 1] - extremes) < 1.e-4]
                row = row[row[:, 2] >= row[:, 2].max() - 1.e-4]
                rect.extend([row[row[:, 0].argmin()], row[row[:, 0].argmax()]])
            corners = np.asarray(rect)[[0, 1, 3, 2]] @ axes + point
            delta, indices = tree.query(corners)
            if len(set(indices)) != 4 or max(delta) > .003:
                raise ValueError("Balcony edge is not present in the exported mesh")
            # A shared slab can have two fronts. The default remains the
            # original whole front. The optional subdivision requires a
            # verified divider with a full usable bay on each side.
            actual=(tree.data[indices]-point)@axes.T
            left=ledge["x"]-.5*ledge["width"]
            right=left+ledge["width"]
            cuts=[left,right]
            if separate:
                cuts[1:1]=sorted({s["x"] for s in ledge.get("partitions",())
                                  if left+1.35<s["x"]<right-1.35 and s["top"]>ledge["top"]+1.10})
            for part,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
                corners=tree.data[indices]
                if len(cuts)>2:
                    local=actual.copy()
                    local[:,0]=np.clip(local[:,0],lo,hi)
                    corners=local@axes+point
                uv, depth = project(corners, camera)
                if min(depth) <= .1:
                    continue
                poly = Polygon(uv)
                if not poly.is_valid or not poly.intersects(clip):
                    continue
                cropped = poly.intersection(clip)
                if cropped.area > 2.:
                    key = f"{b['id']}/{ledge['edge']}/{index}"
                    if len(cuts)>2:
                        key+=f"/{part}"
                    shapes["balcony"][key] = cropped
    return shapes


def validate_labels(data):
    labels = data.get("regions", [])
    mode = data.get("format")
    counts = {"balcony": 4}
    if mode == "photo3d-projection-outline/1":
        counts["gable"] = 3
    if (mode not in ("photo3d-balcony-outline/1", "photo3d-projection-outline/1") or not labels or
            len({a["id"] for a in labels}) != len(labels)):
        raise ValueError("Expected distinct balcony ids")
    limits = box(0., 0., *data["size"])
    for mark in labels:
        poly = Polygon(mark["polygon"])
        if (not poly.is_valid or not limits.covers(poly) or
                len(mark["polygon"]) != counts.get(mark["kind"]) or poly.area < 2.):
            raise ValueError("Expected a visible four-corner balcony or three-corner gable")
    return labels


def audit(run, plan, labels):
    report = check_run(run)
    if report["status"] != "pass":
        raise ValueError("A complete checked export is required")
    data = read(run / "run.json")
    path = run / data["selected"]
    spec, survey = read(path / "village_spec.json"), read(path / "survey.json")
    meshes = {}
    model = path / (code_of(data["settings"]["code"]) + ".glb")
    geometry = check_model(model, require_clearance=True, mesh_output=meshes)
    if geometry["errors"] or geometry["sha256"] != report["geometry"]["sha256"]:
        raise ValueError("Unverified GLB")
    surfaces = verify_structure_faces(spec, meshes)
    reviews = []
    for file in labels:
        raw = read(file)
        marks = validate_labels(raw)
        key, camera, image = reserve_camera(plan, survey, raw)
        record, = [q for q in read(plan)["views"] if q["sha256"] == sha(image)]
        if record["size"] != raw["size"]:
            raise ValueError("Resolution mismatch")
        results = compare(fronts(spec, meshes, camera, raw["size"],
                                 gables=raw["format"] == "photo3d-projection-outline/1"), marks)
        reviews.append(dict(camera=key, image_sha256=sha(image), labels_sha256=sha(file),
                            source=record["name"], **results))
    return dict(glb_sha256=geometry["sha256"], plan_sha256=sha(plan), views=reviews,
                structure_faces=surfaces, scope="diagnostic_only", manual_review="pending",
                caveat="Front envelope only. No occlusion subtraction, deck depth or rail transparency score.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "plan", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    result = audit(args.run, args.plan, args.labels)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
    for view in result["views"]:
        print(view["source"], view["kinds"])
