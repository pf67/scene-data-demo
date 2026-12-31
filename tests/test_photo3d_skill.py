"""Offline negative controls and integration checks for the portable photo3d skill."""
from __future__ import annotations

import hashlib
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/photo-to-realistic-3d/scripts"))
from photo3d_geometry import active_nodes, check_model, count_solids, minimum_span, read_glb, sha, shell_metrics
from photo3d import choose_repair, main, check_access, checksums
from entrances import entrances, access_report
from roof_clearance import fit_overhangs, overlaps
from roof_context import refine_roofs, patch_support
from stages import matched_observations, save
from validate import check_run, code_of, inspect_orbit, framing_errors, frame_coverage
from tools.package_photo3d_skill import package, NAME


class Photo3DTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def test_portable_bundle_is_reproducible_and_has_no_old_results(self):
        a, b = self.temp / "a.zip", self.temp / "b.zip"
        package(a)
        package(b)
        self.assertEqual(sha(a), sha(b))
        with ZipFile(a) as z:
            z.extractall(self.temp)
            files = json.loads(z.read(NAME + "/manifest.json"))
            for rel, digest in files.items():
                self.assertTrue(rel.endswith((".py", ".yaml", ".md")) or rel == "assets/point-viewer.html", rel)
                if rel == "assets/point-viewer.html":
                    template = z.read(NAME + "/" + rel)
                    self.assertIn(b"@POINTS@",template)
                    self.assertIn(b"default-src 'none'",template)
                    self.assertNotIn(b"https://",template)
                self.assertEqual(sha(self.temp / NAME / rel), digest)
            self.assertIn("runtime/tools/blender_village/facade_geometry.py", files)
        # No repository on sys.path, no Blender or inference required here.
        dest = self.temp / NAME
        command = ("import sys;sys.path.insert(0,'scripts');from preflight import runtime;"
                   "sys.path.insert(0,str(runtime()/'tools/blender_village'));"
                   "import reconstruct_from_photo, photo3d, validate, gallery;"
                   "assert runtime().name=='runtime'")
        subprocess.run([sys.executable, "-I", "-B", "-c", command], cwd=dest, check=True)

    def test_annotations_bound_to_exact_photo_and_box_ranges(self):
        source, response = self.temp / "input.png", self.temp / "detector.json"
        Image.new("RGB", (150, 120), (45, 120, 230)).save(source)
        data = dict(source_sha256=sha(source), size=[150, 120], cars=[[10, 20, 40, 50, .56]])
        save(response, data)
        normalized = matched_observations(source, response, self.temp)
        pixels = hashlib.sha256(Image.open(source).convert("RGB").tobytes()).hexdigest()
        self.assertEqual(json.loads(normalized.read_text())["images"][pixels]["cars"], data["cars"])
        for changed in [dict(source_sha256="x"), dict(size=[120, 150]),
                        dict(cars=[[10, 10, 9, 30, .4]]), dict(cars=[[0, 0, 10, 9, 2]]),
                        dict(trees=[[15, 40, 50, 121, .8]])]:
            save(response, {**data, **changed})
            with self.assertRaises(ValueError):
                matched_observations(source, response, self.temp)

    def test_observed_crowns_ignore_duplicates_roads_and_implausible_boxes(self):
        sys.path.insert(0, str(ROOT / "tools/blender_village"))
        try:
            from tree_evidence import add_observed_trees
        finally:
            sys.path.pop(0)
        c, s = 2 / np.sqrt(5), 1 / np.sqrt(5)
        pose = {"eye_w":[0.,10.,20.], "r_cw":[[1.,0.,0.],[0.,-c,s],[0.,-s,-c]]}
        k = np.array([[300.,0,200.],[0,300.,200.],[0,0,1.]])
        tree = [175,120,225,207,.84]
        rows = [tree, tree, [175,120,225,207,.22], [5,1,390,385,.95]]
        def check(road):
            trees = []
            result = add_observed_trees({"bounds_xz":[-15,15,-15,15]}, rows, pose, k, [400,400],
                                        [],trees,[],[],road,[])
            self.assertEqual(len(trees),result["placed"])
            return result
        result = check({})
        self.assertEqual([result[k] for k in ("weak_or_unscaled","duplicate","placed")], [2,1,1])
        blocked = check({"road_polygon_xz":[[-4,-4],[4,-4],[4,4],[-4,4]]})
        self.assertEqual(blocked["obstructed"],2)
        self.assertEqual(blocked["placed"],0)

    def test_preflight_reports_missing_modules_without_installing_anything(self):
        cli = ROOT / "skills/photo-to-realistic-3d/scripts/photo3d.py"
        result = subprocess.run([sys.executable, "-B", "-S", str(cli), "doctor"],
                                capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("PIL", json.loads(result.stdout)["modules_missing"])

    def test_oblique_slabs_and_separate_flat_cards_are_not_volumes(self):
        plane = np.array([[0.,1.,0.],[4.,1.,4.],[4.,4.,4.],[0.,4.,0.]])
        slab = np.vstack([plane, plane + [0.,0.,.012]])
        self.assertGreater(np.ptp(slab, axis=0).min(), 2)
        self.assertLess(minimum_span(slab), .02)
        points = np.vstack([plane, plane + [0.,0.,3.]])
        faces = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        counts = Counter()
        for name in ("Village_Crown_Volumes_North", "Parked_Cars_Glass", "Parked_Cars_blue"):
            count_solids(name, points, faces, counts)
        self.assertFalse(counts)

    def test_entrance_repair_only_excludes_conflicting_unmeasured_shrubs(self):
        building = dict(id="A", index=5, archetype="gable_slate_tile", roof_swatch="slate_roof",
                        points_3d=[[0,5,0],[15,5,0],[15,5,6],[0,5,6]],
                        walls=[dict(role="facade", neighbor_gap_m=3, length_m=x) for x in [15,6,15,6]])
        spec = dict(buildings=[building], shrubs=[])
        _, _, door, _, normal, _ = next(entrances(spec))
        blocked = {"xz":(door + .85*normal).tolist(), "radius_m":.7}
        clear = {"xz":(door + 3*normal).tolist(), "radius_m":.7}
        spec["shrubs"] = [blocked, clear]
        self.assertEqual(access_report(spec)["shrubs"], [0])
        dest = self.temp / "village_spec.json"
        save(dest, spec)
        self.assertEqual(check_access(self.temp, {}, False), 1)
        self.assertEqual(json.loads(dest.read_text()), spec)
        self.assertEqual(choose_repair(["blocked_entrances"], available=False, used=[],
                                       device="cpu", stage="access"), "clear_entrances")
        self.assertEqual(check_access(self.temp, {}, True), 0)
        self.assertEqual(json.loads(dest.read_text())["shrubs"], [clear])
        self.assertEqual(json.loads((self.temp / "entrances.json").read_text())["excluded_shrubs"], [blocked])
        blocked["measured"] = True
        save(dest, spec)
        with self.assertRaises(ValueError):
            check_access(self.temp, {}, True)
        self.assertEqual(json.loads(dest.read_text()), spec)

    def test_manifest_cannot_drop_one_checksum(self):
        folder = self.temp / "attempt-00"
        folder.mkdir()
        meta = {"selected":folder.name, "attempts":[{"folder":folder.name, "status":"pass","errors":[]}],
                "status":"pass","files":{"X.json":"changed"}, "settings":{"code":"X"}}
        save(self.temp / "run.json", meta)
        with patch("validate.evaluate", return_value={"errors":[], "status":"pass"}):
            result = check_run(self.temp)
        self.assertEqual(result["status"], "fail")
        self.assertIn("incomplete_manifest", result["errors"])
        self.assertIn("artifact_changed:X.glb", result["errors"])

    def test_rims_respect_neighbor_distance_and_triangle_intersections(self):
        def house(x):
            return {"id":str(x), "points_3d":[[x,5,0],[x+8,5,0],[x+8,5,9],[x,5,9]],
                    "ridge_rise":1.5}
        rows = [house(0), house(8.34), house(35)]
        spec = {"buildings":rows}
        self.assertEqual(fit_overhangs(spec), ["0", "8.34"])
        self.assertLess(rows[0]["eave_factors"][1], .3)
        self.assertEqual(rows[0]["eave_factors"][3], 1.)
        self.assertNotIn("eave_factors", rows[2])
        tri = np.array([[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]]])
        # Disjoint triangles can share a bounding box and a plane.
        self.assertFalse(overlaps(tri, tri+[1.2,1.2,0]))
        self.assertFalse(overlaps(tri, tri+[0,0,.002]))
        self.assertTrue(overlaps(tri, tri+[.2,.2,0]))
        self.assertTrue(overlaps(tri, np.array([[[.2,.2,-1],[.2,.2,1],[.8,.2,1]]])))

    def test_far_horizon_cannot_move_the_map_away_from_the_photo(self):
        sys.path.insert(0, str(ROOT / "tools/blender_village"))
        try:
            from reconstruct_from_photo import observed_window, source_coverage
        finally:
            sys.path.pop(0)
        z = np.r_[np.linspace(-520,-320,300), np.linspace(-65,74,9700)]
        points = np.column_stack([np.sin(z)*12, np.zeros_like(z), z])
        valid = np.ones(len(points), bool)
        pose = dict(pts_world=points, valid_mask_flat=valid)
        _, center = observed_window(points, valid)
        def coverage(at):
            res = source_coverage(pose, np.ones((100,100)), dict(bounds_xz=(-120,120,at-120,at+120)))
            res["outside_cars"]=0
            return res
        self.assertIn("insufficient_photo_coverage", framing_errors(coverage(-220)))
        self.assertFalse(framing_errors(coverage(center)))
        self.assertTrue(framing_errors({**coverage(center), "outside_cars":1}))
        errors = ["insufficient_photo_coverage", "unresolved_parked_cars"]
        action = choose_repair(errors, available=True, used=[], device="cpu", stage="evidence")
        self.assertEqual(action, "refit_frame_with_vehicles")
        self.assertIsNone(choose_repair(errors, available=True, used=[action], device="cpu", stage="evidence"))

    def test_image_variation_alone_cannot_pass_an_empty_orbit_view(self):
        frame = dict(eye=[0,1,10], target=[0,1,0], lens_mm=36)
        shell = np.array([[-3,0,0],[3,0,0],[3,4,0],[-3,4,0]], float)
        self.assertFalse(frame_coverage([shell], [frame])["sparse_angles"])
        self.assertEqual(frame_coverage([shell+[36,0,0]], [frame])["sparse_angles"], [0])

    def test_ambiguous_roofs_preserve_height_and_observed_slopes(self):
        path = self.temp / "photo.png"
        Image.new("RGB", (200,200), (142,128,118)).save(path)
        cam = dict(fx=100, fy=100, cx=100, cy=100, r_cw=np.eye(3).tolist(), t_cw=[0,0,12])
        houses = [dict(id=str(i), roof_swatch="terracotta_tile", height_m=4., height_source="depth",
                       observed_roof_rgb=[142,128,118], roof_profile_source="depth" if i<6 else "estimated",
                       ridge_rise=0. if i<3 else 1.5, points_3d=[[-3,4,-2],[3,4,-2],[3,4,2],[-3,4,2]])
                  for i in range(8)]
        houses[-1]["observed_roof_rgb"]=[200,85,36]
        refine_roofs({"buildings":houses, "cameras":[cam]},path)
        self.assertEqual(houses[5]["ridge_rise"], 1.5)
        self.assertEqual(houses[6]["ridge_rise"], 0.)
        self.assertEqual(houses[6]["height_m"], 5.5)
        self.assertEqual(houses[7]["ridge_rise"], 1.5)

    def test_local_roof_colour_requires_sustained_support(self):
        cam = dict(fx=100, fy=100, cx=100, cy=100, r_cw=np.eye(3).tolist(), t_cw=[0,0,12])
        roof = dict(points_3d=[[-3,4,-3],[3,4,-3],[3,4,3],[-3,4,3]],ridge_rise=1)
        image = np.full((200,200,3),130,np.uint8)
        image[130:133,98:102]=[180,90,65]
        self.assertIsNone(patch_support(roof,image,cam)[0])
        image[110:160,:]=[140,99,89]
        self.assertEqual(patch_support(roof,image,cam)[0], "terracotta_tile")
        image[110:160,:]=[50,85,120]
        self.assertEqual(patch_support(roof,image,cam)[0], "corrugated_blue")

    def test_repair_cpu_rerender_does_not_regenerate_or_discard_valid_geometry(self):
        source = self.temp / "photo.png"
        Image.new("RGB", (256, 256)).save(source)
        out = self.temp / "job"
        def estimate(folder, args, device, use_detector):
            save(folder/"input_evidence.json",{
                "source_coverage":{"used":.98,"in_bounds":1.,"foreground":.99,"outside_cars":0},
                "stats":{"cars":1, "trees":1}})
            save(folder/"village_spec.json",{"buildings":[],"shrubs":[]})
            (folder/"ref_clean.png").write_bytes(source.read_bytes())
        def construct(folder, code, threads, device):
            (folder/"qc").mkdir()
            for name in [code+".glb",code+".json",code+".topology.json","village_master.blend",
                         "bake.json","qc/01_ref_raw.png","qc/qc_metrics.json"]:
                (folder/name).write_bytes(b"mock")
        def render(glb, spec, dest, settings, device):
            dest.mkdir()
            save(dest/"views.json", {"device":device})
        def evaluate(folder, settings, check_frames=True):
            self.assertEqual(settings["expect"], ["parked_cars","trees"])
            if not check_frames:
                return dict(errors=[],geometry={"closed":1},status="geometry_only")
            if folder.name == "attempt-00":
                return dict(errors=["incomplete_orbit"],status="fail")
            return dict(errors=[],status="pass")
        with patch("photo3d.diagnose",return_value={"ok":True,"gpu_free_mib":6000}), \
             patch("photo3d.estimate",side_effect=estimate) as prepare, \
             patch("photo3d.construct",side_effect=construct) as model, \
             patch("photo3d.render",side_effect=render) as renders, \
             patch("validate.evaluate",side_effect=evaluate), patch("gallery.make_gallery"):
            self.assertEqual(main(["build","--photo",str(source),"--out",str(out),
                                   "--expect","cars","trees"]),0)
        prepare.assert_called_once()
        model.assert_called_once()
        self.assertEqual(renders.call_count,2)
        run=json.loads((out/"run.json").read_text())
        self.assertEqual(run["selected"], "attempt-01")
        self.assertEqual(run["attempts"][1]["device"],"cpu")
        self.assertEqual(run["attempts"][0]["errors"],["incomplete_orbit"])
        self.assertEqual(checksums(out/"attempt-00","PHOTO3D")["PHOTO3D.glb"],run["files"]["PHOTO3D.glb"])

    def test_reject_broken_glb_and_collapsed_parent_transform(self):
        bad = self.temp / "bad.glb"
        bad.write_bytes(b"glTF" + bytes(100))
        with self.assertRaises(ValueError):
            read_glb(bad)
        doc = {"nodes":[{"scale":[1,0,1],"children":[1]},{"mesh":0}],"meshes":[{}]}
        with self.assertRaises(ValueError):
            list(active_nodes(doc, {"nodes":[0]}))

    def test_shell_uses_geometry_not_advertised_counts(self):
        vertices = np.array([[0,0,0],[0,1,0],[1,0,0],[0,0,1]], dtype=float)
        faces = np.array([[0,1,2],[1,0,3],[0,2,3],[2,1,3]])
        bad, degen, volume, reveals = shell_metrics(vertices, faces)
        self.assertEqual((bad, degen, reveals), (0,0,0))
        self.assertAlmostEqual(volume, 1/6)
        self.assertGreater(shell_metrics(vertices, faces[:-1])[0], 0)
        self.assertLess(shell_metrics(vertices, faces[:,::-1])[2], 0)

    def test_repair_has_budget_and_never_drops_expectations(self):
        source = self.temp / "input.png"
        Image.new("RGB",(128,128)).save(source)
        detection = self.temp / "detector.json"
        save(detection, {"source_sha256":sha(source), "size":[128,128], "cars":[]})
        def empty(folder, args, device, use_detector):
            save(folder / "input_evidence.json", {"stats":{"cars":0}})
        for budget in (0, 1, 3):
            out = self.temp / f"job{budget}"
            argv = ["build","--photo",str(source),"--out",str(out),"--max-repairs",str(budget),
                    "--expect","cars","--recovery-observations",str(detection)]
            with patch("photo3d.diagnose",return_value={"ok":True,"gpu_free_mib":0}), \
                 patch("photo3d.estimate", side_effect=empty), patch("photo3d.construct") as build:
                self.assertEqual(main(argv), 2)
                build.assert_not_called()
                with self.assertRaises(FileExistsError):
                    main(argv)
            manifest = json.loads((out/"run.json").read_text())
            self.assertEqual(manifest["settings"]["expect"],["parked_cars"])
            self.assertEqual(len(manifest["attempts"]), min(1 + budget, 2))
            self.assertEqual(manifest["status"],"fail")
            self.assertTrue((out/"attempt-00/report.json").is_file())
            with self.assertRaises(ValueError):
                check_run(out)
        for error in ("open_or_invalid_shell","whole_image_projection","missing_window_depth"):
            self.assertIsNone(choose_repair([error], available=True, used=[], device="cpu", stage="geometry"))

    def test_frame_substitution_and_camera_relabelling_are_detected(self):
        frames = []
        rng = np.random.default_rng(321)
        for i in range(26):
            angle = np.deg2rad(i*15)
            name = f"view_{i:03d}.jpg" if i < 24 else ["street.jpg","top.jpg"][i-24]
            file = self.temp / name
            Image.fromarray(rng.integers(0,255,(90,144),dtype=np.uint8)).save(file)
            frames.append({"eye":[10*np.sin(angle),5,10*np.cos(angle)],"target":[0,0,0],
                           "degrees":i*15,"lens_mm":36,"filename":name,"sha256":sha(file)})
        manifest = dict(glb_sha256="original",renderer="CYCLES",from_export=True,
                        samples=6,width=144,height=90,frames=frames)
        views = self.temp/"views.json"
        save(views,manifest)
        self.assertFalse(inspect_orbit(self.temp,"original",144,6)["errors"])
        (self.temp/"view_012.jpg").write_bytes((self.temp/"view_000.jpg").read_bytes())
        frames[6]["eye"]=frames[12]["eye"]
        save(views,manifest)
        errors=inspect_orbit(self.temp,"other",144,6)["errors"]
        self.assertTrue({"camera_geometry","orbit_source_mismatch","frame_changed:view_012.jpg","repeated_frames"} <= set(errors))
        frames.pop(5)
        save(views,manifest)
        self.assertIn("incomplete_orbit", inspect_orbit(self.temp,"original",144,6)["errors"])

    def test_ids_cannot_escape_run_directory(self):
        for code in ("..","foo/bar",r"C:\data","a" * 49):
            with self.assertRaises(ValueError):
                code_of(code)
        self.assertEqual(code_of("Town_2"),"Town_2")

    def test_current_examples_when_available(self):
        for code in ("UK_VILLAGE_HD","VILLAGE_BLENDER"):
            path = ROOT / "assets/scene_meshes" / (code + ".glb")
            if not path.exists():
                self.skipTest("Optional built GLB not present")
            model = check_model(path,expected=["parked_cars","trees"])
            self.assertFalse(model["errors"])
            self.assertGreaterEqual(model["window_return_edges"],4*model["openings"]["window"])
            self.assertEqual(model["closed"],model["buildings"])
            self.assertEqual(model["solids"]["tyres"], model["objects"]["parked_cars"]*4)
            self.assertEqual(model["solids"]["tree_crowns"], model["objects"]["trees"])
            self.assertGreater(model["triangles"],1000)
