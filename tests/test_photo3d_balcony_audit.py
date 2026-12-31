"""CPU-only tests for the read-only projection of exported balcony fronts."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_photo3d_balconies import compare, fronts, solids, validate_labels, verify_structure_faces


class CheckBalconies(unittest.TestCase):
    def setUp(self):
        feature = dict(kind="balcony", x=6., width=4., depth=2.3, top=3.1, edge=0)
        building = dict(id="a", footprint_xz=[[-6, 4], [6, 4], [6, -4], [-6, -4]],
                        stereo_structures=[feature])
        self.spec = dict(buildings=[building])
        self.camera = dict(r_cw=np.diag([1., -1., -1.]), t_cw=[0., 4., 18.],
                           fx=460., fy=460., cx=320., cy=240.)
        self.vertices = np.concatenate([pts for key, pts, _ in solids(building, feature) if key == "Deck"])
        self.meshes = {"Measured_Deck": self.vertices}

    def test_front_matches_one_label_only_and_rejects_missing_vertices(self):
        shapes = fronts(self.spec, self.meshes, self.camera, [640, 480])
        poly = shapes["balcony"]["a/0/0"]
        mark = dict(id="doorway", kind="balcony", polygon=list(poly.exterior.coords)[:4])
        validate_labels(dict(format="photo3d-balcony-outline/1", regions=[mark], size=[640, 480]))
        result = compare(shapes, [mark, dict(mark, id="other")])
        self.assertEqual(result["kinds"]["balcony"]["matched"], 1)
        self.assertEqual(sorted(q["iou"] for q in result["regions"]), [0., 1.])
        with self.assertRaisesRegex(ValueError, "edge"):
            fronts(self.spec, {"Measured_Deck": self.vertices + [0., .16, 0.]},
                   self.camera, [640, 480])
        with self.assertRaisesRegex(ValueError, "mesh"):
            fronts(self.spec, {}, self.camera, [640, 480])

    def test_back_facing_balcony_does_not_match(self):
        opposite = dict(self.camera, r_cw=np.diag([-1., -1., 1.]))
        self.assertFalse(fronts(self.spec, self.meshes, opposite, [640, 480]))

    def test_triangle_requires_all_three_exported_vertices(self):
        b = self.spec["buildings"][0]
        b["height_m"] = 4.8
        gable = dict(kind="cross_gable", x=6., width=4., depth=3., rise=1.5, edge=0)
        b["stereo_structures"] = [gable]
        coords, = [pts for key, pts, _ in solids(b, gable) if key == "Gable"]
        mesh = {"Measured_Gable": coords}
        triangle = fronts(self.spec, mesh, self.camera, [640, 480], gables=True)["gable"]["a/0/0"]
        self.assertEqual(len(triangle.exterior.coords), 4)
        mark = dict(kind="gable", id="top", polygon=list(triangle.exterior.coords)[:3])
        validate_labels(dict(format="photo3d-projection-outline/1", size=[640, 480], regions=[mark]))
        self.assertFalse(fronts(self.spec, mesh, self.camera, [640, 480]))
        coords[2, 0] += .05
        with self.assertRaises(ValueError):
            fronts(self.spec, mesh, self.camera, [640, 480], gables=True)

    def triangulate(self, alternate=False):
        parts = {}
        for b in self.spec["buildings"]:
            for struct in b["stereo_structures"]:
                for material, points, polys in solids(b, struct):
                    triangles = parts.setdefault("Measured_" + material, [])
                    for poly in polys:
                        indices = list(poly)
                        if alternate:
                            indices = indices[1:] + indices[:1]
                        for j in range(1, len(indices) - 1):
                            triangles.append(points[[indices[j], indices[0], indices[j + 1]]])
        return {name: np.array(tris[::-1]) for name, tris in parts.items()}

    def test_split_front_requires_actual_partition_faces_and_keeps_primary_score(self):
        ledge=self.spec["buildings"][0]["stereo_structures"][0]
        ledge["partitions"]=[dict(x=6.,top=4.8)]
        mesh=self.triangulate()
        old=fronts(self.spec,mesh,self.camera,[640,480])["balcony"]
        new=fronts(self.spec,mesh,self.camera,[640,480],separate=True)["balcony"]
        self.assertEqual(len(old),1)
        self.assertEqual(len(new),2)
        self.assertAlmostEqual(sum(q.area for q in new.values()),next(iter(old.values())).area,places=3)
        mesh.pop("Measured_Trim")
        with self.assertRaises(ValueError):
            fronts(self.spec,mesh,self.camera,[640,480],separate=True)

    def test_face_verification_accepts_either_diagonal_and_reversed_winding(self):
        a = verify_structure_faces(self.spec, self.triangulate())
        b = verify_structure_faces(self.spec, self.triangulate(alternate=True))
        self.assertEqual(a, b)
        self.assertGreater(a["materials"]["Deck"], 6)
        self.assertEqual(2 * a["faces"], a["triangles"])

    def test_missing_half_panel_is_rejected_despite_matching_triangle_count_and_vertices(self):
        meshes = self.triangulate()
        deck = meshes["Measured_Deck"]
        previous = np.unique(deck.reshape(-1, 3), axis=0)
        deck[0] = deck[1]
        np.testing.assert_array_equal(np.unique(deck.reshape(-1, 3), axis=0), previous)
        with self.assertRaisesRegex(ValueError, "Incomplete surface.*Deck"):
            verify_structure_faces(self.spec, meshes)

    def test_removed_front_with_three_remaining_gable_points_is_rejected(self):
        b = self.spec["buildings"][0]
        b.update(height_m=4.8, stereo_structures=[
            dict(kind="cross_gable", x=6., width=4., depth=3., rise=1.5, edge=0)])
        meshes = self.triangulate()
        self.assertEqual(verify_structure_faces(self.spec, meshes)["materials"]["Gable"], 4)
        mesh = meshes["Measured_Gable"]
        mesh[-1] = mesh[0]
        self.assertEqual(len(np.unique(mesh.reshape(-1, 3), axis=0)), 4)
        with self.assertRaisesRegex(ValueError, "Incomplete surface.*Gable"):
            verify_structure_faces(self.spec, meshes)

    def test_labels_must_be_unique_and_visible(self):
        mark = dict(id="beam", kind="balcony", polygon=[[0, 5], [5, 5], [5, 10], [0, 10]])
        raw = dict(format="photo3d-balcony-outline/1", size=[640, 480])
        for rows in ([mark, mark], [dict(mark, kind="window")],
                     [dict(mark, polygon=[[-1, 5], [5, 5], [5, 10], [0, 10]])]):
            with self.assertRaises(ValueError):
                validate_labels(dict(raw, regions=rows))


if __name__ == "__main__":
    unittest.main()
