"""Geometry and ground regression checks for free-viewpoint exports."""
import json
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/blender_village"))
from render_inspection import inspection_orbit
from site_features import extract_outbuildings, ground_confidence, object_mask


class SceneOrbitTests(unittest.TestCase):
    def setUp(self):
        shape = (100, 100)
        self.bev = dict(bounds_xz=[0, 50, 0, 50], res_m=.5,
                        ndsm=np.zeros(shape, np.float32), ortho=np.full((*shape, 3), 134, np.uint8),
                        obs_count=np.ones(shape, np.int32), road_prior=np.ones(shape, bool),
                        grass_mask=np.zeros(shape, bool), veg_mask=np.zeros(shape, bool))
        self.houses = [{"footprint_xz": [[4, 4], [4, 14], [14, 14], [14, 4]]}]

    def test_objects_are_not_baked_into_clear_pavement(self):
        vehicle = np.zeros((100, 100), bool)
        vehicle[60:64, 7:15] = True
        self.bev["vehicle_mask"] = vehicle
        trees = [{"xz": [21., 4.], "height_m": 5., "radius_m": 2.}]
        fence = [{"a_xz": [9., 23.], "b_xz": [18., 23.]}]
        blocked = object_mask(self.bev, self.houses, trees, [], fence)
        weights = ground_confidence(self.bev, blocked)
        for row, col in [(61, 12), (18, 19), (8, 42), (46, 29)]:
            self.assertEqual(weights[row, col], 0.)
        self.assertEqual(weights[80, 80], 1.)

    def test_compact_raised_patch_excludes_trees_vehicles_and_roads(self):
        region = np.s_[10:18, 36:49]
        self.bev["ndsm"][region] = 2.4
        road = dict(road_apron_polygon_xz=[[31, 12], [31, 16], [45, 16], [45, 12]])
        self.assertEqual(extract_outbuildings(self.bev, self.houses, road), [])
        self.bev["road_prior"][:] = False
        shed, = extract_outbuildings(self.bev, self.houses, road)
        self.assertAlmostEqual(shed["height_m"], 2.4)
        for field in ("veg_mask", "vehicle_mask"):
            self.bev[field] = self.bev["ndsm"] > 0.
            self.assertEqual(extract_outbuildings(self.bev, self.houses, road), [])
            self.bev[field][:] = False

    def test_orbit_observes_orthogonal_sides_at_constant_distance(self):
        spec = dict(camera=dict(position=[34, 52, 69], target=[3, 0, 4]))
        frames = list(inspection_orbit(spec))
        self.assertEqual([frame["degrees"] for frame in frames], list(range(0, 360, 15)))
        rays = np.array([np.subtract(f["eye"], f["target"])[[0, 2]] for f in frames])
        np.testing.assert_allclose(rays[12:], -rays[:12], atol=1.e-6)
        self.assertAlmostEqual(rays[0] @ rays[6], 0.)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), np.linalg.norm(rays[0]))

    def test_built_models_use_real_geometry_at_every_angle(self):
        for code in ("UK_VILLAGE_HD", "VILLAGE_BLENDER"):
            path = ROOT / "assets/scene_meshes" / (code + ".glb")
            if not path.exists():
                self.skipTest("Local Blender assets need to be built")
            with path.open("rb") as fh:
                header = fh.read(20)
                scene = json.loads(fh.read(struct.unpack_from("<I", header, 12)[0]))
            meta = scene["scenes"][scene["scene"]]["extras"]
            self.assertNotIn("photo_projectors", meta)
            self.assertGreater(meta["modeled_objects"]["parked_cars"], 0)
            names = {node["name"] for node in scene["nodes"]}
            for mesh in ("Parked_Cars_Wheels", "Parked_Cars_Glass", "Detail_Window_Glass",
                         "Detail_Gutters_and_Downpipes", "Detail_Steps_and_Door_Hoods"):
                self.assertIn(mesh, names)
            self.assertTrue(any(name.startswith("Village_Crown_Volumes") for name in names))
            houses = [node["extras"] for node in scene["nodes"] if node.get("extras", {}).get("closed_building")]
            self.assertEqual(len(houses), meta["building_count"])
            self.assertGreater(sum(h["inferred_openings"]["window"] for h in houses), len(houses))
