"""Vehicle extraction must retain scale, parking orientation and ground visibility."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/blender_village"))

from reconstruct_from_photo import extract_parked_cars
from vehicle_evidence import _footprint, cached_vehicle_boxes, vehicle_ground_mask


class VehicleEvidenceTests(unittest.TestCase):
    def setUp(self):
        # A nadir photograph at ten pixels per metre.
        self.pose = {"eye_w": np.array([0., 40., 0.]),
                     "r_cw": np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])}
        self.k = np.array([[400., 0., 200.], [0., 400., 200.], [0., 0., 1.]])
        self.bev = {"bounds_xz": [-20, 20, -20, 20], "ndsm": np.zeros((200, 200))}
        self.photo = np.zeros((400, 400, 3), np.uint8)
        self.photo[190:210, 178:222] = [230, 20, 12]
        self.photo[178:222, 290:310] = [18, 57, 180]
        self.detections = {"cars": [
            {"score": .9, "box": [178, 190, 222, 210]},
            {"score": .8, "box": [179, 191, 223, 211]},  # Duplicate
            {"score": .75, "box": [290, 178, 310, 222]},
            {"score": .29, "box": [78, 190, 122, 210]},  # Weak supporting evidence
        ]}

    def _recover(self, buildings=(), limit=64):
        return extract_parked_cars(self.bev, buildings, {"detected": False}, self.detections,
                                   self.pose, self.k, max_cars=limit, rgb=self.photo)

    def test_orientation_and_colour_are_observed_without_fitted_main_road(self):
        cars = self._recover()
        self.assertEqual([c["paint"] for c in cars], ["red", "blue"])
        self.assertGreater(abs(np.cos(cars[0]["yaw_rad"])), .94)
        self.assertGreater(abs(np.sin(cars[1]["yaw_rad"])), .94)
        np.testing.assert_allclose(cars[0]["xz"], [0., 0.], atol=.05)
        self.assertFalse(self.bev["vehicle_mask"][100, 50])

    def test_full_footprint_collision_and_budget_do_not_reprint_cars(self):
        # The car centre is outside the house, but the front bumper intersects it.
        block = {"footprint_xz": [[1.8, -2], [5, -2], [5, 2], [1.8, 2]]}
        cars = self._recover([block])
        self.assertEqual([c["paint"] for c in cars], ["blue"])
        self.assertTrue(self.bev["vehicle_mask"][100, 100])
        cars = self._recover(limit=1)
        self.assertEqual(len(cars), 1)
        self.assertTrue(self.bev["vehicle_mask"][100, 150])
        self.assertEqual(self.bev["vehicle_filter"], {
            "candidates":4, "weak_or_invalid":1, "clipped_or_small":0, "scale_mismatch":0,
            "car_conflict":1, "building_conflict":0, "limited":1, "placed":1, "masked":3,
        })

    def test_mask_includes_projected_roof_and_hand_placed_footprint(self):
        vehicle = {"xz": [0., 0.], "yaw_rad": 0.}
        basic = vehicle_ground_mask([vehicle], [-10, 10, -5, 5], (100, 200))
        self.assertTrue(basic[50, 100])
        self.assertFalse(basic[20, 100])
        vehicle["ground_mask_xz"] = [[-2., -4.], [2., -4.], [2., 1.], [-2., 1.]]
        complete = vehicle_ground_mask([vehicle], [-10, 10, -5, 5], (100, 200))
        self.assertTrue(complete[20, 100])
        self.assertFalse((basic & ~complete).any())

    def test_cached_boxes_depend_on_pixels_and_reproject_without_collisions(self):
        with Image.open(ROOT / "assets/scene_sources/uk_houses_drone.png") as src:
            rgb = np.array(src.convert("RGB"))
        boxes = cached_vehicle_boxes(rgb)
        self.assertGreater(len(boxes), 60)
        rgb[0, 0, 0] ^= 1
        self.assertIsNone(cached_vehicle_boxes(rgb))
        footprints = [Polygon(_footprint(np.array(c["xz"]), c["yaw_rad"])) for c in self._recover()]
        self.assertFalse(footprints[0].intersects(footprints[1]))
