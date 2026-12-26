"""Elevated plant placement and clearance in a synthetic aerial height field."""
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/blender_village"))
from reconstruct_from_photo import extract_trees_from_bev


class PhotoFoliageTests(unittest.TestCase):
    def setUp(self):
        z, x = np.mgrid[0:40:.25, 0:40:.25]
        self.view = dict(xx=x, zz=z, res_m=.25, ndsm=np.zeros_like(x),
                         veg_mask=np.ones_like(x, bool), obs_count=np.ones_like(x))
        self.road = dict(road_polygon_xz=[[6, 0], [9, 0], [9, 16], [6, 16]],
                         road_apron_polygon_xz=[[5, 0], [10, 0], [10, 16], [5, 16]])

    def test_only_observed_vegetation_with_relief_is_lifted(self):
        veg = self.view
        x, z = veg["xx"], veg["zz"]
        veg["ndsm"][(z > 5) & (z < 7) & (x > 15) & (x < 33)] = 1.25
        veg["ndsm"][np.hypot(x - 22, z - 15) < 3] = 6.
        veg["ndsm"][np.hypot(x - 32, z - 29) < 3] = 8.
        veg["obs_count"][z > 23] = 0
        shrubs = []
        trees = extract_trees_from_bev(veg, [], self.road, shrubs_out=shrubs)
        self.assertGreater(len(trees), 0)
        self.assertGreater(len(shrubs), 5)
        for t in trees:
            self.assertLess(np.linalg.norm(np.asarray(t["xz"]) - [22, 15]), 3.)
        for s in shrubs:
            self.assertTrue(15 <= s["xz"][0] <= 33 and 5 <= s["xz"][1] <= 7)
        veg["veg_mask"][:] = False
        self.assertFalse(extract_trees_from_bev(veg, [], self.road))

    def test_house_car_wall_and_road_clearance_and_repeatability(self):
        veg = self.view
        x, z = veg["xx"], veg["zz"]
        for cx, cz in [(7, 8), (19, 8), (29, 8), (19, 19), (7, 30)]:
            veg["ndsm"] = np.maximum(veg["ndsm"], 5. - 1.75 * np.hypot(x - cx, z - cz))
        buildings = [dict(footprint_xz=[[16, 5], [22, 5], [22, 11], [16, 11]])]
        walls = [dict(a_xz=[15, 19], b_xz=[23, 19])]
        def extract():
            shrubs = []
            trees = extract_trees_from_bev(veg, buildings, self.road, parked_cars=[dict(xz=[29, 8])],
                                           courtyard_walls=walls, shrubs_out=shrubs)
            return trees + shrubs

        plants = extract()
        self.assertEqual(plants, extract())
        self.assertTrue(any(t["xz"] == [7., 30.] for t in plants))
        obstacles = [Polygon(self.road["road_apron_polygon_xz"]), Polygon(buildings[0]["footprint_xz"]),
                     LineString([[15, 19], [23, 19]]), Point(29, 8).buffer(2.5)]
        for plant in plants:
            crown = Point(plant["xz"]).buffer(plant["radius_m"])
            self.assertFalse(any(crown.intersects(obstacle) for obstacle in obstacles))
