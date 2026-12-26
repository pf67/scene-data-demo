"""Offline regression checks for photographed ground and street reconstruction."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/blender_village"))
import reconstruct_from_photo as photo


class PhotoGroundTests(unittest.TestCase):
    def test_road_stays_on_pavement_and_rejects_a_parking_lot(self):
        axis = (np.arange(240) + 0.5) * 0.5 - 60
        x, z = np.meshgrid(axis, axis)
        bev = dict(xx=x, zz=z, res_m=0.5, bounds_xz=[-60, 60, -60, 60])
        bev["road_prior"] = (abs(x) < 38) & (abs(z - 5 * np.sin(x * 0.08)) < 3)
        road = photo.extract_road_centerline(bev, None, {}, np.eye(3))
        self.assertTrue(road["detected"])
        cx, cz = np.array(road["centerline_xz"]).T
        self.assertGreater(np.ptp(cx), 52)
        self.assertLess(np.max(np.abs(cz - 5 * np.sin(cx * 0.08))), 0.6)
        self.assertAlmostEqual(road["carriageway_half_width"], 3, delta=0.5)
        bev["road_prior"] = (abs(x) < 20) & (abs(z) < 20)
        self.assertFalse(photo.extract_road_centerline(bev, None, {}, np.eye(3))["detected"])

    def test_photo_detail_survives_without_projecting_occluders_or_painting_a_fake_road(self):
        # Nadir view, four photo pixels per BEV cell. The coarse ortho is green.
        # A bright road marking and an elevated red occluder are only in the photo.
        shape = (64, 64)
        bev = dict(
            res_m=0.5, bounds_xz=[-16, 16, -16, 16],
            obs_count=np.ones(shape, np.int32), ndsm=np.zeros(shape, np.float32),
            dtm=np.zeros(shape, np.float32), grass_mask=np.ones(shape, bool),
            veg_mask=np.zeros(shape, bool), road_prior=np.zeros(shape, bool),
            ortho=np.full((*shape, 3), (84, 125, 67), np.uint8),
        )
        pose = dict(r_cw=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
                    t_cw=np.array([0, 0, 32]), scale_factor=2.0)
        rgb = np.full((256, 256, 3), (84, 125, 67), np.uint8)
        rgb[118:134, 84:87] = 244
        rgb[96:144, 145:177] = (240, 30, 30)
        depth = np.full((256, 256), 16, np.float32)
        depth[96:144, 145:177] = 12
        da3 = dict(rgb_u8=rgb, depth=depth,
                   intrinsics=np.array([[256, 0, 127.5], [0, 256, 127.5], [0, 0, 1]]))
        corridor = dict(detected=False, road_polygon_xz=[[-14, -2], [14, -2], [14, 2], [-14, 2]])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            Image.new("RGB", (8, 8), (200, 200, 200)).save(out / "apron.png")
            maps, _ = photo.build_adaptive_ground_texture(
                out, bev, bev["bounds_xz"], [], [], [], corridor,
                {"concrete_apron": {"albedo": str(out / "apron.png")}},
                da3=da3, cam_pose=pose, texture_size=256,
            )
            with Image.open(maps["albedo"]) as image:
                baked = np.asarray(image).copy()
        self.assertGreater(baked[122:130, 85].mean(), 222)
        for x in (48, 89, 160):
            np.testing.assert_allclose(baked[126, x], [84, 125, 67], atol=9)


if __name__ == "__main__":
    unittest.main()
