"""Regression checks for transferable paint and the screen-space scale of PBR scans."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/blender_village"))
import bake_multiview as bake


class FacadeBakeTests(unittest.TestCase):
    def setUp(self):
        self.shape = (64, 96)
        y, x = np.indices(self.shape, dtype=np.float32)
        self.u, self.v = x * .0625, y * .0625
        self.base = np.full((*self.shape, 3), 164., np.float32)
        self.ones = np.ones(self.shape, np.float32)

    def composite(self, pixels, support, palette, key=("a", "plaster")):
        return bake.composite_novel_facade(
            self.base, pixels, support, np.uint8(255*self.ones), self.ones > 0,
            self.v / 4., self.ones, self.u, self.v, 4., 55,
            palette=palette, material_key=key,
        )

    def test_objects_never_transfer_to_wall_and_inferred_faces_share_pigment(self):
        clean = np.broadcast_to(np.float32([188, 177, 163]), self.base.shape).copy()
        occluded = clean.copy()
        occluded[10:44, 15:30] = [44, 65, 92]   # dark window
        occluded[33:58, 45:79] = [230, 224, 213]  # pale van
        palette = {}
        front, measured = self.composite(occluded, self.ones, palette)
        self.assertTrue(measured)
        expected, _ = self.composite(clean, self.ones, {})
        np.testing.assert_array_equal(front, expected)
        back, measured = self.composite(clean, self.ones * 0, palette)
        self.assertFalse(measured)
        np.testing.assert_array_equal(back, expected)
        other, measured = self.composite(clean, self.ones * 0, palette, ("b", "plaster"))
        self.assertFalse(measured)
        self.assertLess(other[..., 0].mean(), back[..., 0].mean() - 4.)

    def test_obscured_face_cannot_seed_building_palette(self):
        alpha = self.ones * 0
        alpha[20:30, 30:52] = 1.
        palette = {}
        _, measured = self.composite(self.base + 20., alpha, palette)
        self.assertFalse(measured)
        self.assertFalse(palette)

    def test_overdense_lines_are_filtered_on_one_axis_without_losing_the_other(self):
        y, x = np.indices((128, 128))
        lines = ((x % 2) * 160 + (y > 63) * 20).astype(np.float32)
        sample = bake._filtered_maps({"roughness": lines}, 16., 128., {})["roughness"]
        self.assertEqual(sample.shape, (128, 16))
        self.assertAlmostEqual(float(np.ptp(sample, axis=1).max()), 0.)
        self.assertAlmostEqual(float(sample[-1, 0] - sample[0, 0]), 20.)

    def test_pale_plaster_retains_non_repeating_variation_and_registered_normals(self):
        maps = {"albedo": self.base, "roughness": 180. * self.ones,
                "normal": np.broadcast_to(np.float32([128, 128, 255]), self.base.shape).copy()}
        def sample(seed):
            return bake.surface_material(maps, "plaster_white", self.u, self.v, 6., 4., seed, {})
        albedo, normal, roughness = sample(3)
        np.testing.assert_array_equal(albedo, sample(3)[0])
        self.assertGreater(np.std(albedo), 2.)
        self.assertGreater(np.std(roughness), 1.)
        self.assertGreater(np.mean(np.abs(albedo - sample(9)[0])), 2.)
        np.testing.assert_allclose(np.linalg.norm(normal - 127.5, axis=2), 127.5, atol=1.e-4)

    def test_roof_does_not_absorb_large_neutral_foreground_objects(self):
        image = self.base.copy()
        image[10:40, 25:65] = 110.
        result, alpha = bake.composite_photo_roof(
            self.base, image, self.ones, self.ones > 0., np.float32([164, 164, 164]))
        self.assertFalse(alpha[10:40, 25:65].any())
        np.testing.assert_array_equal(result[10:40, 25:65], self.base[10:40, 25:65])
