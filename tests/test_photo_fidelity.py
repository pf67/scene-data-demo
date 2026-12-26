"""Photo reconstruction checks using exact synthetic cameras, no depth cache or models."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "builder"))
from geometry import Camera
from ground import OBSERVED, UNRESOLVED, collect_observations
from mesh import bake_face, building_faces, photo_for_face, projection_levels, subdivide, visibility_buffer
from photo_projectors import visibility_image


def overhead(width=256, height=256):
    rotation = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    intrinsic = np.array([[width, 0., width / 2], [0, width, height / 2], [0, 0, 1.]])
    return Camera("photo", np.array([width, height]), intrinsic, rotation, -rotation @ [0, 10, 0])


class PhotoFidelityTests(unittest.TestCase):
    def test_thin_blocker_between_probes_never_bleeds_into_partial_texture(self):
        cam = overhead()
        face = cam.plane(np.array([[20, 20], [20, 224], [224, 224], [224, 20]]) / cam.size, 2)
        blocker = cam.plane(np.array([[77, 50], [77, 202], [80, 202], [80, 50]]) / cam.size, 2.1)
        normal = np.array([0., 1., 0.])
        image = np.full((256, 256, 3), [9, 175, 68], np.uint8)
        image[50:202, 77:80] = [255, 0, 0]
        cameras = {"photo": cam}
        clean = {"photo": visibility_buffer(cam, [(face, normal)])}
        self.assertIs(photo_for_face(face, normal, cameras, clean), cam)
        blocked = {"photo": visibility_buffer(cam, [(face, normal), (blocker, normal)])}
        self.assertIsNone(photo_for_face(face, normal, cameras, blocked))
        tile, _, fraction, _, _ = bake_face(face, normal, face, cameras, blocked, {"photo": image}, 0, [])
        self.assertTrue(.95 < fraction < 1)
        self.assertLess(tile[:, :, 0].max(), 160)  # no foreground red
        self.assertGreater(np.mean(np.all(tile == [9, 175, 68], axis=2)), .95)

    def test_large_projection_keeps_correct_depth_and_ownership_across_strips(self):
        cam = overhead(1240, 819)
        field = cam.plane(np.array([[0., 0], [0, 1], [1, 1], [1, 0]]), 0)
        roof = cam.plane(np.array([[.25, .25], [.25, .75], [.75, .75], [.75, .25]]), 4)
        triangles = np.vstack([subdivide(f, 0) for f in (field, roof)]).reshape(-1, 3, 3)
        image, scale, ids = visibility_image(cam, triangles, owners=np.array([0, 0, 1, 1]))
        self.assertEqual(image.size, (1240, 819))
        rgb = np.asarray(image, np.uint16)
        z = (256 * rgb[:, :, 0] + rgb[:, :, 1]) * scale
        np.testing.assert_allclose(z[:, 120], 10., atol=.002)
        np.testing.assert_allclose(z[210:610, 620], 6., atol=.002)
        self.assertTrue(np.all(ids[210:610, 620] == 1))
        self.assertTrue(np.all(ids[:, 120] == 0))

    def test_oblique_photo_interpolation_refines_where_needed(self):
        cam = overhead()
        face = np.array([[-2., 2, -2], [2., 5, -2], [2., 5, 2], [-2., 2, 2]])
        level = projection_levels([(face, None)], [cam])

        def error(n):
            triangles = subdivide(face, n).reshape(-1, 3, 3)
            expected = cam.pixels(triangles.mean(axis=1))[0]
            interpolated = cam.pixels(triangles.reshape(-1, 3))[0].reshape(-1, 3, 2).mean(axis=1)
            return np.linalg.norm(expected - interpolated, axis=1).max()

        self.assertGreater(level, 2)
        self.assertLess(error(level), .5)
        self.assertLess(error(level), error(2) / 3)
        self.assertEqual(projection_levels([(face, None)], [None]), 2)
        face[:, 1] = 2
        self.assertEqual(projection_levels([(face, None)], [cam]), 2)

    def test_missing_gable_uses_own_visible_slope_without_claiming_observed_pixels(self):
        cam = overhead()
        roof = np.array([[-2., 3, -1], [2., 3, -1], [2., 3, 1], [-2., 3, 1]])
        shell = building_faces(roof, 1)
        donor, target = shell[-4][0], shell[-3]
        face, normal = target
        y, x = np.mgrid[:256, :256]
        image = np.uint8(np.stack([x, y, np.full_like(x, 224)], -1))
        tile, uv, fraction, _, _ = bake_face(face, normal, face, {}, {}, {"photo": image}, 0, [],
                                              roof_donor=(donor, cam))
        self.assertEqual(fraction, 0.)
        coords = np.rint(uv * (len(tile) - 1)).astype(int)
        colors = tile[coords[:, 1], coords[:, 0]]
        mirrored = face.copy()
        mirrored[:, 2] *= -1
        # The material sampler insets the donor to avoid neighboring roof colors.
        source = cam.pixels(mirrored)[0] - .5
        expected = source + .04 * (source.mean(0) - source)
        np.testing.assert_allclose(colors[:, :2], expected, atol=1)
        self.assertTrue(np.all(colors[:, 2] == 224))

    def test_mask_covers_the_same_bilinear_samples_as_ground_color(self):
        cam = overhead()
        image = np.full((256, 256, 3), [18, 67, 92], np.uint8)
        image[:, 129:] = [248, 3, 23]
        support = np.ones((256, 256), bool)
        support[:, 129:] = False
        step = 10 / 256
        rgb, labels, _, _ = collect_observations(
            {"photo": cam}, {"photo": image}, {"photo": visibility_buffer(cam, [])}, [],
            step * np.array([.5, .5]), step * np.array([1., 1.]), 3, 3, {"photo": support})
        self.assertEqual(labels[0, 0], OBSERVED)
        np.testing.assert_array_equal(rgb[0, 0], [18, 67, 92])
        self.assertEqual(labels[0, 1], UNRESOLVED)


if __name__ == "__main__":
    unittest.main()
