"""Photo-derived geometry must stay aligned when depth, pose and occlusion vary."""
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/blender_village"))
import reconstruct_from_photo as photo
from reference_projection import Glb, embed_reference


class PhotoGeometryTests(unittest.TestCase):
    def test_terrace_stays_contiguous_and_orientation_follows_roof(self):
        x, z = np.mgrid[-14:14:.32, -4:4:.32]
        angle = np.deg2rad(34)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        xy = np.column_stack([x.ravel(), z.ravel()]) @ rotation
        (idx, center, axis, width, depth, across), = list(photo._roof_rectangles(xy, .32))
        self.assertAlmostEqual(abs(axis @ rotation[0]), 1., places=3)
        self.assertLess(np.linalg.norm(center), .3)
        self.assertAlmostEqual(width, 28., delta=1.)
        self.assertAlmostEqual(depth, 8., delta=.5)
        h = 5.2 + 1.4 * (1 - np.abs(across) * 2 / depth)
        h[idx[::19]] = 10.  # chimney outliers
        eave, rise = photo.fit_roof_profile(across, h, depth)
        self.assertAlmostEqual(eave, 5.2, delta=.07)
        self.assertAlmostEqual(rise, 1.4, delta=.07)
        self.assertEqual(photo.fit_roof_profile(across, h * 0 + 6, depth), (6., 0.))
        self.assertIsNone(photo.fit_roof_profile(across[:3], h[:3], depth)[1])

    def test_conflicts_trim_only_the_intersecting_edge(self):
        quad = np.array([[0, 0], [20, 0], [20, 7], [0, 7]])
        road = box(18, -1, 30, 8)
        kept = Polygon(photo._trim_footprint(quad, [road]))
        self.assertTrue(Polygon(quad).covers(kept))
        self.assertFalse(road.intersects(kept))
        self.assertGreater(kept.area, 125)
        self.assertIsNone(photo._trim_footprint(quad, [box(-1, -1, 21, 8)]))

    def test_floor_correction_preserves_reprojection_and_camera_depth(self):
        eye = np.array([0., 32., 40.], np.float32)
        p = np.array([[2., 2., 2.], [4., 8., 3.]], np.float32)
        pose = {"pts_world": p, "eye_w": eye, "valid_mask_flat": np.ones(2, bool)}
        bev = {"res_m": 1., "bounds_xz": [0, 10, 0, 10], "dtm": np.full((10, 10), 2., np.float32)}
        depth = (40. - p[:, 2]).reshape(1, 2)
        out, corrected = photo.level_photo_points(pose, depth, bev)
        np.testing.assert_allclose(out[:, 1], [0., 6.], atol=1e-5)
        np.testing.assert_allclose((out - eye) / corrected.T, (p - eye) / depth.T, atol=1e-6)

    def test_export_embeds_calibrated_projector_and_skips_leaf_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.glb"
            image_path = Path(folder) / "source.png"
            Image.new("RGB", (64, 48), (110, 123, 77)).save(image_path)
            model = Glb({"preserve_scale": True})
            for z, name in ((2., "leaves"), (6., "building")):
                material = model.material(name, [1, 1, 1])
                if z == 2.:
                    model.doc["materials"][material]["alphaMode"] = "MASK"
                points = np.array([[-4., -4., z], [0., 4., z], [4., -4., z]])
                model.mesh(name, {material: [(points, np.tile([0, 0, -1], (3, 1)), np.zeros((3, 2)))]})
            model.write(path)
            ref = dict(source_clip="ref", width=64, height=48, fx=50., fy=48., cx=30., cy=21.,
                       r_cw=np.eye(3).tolist(), t_cw=[0., 0., 0.])
            spec = dict(cameras=[ref], source_image=str(image_path), camera={"target": [0., 0., 6.]})
            embed_reference(path, spec, np.full((48, 64), 5., np.float32))
            raw = path.read_bytes()
            size = struct.unpack_from("<I", raw, 12)[0]
            doc = json.loads(raw[20:20+size])
            extras = doc["scenes"][0]["extras"]
            self.assertEqual(extras["principal"], [30/64, 21/48])
            self.assertEqual(extras["camera_up"], [0, -1, 0])
            rec, = extras["photo_projectors"]["cameras"]
            tex = doc["textures"][rec["depthTexture"]]
            view = doc["bufferViews"][doc["images"][tex["source"]]["bufferView"]]
            start = 28 + size + view["byteOffset"]
            with Image.open(io.BytesIO(raw[start:start + view["byteLength"]])) as im:
                r, g, b = im.getpixel((30, 21))
            self.assertAlmostEqual((256*r + g) * rec["depthScale"], 6., places=3)
            self.assertAlmostEqual(b * rec["depthErrorRange"] / 255, .2, places=2)
            with self.assertRaises(ValueError):
                embed_reference(path, spec, None)
            self.assertEqual(raw, path.read_bytes())
