"""Photographic roof transfer, visibility gates and UV island padding."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/blender_village"))
import bake_multiview as bake  # noqa: E402


class RoofBakeTests(unittest.TestCase):
    def test_projection_preserves_local_detail_and_rejects_foreground(self):
        shape = (48, 96)
        fallback = np.full((*shape, 3), 96.0, dtype=np.float32)
        tint = np.array([132, 88, 68], np.float32)
        photo = np.broadcast_to(tint, fallback.shape).copy()
        photo[:, 44:48] -= 26
        photo[:, 24:30] = [53, 142, 65]  # foreground foliage
        photo[:, 60:64] = [58, 80, 171]  # other material
        weight = np.ones(shape, np.float32)
        weight[:, :16] = 0  # occlusion
        interior = np.ones(shape, bool)
        interior[:, -8:] = False
        result, alpha = bake.composite_photo_roof(fallback, photo, weight, interior, tint)
        for band in (slice(16), slice(24, 30), slice(60, 64), slice(-8, None)):
            np.testing.assert_array_equal(result[:, band], fallback[:, band])
            self.assertFalse(alpha[:, band].any())
        self.assertGreater(alpha[20, 42], 0.7)
        self.assertGreater(result[20, 41, 0] - result[20, 45, 0], 18)
        self.assertTrue(np.isfinite(result).all())

    def test_tiny_visible_fragment_falls_back_to_pbr(self):
        fallback = np.full((32, 32, 3), 80.0, dtype=np.float32)
        weight = np.zeros((32, 32), np.float32)
        weight[10:16, 10:16] = 1
        result, alpha = bake.composite_photo_roof(
            fallback, fallback + 30, weight, np.ones_like(weight, bool), np.full(3, 110),
        )
        np.testing.assert_array_equal(result, fallback)
        self.assertFalse(alpha.any())

    def test_gutters_copy_real_texels_without_bright_seams_or_neighbor_damage(self):
        for triangular in (False, True):
            mask = np.zeros((24, 24), bool)
            mask[5:16, 5:16] = np.tri(11, dtype=bool) if triangular else True
            atlas = np.full((24, 24, 3), 156, np.uint8)
            atlas[mask] = [20, 42, 67]
            atlas[10, 17] = [201, 16, 12]
            mask[10, 17] = True
            bake.apply_uv_gutter_padding(atlas, mask, [5, 5, 16, 16], 3)
            np.testing.assert_array_equal(atlas[10, 3], [20, 42, 67])
            np.testing.assert_array_equal(atlas[10, 17], [201, 16, 12])
            np.testing.assert_array_equal(atlas[0, 0], [156] * 3)
            self.assertFalse(mask[10, 3])

    def test_baker_uses_reference_only_for_visible_core_roof(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            for name, rgb in (
                ("ref", [136, 84, 62]), ("novel", [78, 62, 49]),
                ("swatch", [95, 95, 95]), ("normal", [128, 128, 255]),
            ):
                Image.new("RGB", (128, 128), tuple(rgb)).save(wd / f"{name}.png")
            swatch = {
                "albedo": str(wd / "swatch.png"), "normal": str(wd / "normal.png"),
                "roughness": str(wd / "swatch.png"),
            }
            camera = {
                "width": 128, "height": 128, "fx": 112, "fy": 112, "cx": 64, "cy": 64,
                "r_cw": np.eye(3).tolist(), "t_cw": [0, 0, 0], "gain_rgb": [1, 1, 1],
                "priority": 4, "watermark_box": [1, 1, 1, 1],
            }
            spec = {
                "swatches": {"terracotta_tile": swatch, "plaster_white": swatch},
                "cameras": [
                    {**camera, "source_clip": src, "image_path": str(wd / f"{src}.png"),
                     "allow_facade_bake": src == "novel"} for src in ("ref", "novel")
                ],
            }
            face = {
                "atlas_idx": 0, "role": "roof", "swatch": "terracotta_tile",
                "observed_rgb": [136, 84, 62], "building_id": "test",
                "origin_3d": [-4, -4, 10], "u_span_3d": [8, 0, 0], "v_span_3d": [0, 8, 0],
                "normal_world": [0, 0, -1], "st_poly": [[0, 0], [1, 0], [1, 1], [0, 1]],
            }
            faces = [
                {**face, "rect_px": [8, 8 + i * 80, 248, 72 + i * 80],
                 "is_core": i < 2, "bake_mode": "photo_roof" if i < 2 else "pbr_procedural"}
                for i in range(3)
            ]
            uv = {"atlas_size": 256, "atlases": 1, "faces": faces}
            (wd / "spec.json").write_text(json.dumps(spec), encoding="utf8")
            (wd / "uv.json").write_text(json.dumps(uv), encoding="utf8")
            vis = np.ones((3, 8, 8, 2), np.float32)
            vis[1, :, :, 0] = 0
            np.savez(wd / "probes.npz", vis=vis, ao=np.ones(vis.shape[:-1], np.float32))
            with patch.object(bake, "run_blender_script"):
                report = bake.bake_atlases(
                    spec_path=wd / "spec.json", uv_map_path=wd / "uv.json",
                    probes_path=wd / "probes.npz", out_dir=wd, blend_path=wd / "test.blend",
                )
            self.assertEqual(report["photo_roof_faces"], 1)
            self.assertEqual(report["photo_facade_faces"], 0)
            with Image.open(report["atlases"][0]["albedo"]) as im:
                rgb = np.array(im, dtype=float)
            visible, hidden, infill = rgb[[40, 120, 200], 128]
            # Unobserved PBR materials still receive a bounded tint from the
            # sampled roof palette, stronger on core buildings than on infill.
            self.assertGreater(visible[0] - visible[2], (hidden[0] - hidden[2]) + 10)
            self.assertGreater(hidden[0] - hidden[2], (infill[0] - infill[2]) + 10)


if __name__ == "__main__":
    unittest.main()
