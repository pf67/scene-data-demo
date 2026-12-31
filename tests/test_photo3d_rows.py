"""Adversarial, synthetic wall crops and rotated roofs for the automatic row fitter."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"),
                str(ROOT / "tools/blender_village"), str(ROOT / "tools/blender_bridge")]

from aligned_rows import axes_for_group, recover, roof_axes, verify
from facade_scan import PAD, PPM, Patch
from garage_pairs import recover_gates
from mullions import propose
import deck_probe


def view(camera, offset, pixels):
    z = pixels.astype(np.uint8).copy()
    y, x = np.indices(z.shape)
    return Patch(camera, np.array([offset, 3., 10.]), .92, 18., z,
                 np.repeat(z[..., None], 3, axis=-1), np.ones_like(z, bool),
                 np.ones_like(z, bool), np.zeros_like(z, bool),
                 np.stack([x, y], axis=-1).astype(np.float32), {}, np.zeros_like(z, float))


def garage():
    pixels = np.full((4 * PPM + 2 * PAD + 1, 12 * PPM + 2 * PAD + 1), 78)
    pixels[:PAD + 3] = 34
    for x in (PAD + 12, PAD + 156):
        pixels[PAD + 3:PAD + 56, x:x + 120] = 173
    return [view("first", 0., pixels), view("second", 1.6, pixels)]


def windows():
    pixels = np.full((6 * PPM + 2 * PAD + 1, 16 * PPM + 2 * PAD + 1), 220)
    marks = []
    for bottom in (.75, 3.25):
        row = PAD + round(bottom * PPM)
        for center in (2., 5., 10., 13.):
            col = PAD + round(center * PPM)
            if center < 8.:
                marks.append(dict(kind="window", box=[center, bottom, 1., 1.25]))
            # The last two columns are dimmer and cannot meet the frame contrast test.
            for step in (-24, -8, 8):
                pixels[row:row + 30, col + step + 2:col + step + 15] = 72 if center < 8. else 194
    return [view("first", 0., pixels), view("second", 2., pixels)], marks


def pitched(center, degrees):
    x, z = np.meshgrid(np.arange(-5., 5., .12), np.arange(-6., 6., .12))
    local = np.column_stack([x.ravel(), z.ravel()])
    theta = np.radians(degrees)
    rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    world = local @ rotation + center
    y = 6.9 - .49 * np.abs(local[:, 0])
    p = np.array([[-5., -6.], [-5., 6.], [5., 6.], [5., -6.]]) @ rotation + center
    return dict(footprint_xz=p.tolist()), np.column_stack([world[:, 0], y, world[:, 1]])


def deck(suppress=None):
    """A 6 metre porch with two camera pairs and no copied photos."""
    strips = []
    def surface(name, x, depth, y):
        if name != suppress:
            strips.append(np.stack(np.meshgrid(x, depth, y), axis=-1).reshape(-1, 3))
    span = np.arange(4., 10., .055)
    surface("slab", span, [2.15, 2.2, 2.28], np.arange(2.51, 2.70, .04))
    surface("rail", span, [2.19, 2.26], np.arange(3.41, 3.59, .04))
    surface("posts", [4., 4.1, 6.92, 7.04, 9.90, 10.], [2.16, 2.27], np.arange(.4, 2.2, .05))
    surface("shelf", span, np.arange(.7, 1.8, .22), [2.65])
    surface("wall", span, [.01], np.arange(.3, 5.1, .20))
    surface("divider", [6.97, 7.05], np.arange(.5, 2.35, .14), np.arange(3.96, 5., .10))
    x, d, y = np.concatenate(strips).T
    return x, d, y, np.full((len(x), 3), 100.), np.arange(len(x)) % 2, (x > 8.5)


class RepeatedFacadeTests(unittest.TestCase):

    def test_low_exposure_detection_keeps_original_pixels_and_ignores_flat_wall(self):
        patches, marks = windows()
        for p in patches:
            p.gray[:] //= 2
        original = [p.gray.copy() for p in patches]
        measured, repeat = propose(patches, marks, 16., 6., 0.)
        self.assertEqual(len(measured), 4)
        self.assertTrue(all(r["low_exposure"] for r in measured))
        self.assertEqual(repeat, [])
        for p, initial in zip(patches, original):
            np.testing.assert_array_equal(p.gray, initial)
            p.gray[:] = 63
        self.assertEqual(propose(patches, marks, 16., 6., 0.), ([], []))

    def test_a_deck_needs_rails_post_clearance_and_a_real_wall(self):
        for missing in ("rail", "posts", "slab", "shelf", "wall"):
            with self.subTest(missing=missing):
                self.assertEqual(deck_probe.candidates(*deck(missing), 14., .1, 5.4), [])
        xyz = list(deck())
        xyz[4] = np.zeros_like(xyz[4])
        self.assertEqual(deck_probe.candidates(*xyz, 14., .1, 5.4), [])
        xyz = list(deck())
        xyz[3][:, 1] = 210
        self.assertEqual(deck_probe.candidates(*xyz, 14., .1, 5.4), [])

    def test_balcony_partitions_protect_confirmed_openings(self):
        x, d, y, rgb, ids, border = deck()
        feature, = deck_probe.candidates(x, d, y, rgb, ids, border, 14., .1, 5.4)
        parts = deck_probe.screens(x, d, y, ids, feature, 5.4)
        self.assertEqual(len(parts), 1)
        window = dict(kind="window", x=7., bottom=3.5, width=1.6, height=1.3)
        for kind in ("stereo_openings", "registered_openings", "repeated_openings", "partial_openings"):
            with self.subTest(protected=kind):
                wall = {kind: [window] if kind == "registered_openings" else [dict(opening=window)],
                        "apertures": [window]}
                obj = dict(feature, partitions=copy.deepcopy(parts))
                deck_probe.place_partitions(wall, obj)
                self.assertNotIn("partitions", obj)
                self.assertEqual(wall["apertures"], [window])
        measured = dict(window, x=5., bottom=3.2)
        wall = {"stereo_openings": [dict(opening=measured)], "apertures": [window, measured]}
        obj = dict(feature, edge=0, partitions=copy.deepcopy(parts))
        deck_probe.place_partitions(wall, obj)
        self.assertEqual(wall["apertures"], [measured])
        self.assertEqual(obj["partitions"][0]["replaced_templates"], [window])
        pairs = [{"kept": len(ids)}] * 2
        deck_probe.check(obj, wall, 5.4, pairs, len(ids))
        with self.assertRaises(ValueError):
            deck_probe.check(obj, dict(wall, stereo_openings=[dict(opening=dict(measured, bottom=3.7))]),
                             5.4, pairs, len(ids))
        with self.assertRaises(ValueError):
            deck_probe.check(obj, wall, 5.4, pairs, 0)
        broken = copy.deepcopy(obj)
        broken["rail_fit"]["slab"].pop()
        with self.assertRaises(ValueError):
            deck_probe.check(broken, wall, 5.4, pairs, len(ids))

    def test_deck_with_external_points_is_bound_to_existing_wall(self):
        x, d, y, rgb, ids, border = deck()
        extra = dict(xyz=np.stack([x, y, d], axis=1)[border], rgb=rgb[border], pairs=ids[border])
        local = [v[~border] for v in (x, d, y, rgb, ids)]
        wall = dict(role="facade", stereo_openings=[dict(opening=dict(x=5., bottom=3.2))])
        b = dict(height_source="stereo", stories=2, height_m=5.4, walls=[wall])
        def attachments():
            return deck_probe.measure(b, 0, np.zeros(2), np.array([1., 0.]),
                                      np.array([0., 1.]), 14., .1, local, extra, [])
        result, = attachments()
        self.assertEqual(result["kind"], "balcony")
        self.assertEqual(len(result["rail_fit"]["posts"]), 3)
        self.assertGreater(result["rail_fit"]["exterior_points"], 0)
        wall["opening_evidence"] = "reviewed"
        self.assertFalse(attachments())
        del wall["opening_evidence"]
        wall["stereo_openings"].clear()
        self.assertFalse(attachments())
    def test_two_positions_are_required_for_two_garages(self):
        p, q = garage()
        frames = recover_gates([p, q], .125, 12., 4.)
        self.assertEqual(len(frames), 2)
        self.assertTrue(all(a["paired_jambs"] and len(a["witnesses"]) == 2 for a in frames))
        np.testing.assert_allclose([a["box"][0] for a in frames], [3., 9.], atol=.07)
        self.assertEqual(recover_gates([p, p], .125, 12., 4.), [])
        q.eye = p.eye + .01
        self.assertEqual(recover_gates([p, q], .125, 12., 4.), [])

    def test_garage_post_requires_pixels_and_depth_beyond_a_shadow(self):
        p, q = garage()
        q.blocked[:, 165:] = True
        self.assertEqual(recover_gates([p, q], .125, 12., 4.), [])
        q.blocked[:] = False
        q.uv[:] = 42.
        self.assertEqual(recover_gates([p, q], .125, 12., 4.), [])
        p, q = garage()
        for camera in [p, q]:
            camera.gray[PAD + 3:PAD + 56, PAD + 12:PAD + 132] = 8
        self.assertEqual(recover_gates([p, q], .125, 12., 4.), [])

    def test_divisions_and_repetitions_are_different_types_of_evidence(self):
        patches, marks = windows()
        measured, predicted = propose(patches, marks, 16., 6., 0.)
        self.assertEqual(len(measured), 4)
        self.assertEqual(len(predicted), 4)
        for q in measured:
            self.assertLess(q["box"][0], 6.)
            self.assertEqual(q["divisions"], 3)
            self.assertEqual({p["camera"] for p in q["witnesses"]}, {"first", "second"})
        for q in predicted:
            self.assertGreater(q["opening"]["x"], 8.)
            self.assertEqual(q["evidence"], "inferred_from_repeated_frames")
            self.assertNotIn("witnesses", q)
            self.assertTrue(q["independent_repeat"])

    def test_do_not_repeat_a_single_view_or_missing_row(self):
        (p, q), marks = windows()
        self.assertEqual(propose([p, p], marks, 16., 6., 0.), ([], []))
        self.assertEqual(propose([p, q], marks[:2], 16., 6., 0.), ([], []))
        # Missing depth can support an inference if the image is still visible.
        # An actual occluder must remove that camera's vote.
        q.valid[:, PAD + 8 * PPM:] = False
        q.near[:, PAD + 8 * PPM:] = False
        direct, inferred = propose([p, q], marks, 16., 6., 0.)
        self.assertEqual(len(direct), 4)
        self.assertTrue(all(item["box"][0] < 8. for item in direct))
        self.assertTrue(all(item["evidence"] == "inferred_from_repeated_frames" for item in inferred))
        q.blocked[:, PAD + 8 * PPM:] = True
        confirmed, repeat = propose([p, q], marks, 16., 6., 0.)
        self.assertEqual(len(confirmed), 4)
        self.assertEqual(repeat, [])
        q.blocked[:] = True
        self.assertEqual(propose([p, q], marks, 16., 6., 0.), ([], []))
        q.blocked[:] = False
        q.eye = p.eye + .02
        self.assertEqual(propose([p, q], marks, 16., 6., 0.), ([], []))

    def test_pitch_of_separate_roofs_must_agree(self):
        def relation(angles):
            buildings, samples = zip(*(pitched([i * 32., 0.], a) for i, a in enumerate(angles)))
            xyz = np.vstack(samples)
            return axes_for_group(buildings, cKDTree(xyz[:, ::2]), xyz)
        axes, _ = relation([16., 17., 18.])
        self.assertAlmostEqual(np.rad2deg(np.arctan2(*axes[0, ::-1])), 17., places=2)
        self.assertIsNone(relation([5., 17., 19.]))
        _, roof = pitched([0., 0.], 16.)
        roof[:, 1] = 6.
        self.assertIsNone(roof_axes(roof))

    def test_protected_roof_remains_in_place(self):
        buildings = []
        for i in range(3):
            b, _ = pitched([i * 10.6, 0.], 0.)
            buildings.append(dict(b, id=str(i), height_source="depth",
                                  protected=i == 2, ridge_rise=2.1, walls=[]))
        initial = copy.deepcopy(buildings)
        self.assertEqual(recover(buildings, {}, {"pairs": []}, [], None), [])
        self.assertEqual(buildings, initial)

    def test_realigned_group_rejects_lost_or_repeated_pair_records(self):
        p = [[0., 0.], [0., 15.], [7., 15.], [7., 0.]]
        entry = dict(building="one", corners=p, direction=16., axis=0,
                     axes=[[16., .91, 200]] * 3, wall=dict(cells=41), roof_cells=90,
                     pairs=[dict(pair_index=i, samples=125) for i in range(2)])
        data = dict(layout_fit=dict(aligned_rows=[entry],
                                    stereo_envelope={"one": dict(planes={"0": {}})}),
                    metric_capture=dict(stereo=dict(pairs=[dict(kept=200)] * 2)),
                    buildings=[dict(id="one", aligned_group=True, height_source="stereo", footprint_xz=p)])
        self.assertEqual(verify(data), 1)
        for replacement in [[], entry["pairs"][:1], entry["pairs"][:1] * 2]:
            sample = copy.deepcopy(data)
            sample["layout_fit"]["aligned_rows"][0]["pairs"] = replacement
            with self.assertRaises(ValueError):
                verify(sample)


if __name__ == "__main__":
    unittest.main()
