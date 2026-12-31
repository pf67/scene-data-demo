"""CPU regressions for light three-panel windows and their exported thickness."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"), str(ROOT / "tools/blender_village")]

from bright_panes import bright_triples, verify_pane_boxes
from facade_scan import Patch, install


def photograph(index, *, panes=3, offset=0, continuous=False):
    rgb = np.full((132, 181, 3), [205, 193, 180], np.uint8)
    bottom = 0 if continuous else 60
    top = 132 if continuous else 92
    for i in range(panes):
        start = 57 + 18*i + offset
        rgb[bottom:top, start:start+14] = [230, 237, 247]
        if i:
            rgb[bottom:top, start-4:start] = [72, 72, 75]
    yy, xx = np.indices(rgb.shape[:2])
    valid = np.ones_like(xx, bool)
    uv = np.stack([xx*.7+index*3, 108-yy*.7], axis=2)
    return Patch(f"cam_{index}", np.array([2*index, 9., 12.]), .78, 10.,
                 cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb, valid, valid, ~valid, uv, {})


def building():
    return dict(id="detached", stories=1, height_m=4.4,
                footprint_xz=[[-3., 3.], [3., 3.], [3., -3.], [-3., -3.]],
                walls=[dict(role="facade", neighbor_gap_m=5., length_m=6., apertures=[]) for _ in range(4)])


def example():
    b = building()
    photos = [photograph(i) for i in range(4)]
    report = install(b, 0, photos, dict(grade=.74), [])
    op = report["measured"][0]["opening"]
    points = np.asarray(list(product((-1., 1.), repeat=3)))
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            a, c, d, f = np.where(points[:, axis] == sign)[0]
            faces.extend(((a,c,f), (a,d,f)))
    cubes = []
    for shift in (-1, 0, 1):
        center = [-3.+op["x"]+shift*op["width"]/3, op["bottom"]+op["height"]/2, 3.-op["depth"]+.027]
        size = [op["width"]/3-.018, op["height"]-.02, .055]
        cubes.append((points*size*.5+center)[faces])
    return b, np.vstack(cubes)


class BrightPanes(unittest.TestCase):
    def detect(self, photos):
        return bright_triples(photos, .74, 6., 4.4)

    def test_independent_sight_lines_and_one_vote_per_image(self):
        frames = [photograph(i, offset=i%2) for i in range(4)]
        row, = self.detect(frames+[frames[0]])
        self.assertEqual(len(row["witnesses"]), 4)
        self.assertEqual(row["divisions"], 3)
        self.assertEqual(row["gap_m"], 6.)
        self.assertAlmostEqual(row["box"][2], 2.25)
        self.assertTrue(row["bright_panes"])
        self.assertFalse(self.detect(frames[:2]*3))
        self.assertFalse(self.detect([replace(f, eye=frames[0].eye) for f in frames]))

    def test_scratches_and_long_railings_cannot_supply_a_frame(self):
        for kwargs in (dict(panes=2), dict(panes=4), dict(continuous=True)):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(self.detect([photograph(i, **kwargs) for i in range(4)]))
        frames = [photograph(i) for i in range(4)]
        for f in frames:
            f.color[60:92, 57:107] = [239, 243, 252]
            f.gray[60:92, 57:107] = 243
        self.assertFalse(self.detect(frames))

    def test_no_depth_and_an_unseen_middle_pane_are_rejected(self):
        frames = [photograph(i) for i in range(4)]
        self.assertFalse(self.detect([replace(p, valid=p.blocked) for p in frames]))
        for f in frames:
            f.blocked[60:92, 75:89] = True
        self.assertFalse(self.detect(frames))
        self.assertFalse(self.detect([photograph(i, offset=i*6) for i in range(4)]))

    def test_single_storey_measured_frame_cannot_displace_reviewed_input(self):
        b = building()
        b["walls"][0]["opening_evidence"] = "reviewed"
        before = repr(b)
        self.assertIsNone(install(b, 0, [photograph(i) for i in range(4)], dict(grade=.74), []))
        self.assertEqual(before, repr(b))

    def test_all_three_panes_are_complete_and_recessed(self):
        b, panels = example()
        self.assertEqual(verify_pane_boxes([b], {"Detail_Window_LightPanes": panels[::-1]}), 3)
        for damaged in (panels[:-1], panels+[0.,0.,.04], np.repeat(panels[:12],3,axis=0)):
            with self.assertRaises(ValueError):
                verify_pane_boxes([b], {"Detail_Window_LightPanes": damaged})
        panels[1] = panels[0]
        with self.assertRaises(ValueError):
            verify_pane_boxes([b], {"Detail_Window_LightPanes": panels})


if __name__ == "__main__":
    unittest.main()
