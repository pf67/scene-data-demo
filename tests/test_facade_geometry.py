"""Regression checks for inferred architectural details and closed recesses."""
from pathlib import Path
import math
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/blender_village"), str(ROOT / "tools/blender_bridge")]
from facade_geometry import chimney_positions, entrance_edge, plinth_spans, wall_openings
from bridge_client import find_blender_binary, run_blender_script


def house(style="gable_slate_tile", role="facade"):
    return {
        "index": 7, "archetype": style, "roof_swatch": "slate_roof",
        "walls": [
            {"role": role, "length_m": 22., "neighbor_gap_m": 3.5},
            {"role": "party_wall", "length_m": 25., "neighbor_gap_m": .3},
        ],
    }


class FacadeTests(unittest.TestCase):
    def test_high_eave_does_not_add_an_unrequested_floor(self):
        for count, height in ((1,4.9),(2,8.4),(3,9.)):
            wall = wall_openings({**house(), "stories":count}, 0, 22., height)
            self.assertEqual(len({o.bottom for o in wall if o.kind=="window"}), count)

    def test_terraces_and_service_facades(self):
        b = house()
        self.assertEqual(entrance_edge(b), 0)
        openings = wall_openings(b, 0, 22., 5.6)
        self.assertEqual(sum(o.kind == "door" for o in openings), 3)
        self.assertTrue(any(o.bottom > 3 for o in openings))
        self.assertFalse(wall_openings(b, 1, 25., 5.6))
        self.assertEqual(wall_openings(house("metal_shed"), 0, 5., 3.)[0].kind, "shutter")
        shop = wall_openings(house(role="shopfront"), 0, 9., 6.)
        self.assertEqual({o.kind for o in shop}, {"window", "shutter"})

    def test_frame_clearances_and_thresholds(self):
        for h in (2.45, 3.6, 4.85, 5.2, 8.45):
            for length in (3., 5.65, 12., 24., 38.):
                for b in (house(), house(role="shopfront"), house("blue_shed")):
                    openings = wall_openings(b, 0, length, h)
                    for i, op in enumerate(openings):
                        self.assertGreater(op.bottom, .04)
                        self.assertLess(op.bottom + op.height, h - .20)
                        self.assertGreater(op.x - op.width/2, .3)
                        self.assertLess(op.x + op.width/2, length - .3)
                        for other in openings[i+1:]:
                            gap_x = abs(op.x - other.x) - (op.width + other.width)/2
                            gap_y = max(op.bottom, other.bottom) - min(
                                op.bottom + op.height, other.bottom + other.height)
                            self.assertGreater(max(gap_x, gap_y), .16)
                        if op.kind in ("door", "shutter"):
                            for start, end in plinth_spans(length, openings):
                                self.assertTrue(end < op.x - op.width/2 or start > op.x + op.width/2)

    def test_chimneys_follow_rotated_ridge(self):
        top = np.array([[0., 5., 1.], [5., 5., 1.], [5., 5., 21.], [0., 5., 21.]])
        positions = list(chimney_positions(top, 1.8))
        self.assertEqual(len(positions), 2)
        for p, yaw in positions:
            self.assertAlmostEqual(p[0], 2.5)
            self.assertAlmostEqual(p[1], 6.8)
            self.assertLess(abs(math.cos(yaw)), .0001)
        self.assertFalse(list(chimney_positions(top, 0.)))

    def test_blender_closed_volume_and_shed_pitch(self):
        try:
            find_blender_binary()
        except FileNotFoundError:
            self.skipTest("Blender is not installed")
        # Recesses must remove the exact pocket volume, not just add surface decals.
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "check.py"
            script.write_text(f"""
import bpy, bmesh, sys
import numpy as np
sys.path.insert(0, {str(ROOT / 'tools/blender_village')!r})
from facade_geometry import recess_wall, wall_openings
for rise in [0., .18]:
    bpy.ops.mesh.primitive_cube_add(size=2)
    bm = bmesh.new()
    bm.from_mesh(bpy.context.object.data)
    for v in bm.verts:
        v.co.x *= 8
        v.co.y *= 3
        v.co.z = (v.co.z + 1) * (2.6 + (rise / 2 if v.co.x > 0 else 0))
    volume = bm.calc_volume()
    openings = wall_openings({house()!r}, 0, 16., 5.2)
    recess_wall(bm, np.array([-8,0,3]), np.array([1,0,0]), 16., 5.2, np.array([0.,0.,1.]), openings)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    assert all(e.is_manifold for e in bm.edges)
    assert abs(volume - bm.calc_volume() - sum(o.width * o.height * o.depth for o in openings)) < .01
    bm.free()
print('RECESSES_OK')
""", encoding="utf8")
            self.assertIn("RECESSES_OK", run_blender_script(script, []).stdout)
