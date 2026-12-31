"""The edge-recovery pass must not turn gaps or repeated poses into evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "skills/photo-to-realistic-3d/scripts"), str(BASE / "tools/blender_village")]
import clipped_ends as ends
from stages import save


class EndRecovery(unittest.TestCase):
    def test_continuation_preserves_points_along_both_wall_directions(self):
        old = dict(footprint_xz=[[0, 0], [20, 0], [20, 8], [0, 8]])
        longer = dict(footprint_xz=[[0, 0], [26, 0], [26, 8], [0, 8]])
        fit = dict(offset=-.7, slope=.012, grade=.82, cells=83)
        for edge in (0, 2, 3):
            new = ends.carry_plane(old, longer, edge, fit)
            a, u, n, length = ends.frame(old, edge)
            b, v, normal, span = ends.frame(longer, edge)
            for x in [0., length*.25, length]:
                point = a + x*u + n*(fit["offset"] + fit["slope"]*(x-length*.5))
                after = new["offset"] + new["slope"]*((point-b)@v - span*.5)
                self.assertAlmostEqual(float((point-b)@normal), after, places=4)
            self.assertEqual((new["grade"], new["cells"]), (.82, 83))
        longer["footprint_xz"][1][1] = 1
        with self.assertRaises(ValueError):
            ends.carry_plane(old, longer, 0, fit)

    def test_atomic_progress_write_retries_a_temporary_windows_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "run.json"
            save(dest, {"status": "initial"})
            real_replace = Path.replace
            attempts = []
            def transient(path, target):
                attempts.append(json.loads(dest.read_bytes())["status"])
                if len(attempts) <= 2:
                    err = PermissionError("file in use")
                    err.winerror = 5
                    raise err
                return real_replace(path, target)
            with patch.object(Path, "replace", transient), patch("stages.time.sleep") as wait:
                save(dest, {"status": "next"})
            self.assertEqual(attempts, ["initial"]*3)
            self.assertEqual(wait.call_count, 2)
            self.assertEqual(json.loads(dest.read_bytes()), {"status": "next"})

    def test_write_error_must_remain_visible_without_corrupting_the_old_file(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "report.json"
            save(dest, {"status": "fail"})
            with patch.object(Path, "replace", side_effect=PermissionError("denied")), patch("stages.time.sleep") as wait:
                with self.assertRaises(PermissionError):
                    save(dest, {"status": "pass"})
                wait.assert_not_called()
            self.assertEqual(json.loads(dest.read_bytes()), {"status": "fail"})

    def test_exactly_one_clipped_end(self):
        points = np.array([[0., 0.], [20., 0.], [20., 8.], [0., 8.]])
        self.assertEqual(ends.contacts(points, [-5, 20.1, -1, 10]), 1)
        self.assertEqual(ends.contacts(points, [-.07, 25., -1, 10]), 0)
        self.assertIsNone(ends.contacts(points, [-2, 25., -1, 10]))
        self.assertIsNone(ends.contacts(points, [0, 20., -1, 10]))

    def test_stop_at_a_gap_in_the_roof_or_the_wall(self):
        evidence = [2, 3, 4, 2, 2, 3, 2, 2, 3, 3]
        for bad in (0, 1):
            hole = evidence.copy()
            hole[4] = bad
            self.assertEqual(ends.continuous(evidence, hole), 4)
            self.assertEqual(ends.continuous(hole, evidence), 4)
        self.assertEqual(ends.continuous(evidence, evidence), len(evidence))

    def test_same_pair_at_two_resolutions_counts_once(self):
        dist = np.tile(np.arange(1., 6., 1.), 10)
        ids = np.repeat([2, 2], len(dist)//2)
        ok = np.full(len(dist), True)
        cells = np.arange(.5, 6.5)
        np.testing.assert_array_equal(ends.supported_bins(dist, ids, ok, cells, 3), np.ones(5))
        ids[-len(dist)//2:] = 3
        np.testing.assert_array_equal(ends.supported_bins(dist, ids, ok, cells, 3), np.full(5, 2))

    def test_missing_or_back_facing_camera_cannot_vote(self):
        pose = dict(eye=np.array([0., 3., 12.]), r=np.diag([1., -1., -1.]),
                    t=np.array([0., 3., 12.]), k_full=np.array([[350.,0.,320.],[0.,350.,240.],[0.,0.,1.]]),
                    size=(640, 480))
        origin = np.zeros(2)
        direction = np.array([0., 1.])
        target = np.array([0., 4., 0.])
        self.assertTrue(ends.camera_sees(pose, origin, direction, target))
        self.assertFalse(ends.camera_sees(None, origin, direction, target))
        self.assertFalse(ends.camera_sees(pose, origin, -direction, target))
        self.assertFalse(ends.camera_sees(pose, origin, direction, target+[50.,0.,0.]))

    def test_reject_detached_wings_duplicate_sources_and_shortened_roof(self):
        pairs = [dict(pair=[0,1], kept=200), dict(pair=[1,2], kept=200)]
        votes = [dict(pair_index=i, samples=80) for i in range(2)]
        gable = dict(kind="cross_gable", edge=0, validation_cells=24, before_m=.81, after_m=.19, evidence=votes)
        claim = dict(terminal=1, extension_m=3.2, overhang_m=.4,
                     initial=[[0.,0.],[20.,0.],[20.,8.],[0.,8.]],
                     roof=[[0.,0.],[23.2,0.],[23.2,8.],[0.,8.]],
                     retained_sides=[2] * 9, ridge_cells=[2] * 9,
                     profile=dict(cells=57, median_error_m=.15), gable=gable,
                     rectified=[dict(pair_index=i, samples=300, pair=q["pair"]) for i, q in enumerate(pairs)],
                     wall=votes, ridge=votes)
        b = dict(terminal_cap=dict(edge=1, length=.4), terminal_gable=gable, stereo_structures=[gable])
        bounds = [-3., 20.1, -2., 10.]
        row = dict(end_recovery=claim, corners=claim["roof"])
        ends.verify(b, row, pairs, bounds)
        for extra in (dict(extension_m=2.4), dict(wall=votes[:1]*2),
                      dict(ridge_cells=[1]*9), dict(overhang_m=1.1),
                      dict(rectified=claim["rectified"][:1]*2)):
            with self.assertRaises(ValueError):
                ends.verify(b, dict(row, end_recovery=dict(claim, **extra)), pairs, bounds)
        damaged = copy.deepcopy(b)
        damaged["stereo_structures"].clear()
        with self.assertRaises(ValueError):
            ends.verify(damaged, row, pairs, bounds)
        with self.assertRaises(ValueError):
            ends.verify(b, {}, pairs, bounds)


if __name__ == "__main__":
    unittest.main()
