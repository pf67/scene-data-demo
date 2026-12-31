"""Synthetic gable faces, original-camera identity and solid connection tests."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"), str(ROOT / "tools/blender_village")]
from gable_plane import add_faces, locate, verify
from structure_solids import basis, solids


class GableFrontTests(unittest.TestCase):
    def setUp(self):
        self.b = dict(footprint_xz=[[-8., 4.], [8., 4.], [8., -4.], [-8., -4.]],
                      aligned_group=True, height_source="stereo", height_m=5.)
        self.f = dict(kind="cross_gable", edge=0, x=8., width=7.4, rise=2.4, depth=4., small=False)
        self.pairs = [dict(kept=3000), dict(kept=3000)]
        x, y = np.meshgrid(np.linspace(-2., 2., 23), np.linspace(.36, 2.04, 29))
        x, y = x.ravel(), y.ravel()
        self.cloud = np.vstack([np.column_stack([x, y+5., 4.-s+np.sin(7*x)*.015]) for s in (.52, .55)])
        self.tags = np.repeat([0, 1], len(x))

    def test_recess_raises_fascia_while_preserving_ridge(self):
        result = locate(self.b, self.f, self.cloud, self.tags)
        self.assertAlmostEqual(result["inward_m"], .535, delta=.012)
        fitted = dict(self.f, face_plane=result)
        verify(self.b, fitted, self.pairs)
        def corners(feature):
            origin, local = basis(self.b, feature)
            triangle, = [xyz for mat, xyz, _ in solids(self.b, feature) if mat == "Gable"]
            return (triangle - origin) @ local.T
        before = corners(self.f)
        after = corners(fitted)
        self.assertEqual(after[2, 1], before[2, 1])
        self.assertTrue(np.all(after[:3, 2] < 0))
        np.testing.assert_allclose(after[:2, 1] - before[:2, 1], .535*.6, atol=.01)
        np.testing.assert_array_equal(after[3], before[3])

    def test_missing_disagreeing_or_sparse_witness_cannot_move_a_face(self):
        self.assertIsNone(locate(self.b, self.f, self.cloud, self.tags*0))
        sparse = self.tags.copy()
        sparse[:-18] = 0
        self.assertIsNone(locate(self.b, self.f, self.cloud, sparse))
        conflict = self.cloud.copy()
        conflict[self.tags == 1, 2] -= .4
        self.assertIsNone(locate(self.b, self.f, conflict, self.tags))
        self.assertIsNone(locate(self.b, dict(self.f, small=True), self.cloud, self.tags))

    def test_preserve_reviewed_or_unrelated_buildings(self):
        for exception in (dict(measured=True), dict(protected=True),
                          dict(height_source="reviewed"), dict(aligned_group=False)):
            feature = copy.deepcopy(self.f)
            add_faces(dict(self.b, **exception), [feature], self.cloud, self.tags, None)
            self.assertEqual(feature, self.f)
        add_faces(self.b, [self.f], self.cloud, self.tags, None)
        self.assertIn("face_plane", self.f)

    def test_bad_height_or_duplicate_source_is_an_error(self):
        surface = locate(self.b, self.f, self.cloud, self.tags)
        for update in (dict(inward_m=1.2), dict(rise_at_base_m=.8),
                       dict(sources=surface["sources"][:1]*2)):
            feature = dict(self.f, face_plane=dict(surface, **update))
            with self.assertRaises(ValueError):
                verify(self.b, feature, self.pairs)


if __name__ == "__main__":
    unittest.main()
