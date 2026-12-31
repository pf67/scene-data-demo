"""Perspective tests for the supplementary review. The original aperture is not refitted."""
from pathlib import Path
import sys
import unittest

import numpy as np
from shapely.geometry import box

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from check_photo3d_visibility import clip_plane, projection_cache, score


class OcclusionReview(unittest.TestCase):
    def setUp(self):
        self.cam=dict(r_cw=np.eye(3),t_cw=[0,0,0],cx=100.,cy=100.,fx=100.,fy=100.)
        self.aperture=box(80.,80.,120.,120.)
        self.origin=np.array([0.,0.,10.])
        self.normal=np.array([0.,0.,-1.])

    def test_near_cover_keeps_only_lower_half(self):
        pts=np.array([[-1.,-1.,5.],[1.,-1.,5.],[1.,0.,5.],[-1.,0.,5.]])
        cache=projection_cache(pts[[[0,1,2],[2,3,0]]],self.cam)
        hit=score(cache,self.aperture,box(80.,100.,120.,120.),self.origin,self.normal)
        self.assertAlmostEqual(hit["hidden"],.5)
        self.assertEqual(hit["visible_iou"],1.)
        self.assertEqual(self.aperture.area,1600.)

    def test_tangential_or_behind_facade_does_not_hide(self):
        for depth in (10.,21.):
            tri=np.array([[[-8.,-8.,depth],[8.,-8.,depth],[0.,8.,depth]]])
            hit=score(projection_cache(tri,self.cam),self.aperture,self.aperture,
                      self.origin,self.normal)
            self.assertEqual((hit["hidden"],hit["visible_iou"]),(0.,1.))

    def test_intersection_is_clipped_before_projection(self):
        pts=np.array([[-.5,-1.,5.],[.5,-1.,5.],[0.,1.,15.]])
        trimmed=clip_plane(pts,self.normal,self.origin,margin=0.)
        self.assertEqual(trimmed.shape,(4,3))
        self.assertLessEqual(trimmed[:,2].max(),10.)
        hit=score(projection_cache(pts[None,:,:],self.cam),self.aperture,self.aperture,
                  self.origin,self.normal)
        self.assertGreater(hit["hidden"],.1)
        self.assertLess(hit["hidden"],.25)

    def test_no_area_remaining_is_a_miss(self):
        tri=np.array([[[-4.,-4.,5.],[4.,-4.,5.],[0.,4.,5.]]])
        hit=score(projection_cache(tri,self.cam),self.aperture,self.aperture,
                  self.origin,self.normal)
        self.assertEqual(hit,dict(visible_parts=[],hidden=1.,visible_iou=0.))


if __name__=="__main__":
    unittest.main()
