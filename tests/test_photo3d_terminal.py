"""Geometric, material and holdout regressions for clipped rows, with synthetic inputs only."""
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"skills/photo-to-realistic-3d/scripts"),str(ROOT/"tools/blender_village"),
              str(ROOT/"tools/blender_bridge")]
from ambient_probes import probes,select
from facade_geometry import wall_openings
from fit_sun import side_loss,supported_sky
from garage_frames import pair,register
from layered_roof import return_uv
from projection import roof_planes
from roof_courses import hip_chart
from shaded_ground import shadow_cells
from structure_solids import components,solids
from terminal_platforms import platforms
from terminal_returns import check, fitted, local, make_sections
from transverse_garage import conflicting_tree


def parent():
    fp=[[0.,0.],[23.,0.],[23.,-12.],[0.,-12.]]
    return dict(id="row",footprint_xz=fp,roof_xz=[[-.4,.5],[23.4,.5],[23.4,-12.25],[-.4,-12.25]],
                height_m=5.2,ridge_rise=3.7,terminal_cap={"edge":1},stories=2,archetype="gable_slate_tile",
                roof_swatch="slate_roof",wall_swatch="plaster_white",side_wall_swatch="plaster_white",
                observed_wall_rgb=[192,182,169],observed_roof_rgb=[88,98,108])


def cloud(which=(0,1), wall=True):
    data=[]
    for group in which:
        for x in np.arange(.2,13.52,.40):
            for d in np.arange(.2,12.,.40):
                height=5.2+min(d,12.-d)*3.7/6. if x<4.8 else 3.85+min(d,12.-d,13.45-x)*.55
                data.extend([[x,d,height+.012*group,group]]*7)
        if wall:
            for d in np.linspace(.25,11.76,48):
                for h in np.linspace(.71,2.45,16):
                    data.append([12.78+.05*group,d,h,group])
    return np.array(data,np.float32)

class TestReturns(TestCase):
    def test_archived_run_without_apron_observations(self):
        from tempfile import TemporaryDirectory
        from facade_checks import audit
        spec=dict(layout_fit={"stereo_envelope":{}},cameras=[dict(cam_key="ref")],
                  metric_capture={"stereo":{"pairs":[]}},buildings=[],detail_evidence={"stereo_facades":[]})
        with TemporaryDirectory() as d:
            np.savez(Path(d)/"surface_masks.npz")
            result=audit(Path(d),{},spec,dict(calibration={},source_sha256="entry",views=[]),{})
            self.assertNotIn("end_aprons",result)
            self.assertNotIn("end_transitions",result)

    def test_recovery_requires_held_cells_and_two_groups(self):
        result=fitted(cloud(),parent())
        self.assertEqual(result["step_m"],4.8)
        self.assertGreater(result["test_cells"],30)
        self.assertLess(result["after_m"],result["before_m"])
        self.assertEqual([w["group"]for w in result["walls"]],[0,1])

    def test_never_promote_a_burst(self):
        duplicates=np.vstack([cloud((0,))]*3)
        self.assertIsNone(fitted(duplicates,parent()))

    def test_no_end_wall_no_extension(self):
        self.assertIsNone(fitted(cloud(wall=False),parent()))

    def test_no_gap_bridging(self):
        z=cloud()
        self.assertIsNone(fitted(z[(z[:,0]<2.)|(z[:,0]>3.2)],parent()))

    def test_holdouts_and_generated_frames_never_enter_fit(self):
        for camera in (dict(holdout=True),dict(holdout=False,provenance="generated")):
            self.assertIsNone(local({},camera,None,0,rear=True))

    def test_two_bodies_have_closed_joints(self):
        b=parent()
        first,second=make_sections(b,fitted(cloud(),b),18)
        self.assertGreater(Polygon(second["roof_xz"]).distance(Polygon(first["roof_xz"])),.32)
        self.assertEqual(second["stories"],1)
        for block in (first,second):
            parts=solids(block,next(components(block)))
            self.assertGreater(len(parts),10)
            for _,v,polygons in parts:
                self.assertTrue(np.isfinite(v).all())
                edges={}
                for face in polygons:
                    for a,c in zip(face,face[1:]+face[:1]):
                        key=tuple(sorted((a,c)))
                        edges[key]=edges.get(key,0)+1
                self.assertEqual(set(edges.values()),{2})

    def test_opposite_end_retains_the_same_axis(self):
        b=parent()
        b["terminal_cap"]["edge"]=3
        first,second=make_sections(b,fitted(cloud(),b),20)
        self.assertLess(max(np.array(second["roof_xz"])[:,0]),0.)
        self.assertGreater(second["hip_insets_m"][0],0.)
        self.assertEqual(second["hip_insets_m"][1],0.)
        self.assertEqual(first["terminal_near"],1)

    def test_missing_parent_link_fails(self):
        with self.assertRaises(ValueError):
            check(None,dict(layout_fit={},buildings=[dict(id="unknown",tail_joint={"edge":1})]),{},{})

    def test_do_not_add_empty_decks(self):
        self.assertFalse(platforms({},None,None,{}))

    def test_low_procedural_crown_only(self):
        b=parent()
        tree=dict(id="tree",xz=[26.,-16.],height_m=3.2)
        # In the parent coordinate system the inward axis is negative Z.
        roof=Polygon([[20,-13],[35,-13],[35,-23],[20,-23]])
        points=np.array([[3.,16.,5.8,tag] for tag in [1,2] for _ in range(74)])
        self.assertTrue(conflicting_tree(tree,b,points,roof))
        for key in ("protected","measured","source_box","source_view"):
            self.assertIsNone(conflicting_tree(dict(tree,**{key:True}),b,points,roof))
        self.assertIsNone(conflicting_tree(dict(tree,height_m=6.7),b,points,roof))
        self.assertIsNone(conflicting_tree(tree,b,points[:74],roof))


class TestRelighting(TestCase):
    def test_metric_hip_coordinates(self):
        b=make_sections(parent(),fitted(cloud(),parent()),20)[1]
        face=roof_planes(b)[2]
        o,u,v,uv=return_uv(face)
        np.testing.assert_allclose([o+x*u+y*v for x,y in uv],face,atol=1.e-6)
        xyz,mask,normal=hip_chart(b,2,10)
        self.assertAlmostEqual(float(np.ptp(xyz[mask]@normal)),0.,places=5)
        self.assertGreater(normal[1],0.)
        self.assertGreater(mask[-4].sum(),mask[4].sum())

    def test_no_broken_hip_uv(self):
        with self.assertRaises(ValueError):
            return_uv([[0,0,0],[2,3,0],[4,1,1]])

    def test_probe_projection_is_vertical_in_blender(self):
        pixels=np.zeros((4,5,3));pixels[-1,2]=[230,102,87]
        result=side_loss(pixels,dict(camera="test",regions=[
            dict(xy=[[2,0]],level="sun",rgb=[230,102,87],building="wall",edge=0)]))
        self.assertEqual(result["error"],0.)

    def test_camera_roles(self):
        cam=dict(cam_key="excluded",holdout=True,survey_view=True,provenance="photo")
        self.assertFalse(probes([],{},[{},cam],{"views":[dict(role="holdout",provenance="photo")]},{}))

    def test_burst_rejection(self):
        row=dict(camera="a",regions=[dict(building="one",edge=0,support=320)])
        self.assertFalse(select([row,dict(row,camera="b")]))
        other=dict(camera="c",regions=[dict(building="one",edge=2,support=190)])
        self.assertEqual([r["camera"] for r in select([row,dict(row,camera="b"),other])],["a","c"])

    def test_side_support_breaks_reference_tie(self):
        first=dict(color=dict(loss=5.,rgb_error=27.),correlation=.59,mae=32.,
                   side_checks=[dict(camera=k,error=24.)for k in "abc"])
        second=dict(first,mae=31.87,side_checks=[dict(camera=k,error=16.)for k in "abc"])
        self.assertIs(supported_sky(first,[second]),second)
        self.assertIs(supported_sky(first,[dict(second,mae=33.)]),first)
        second["side_checks"][2]["error"]=30.
        self.assertIs(supported_sky(first,[second]),first)

    def test_darkness_alone_is_not_a_lawn(self):
        field=np.full(120,.35)
        record=dict(x=field,d=field,y=field,rgb=np.zeros((120,3)))
        self.assertEqual(shadow_cells(record,dict(grade=0.),12.,0.),[])


class TestGarage(TestCase):
    def gates(self,extra=.0):
        params=dict(grade=.80,panels=[dict(pocket_m=.68),dict(pocket_m=.15)])
        rows=[SimpleNamespace(camera=k,eye=np.array([0.,i*2.+extra,4.])) for i,k in enumerate("ab")]
        def measure(p,j,*args):
            return dict(camera=p.camera,x=3.+6.*j,width=5.07,sill=.9,top=3.10)
        with patch("garage_frames.observe",side_effect=measure):
            values=pair([rows,rows],params,12.,4.)
            self.assertFalse(pair([rows,[rows[0]]],params,12.,4.))
            self.assertFalse(pair([[rows[0]]*3,rows],params,12.,4.))
        return params,values

    def test_physical_sectional_setback(self):
        params,r=self.gates()
        b=dict(id="g",garage_return=params,footprint_xz=[[0,0],[12,0],[12,-8],[0,-8]],
               height_m=4.,walls=[dict(role="facade")for _ in range(4)])
        register([b],{"g":r})
        register([b],{"g":r},verify=True)
        self.assertEqual(sorted(p.depth for p in wall_openings(b,2,12.,4.)),[.15,.68])
        b["walls"][2]["sectional_centers"]=[]
        with self.assertRaises(ValueError):
            register([b],{"g":r},verify=True)
        with self.assertRaises(ValueError):
            wall_openings(b,2,12.,4.)

    def test_unverified_deep_doors_rejected(self):
        _,r=self.gates()
        b=dict(walls=[dict(role="facade",apertures=[r[0]["opening"]])])
        with self.assertRaises(ValueError):
            wall_openings(b,0,12.,4.)
