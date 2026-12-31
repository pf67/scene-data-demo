"""Offline CPU checks for revisits, visibility, materials and additional metric volumes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"),
                str(ROOT / "tools/blender_village"), str(ROOT / "tools/blender_bridge")]

from capture_revisits import validate_set, stage, digest_pixels
from coat_balance import calibrate
from facade_scan import Patch
from ground_border import border_points, measure as bed, apply_surface
from layered_roof import synthesize
from low_terrace import track_access
from new_views import validate_plan
from photo3d_geometry import sha, shell_metrics
from plan_revisits import select_sets
from revisit_depth import along_sensor_y, measure_triple
from roof_courses import courses, match_rows
from secondary_landings import terminal, floor_boxes
from side_survey import backproject, acceptable, check
from stereo_structures import project_area
from structure_solids import solids, side_terrain
from wall_fusion import paint, adequate_resolution, gather


def block(key="test", length=10., height=4.):
    footprint = [[0.,0.], [length,0.], [length,-7.], [0.,-7.]]
    return dict(index=0,id=key,height_m=height,footprint_xz=footprint,stories=1,
        points_3d=[[x,height,z] for x,z in footprint],ridge_rise=1.9,ridge_axis=0,
        roof_swatch="slate_roof",archetype="gable_slate_tile",
        walls=[dict(apertures=[],role="facade",finish_source="building",neighbor_gap_m=14.,
                    swatch="plaster_warm") for i in range(4)])


def photo(n, color=(218,211,204), half=None):
    x,y=np.meshgrid(np.arange(264),np.arange(120))
    mask=np.ones(x.shape,bool)
    if half is not None:
        mask=(x<134) if half<0 else (x>=134)
    rgb=np.zeros((*mask.shape,3),np.uint8)
    rgb[:]=color
    uv=np.stack((x*.61,y*.62),axis=2).astype(np.float32)
    return Patch("revisit_%02d"%n,np.array([1.2*n,6.,10.]),.88,12.,
        cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),rgb,mask,mask,np.zeros_like(mask),
        uv,{},np.zeros_like(x,dtype=np.float32))


class RevisitTests(unittest.TestCase):
    def test_reused_resized_photo_not_a_new_camera(self):
        base=dict(calibration={},source_sha256="a",views=[dict(sha256="held")])
        rows=[dict(name=str(i),source_sha256="s"+str(i),sha256="r"+str(i)) for i in range(3)]
        for field,value in (("sha256","held"),("source_sha256","a"),("name","1")):
            bad=deepcopy(rows)
            bad[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_set(dict(base,revisits=bad))
        for truncated in (rows[:1],rows[:2],rows*13):
            with self.assertRaises(ValueError):
                validate_set(dict(base,revisits=truncated))

    def test_reencoded_pixels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            image=p/"side.png"
            Image.new("RGB",(256,200),(70,122,83)).save(image,compress_level=1)
            original=digest_pixels(image)
            Image.new("RGB",(256,200),(70,122,83)).save(image,compress_level=8)
            view=dict(file=image.name,sha256=sha(image),size=[256,200],id="revisit_00")
            with patch("capture_revisits.validate_set"),self.assertRaisesRegex(ValueError,"Reused"):
                stage(dict(revisits=[view]),p,p,{original})

    def test_reserve_cannot_use_revisit_even_as_pose_anchor(self):
        survey=dict(source_sha256="primary",calibration={},views=[],
                    revisits=[dict(name="same.JPG",source_sha256="source",sha256="smaller")])
        plan=dict(format="photo3d-reserve/1",source_sha256="primary",reference={},
                  fit=["primary"],anchors=[],views=[])
        for key in ("anchors","views"):
            for record in (dict(name="other.JPG",source_sha256="source"),
                           dict(name="same.JPG",source_sha256="other")):
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,"Revisit"):
                    validate_plan(dict(plan,**{key:[record]}),ROOT,survey)

    def test_vertical_pair_rotation_preserves_pixel_rays(self):
        rgb=np.arange(8*12*3,dtype=np.uint8).reshape(8,12,3)
        k=np.array([[8.,0.,6.],[0.,9.,3.],[0.,0.,1.]])
        a=dict(rgb=rgb,k=k,r=np.eye(3),t=np.array([.2,.4,.1]))
        c=along_sensor_y(a)
        self.assertEqual(c["rgb"].shape,(12,8,3))
        for uv in [(3,2),(8,6),(10,1)]:
            x,y=uv
            world=3.*np.linalg.solve(k,np.array([x,y,1.]))-a["t"]
            v=c["k"]@(c["r"]@world+c["t"])
            np.testing.assert_allclose(v[:2]/v[2],[y,11-x],atol=1.e-6)
            np.testing.assert_array_equal(rgb[y,x],c["rgb"][11-x,y])

    def test_two_depth_returns_never_hide_the_nearer_object(self):
        def cam(x):
            return dict(size=(120,80),eye=np.array([x,20.,0.]),r=np.eye(3),t=np.zeros(3),
                        k_full=np.eye(3),key="a")
        left=np.array([[0.,0.,6.,4.]])
        right=np.array([[0.,8.,2.,11.]])
        with patch("revisit_depth.stereo_map",return_value=(np.ones((300,3)),None)), \
             patch("revisit_depth.view_depth",side_effect=[left,left,right,right]):
            depths,_=measure_triple([cam(x)for x in (0.,1.,-1.)],[np.zeros((80,120,3),np.uint8)]*3)
        np.testing.assert_allclose(depths[0],[[0.,8.,2.,4.]])

    def test_planning_excludes_repeated_neighbours(self):
        positions=[np.array([x,12.,2.])for x in (-2.,0.,2.)]
        poses=[dict(name=str(j),eye=p,size=(512,384),r=np.eye(3),quality=np.ones((1,15)))
               for j,p in enumerate(positions)]
        probes=([("h",0)],None,None,np.ones(1))
        groups=select_sets(poses,probes,4)
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]["names"][0],"1")
        poses[2]["eye"]=positions[0]
        self.assertFalse(select_sets(poses,probes,1))

    def test_holdout_never_loaded(self):
        source=dict(source_sha256="a",size=[100,90],views=[
            dict(role="holdout",provenance="photo",size=[100,90],sha256="held")])
        cameras=[dict(cam_key="ref"),dict(cam_key="test",holdout=True)]
        with patch("revisit_depth.extra_views",return_value=[]):
            gather(ROOT,source,[block()],{},cameras,{"test":np.ones((90,100))},
                   lambda _:self.fail("Touched a holdout"),{})
        self.assertIsNone(backproject(cameras[1],None,None,block(),0))


class MaterialTests(unittest.TestCase):
    def test_join_disjoint_fields_and_credit_only_new_cells(self):
        left=[replace(photo(i,half=-1),camera="fit"+str(i))for i in (0,1)]
        right=[photo(i,half=1)for i in (2,3)]
        row=paint(block(),0,left+right,dict(grade=0.))
        self.assertEqual(len(row["witnesses"]),4)
        self.assertGreater(row["revisit_cells"],row["support_cells"]*.4)
        self.assertLess(row["revisit_cells"],row["support_cells"]*.6)
        self.assertEqual(row,paint(block(),0,list(reversed(left+right)),dict(grade=0.)))
        same=[replace(photo(i),camera="fit"+str(i))for i in (4,5)]
        self.assertEqual(paint(block(),0,same+right,dict(grade=0.))["revisit_cells"],0)

    def test_same_camera_occluder_or_overzoom_are_not_support(self):
        a=photo(1)
        b=photo(2)
        self.assertIsNone(paint(block(),0,[a,a],{}))
        for view in (replace(b,blocked=np.ones_like(b.valid)),
                     replace(b,behind=np.full_like(b.gray,.73,dtype=float)),
                     replace(b,uv=b.uv*.1),replace(b,eye=a.eye+.05),photo(2,(39,130,34))):
            self.assertIsNone(paint(block(),0,[a,view],{}))
        uv=b.uv.copy()
        uv[...,0]*=.1
        self.assertFalse(adequate_resolution(replace(b,uv=uv)).any())

    def test_keep_manual_and_exclude_openings(self):
        b=block()
        rows=[photo(0),photo(1)]
        before=paint(b,0,rows,{})
        b["walls"][0]["apertures"]=[dict(kind="window",x=5.,bottom=1.,width=4.,height=2.,depth=.145)]
        after=paint(b,0,rows,{})
        self.assertLess(after["support_cells"],before["support_cells"])
        self.assertEqual(after["gross_cells"],before["gross_cells"])
        b["walls"][0]["finish_source"]="reviewed"
        self.assertIsNone(paint(b,0,rows,{}))

    def test_calibration_needs_both_lighting_conditions_and_preserves_reviewed(self):
        blocks=[block(k)for k in ("a","b")]
        for b in blocks:
            b["walls"][0]["field_paint"]=dict(median_rgb=[238,231,223],kind="sunlit")
        self.assertIsNone(calibrate(blocks))
        for b in blocks:
            b["walls"][1]["field_paint"]=dict(median_rgb=[68,82,103],kind="shade")
            b["walls"][2]["finish_source"]="reviewed"
        rows=calibrate(blocks)["assignments"]
        self.assertEqual({q["edge"]for q in rows},{0,1,3})
        self.assertTrue(all(q["source"]=="same_building"for q in rows if q["edge"]==3))
        self.assertTrue(all(np.ptp(q["target_rgb"])<8. for q in rows if q["edge"]==1))

    def test_real_cadence_and_regenerated_pbr(self):
        y,x=np.indices((220,330))
        pattern=135.+18*np.cos(2.*np.pi*y/5.64)+np.sin(x*.1)
        field=dict(quality=19.,gray=pattern.astype(np.float32),near=np.ones_like(x,bool))
        fit=courses(field)
        self.assertAlmostEqual(fit["step"],.141,delta=.01)
        self.assertIsNone(courses(dict(field,near=np.zeros_like(x,bool))))
        self.assertIsNone(courses(dict(field,gray=np.ones_like(pattern,np.float32))))
        args=(dict(pitch_m=.141,median_rgb=[130.,118.,115.]),7.,5.,(200,280),4081)
        maps=synthesize(*args)
        for a,b in zip(maps,synthesize(*args)):
            np.testing.assert_array_equal(a,b)
            self.assertGreater(np.std(a),1.)
        np.testing.assert_allclose(np.linalg.norm(maps[1]/127.5-1.,axis=2),1.,atol=1.e-5)
        self.assertFalse(np.array_equal(maps[0],synthesize(*args[:-1],4002)[0]))

class AdditionalGeometryTests(unittest.TestCase):
    def check_volumes(self,b,obj):
        result=solids(b,obj)
        self.assertGreater(len(result),3)
        for mat,verts,faces in result:
            triangles=[(p[0],p[k],p[k+1])for p in faces for k in range(1,len(p)-1)]
            bad,flat,volume,_=shell_metrics(verts,np.asarray(triangles))
            self.assertEqual((bad,flat),(0,0),mat)
            self.assertGreater(abs(volume),1.e-8,mat)
        return result

    def test_terrace_three_lights_and_stair_clearance(self):
        b=block()
        op=dict(kind="door",x=7.33,width=2.1,height=2.01,depth=.18,bottom=1.434)
        f=dict(kind="porch",edge=0,x=7.2,width=3.6,depth=2.2,grade=.72,top=1.408,
               steps=4,run=.855,stair_side=-1,rail=.99,access={"opening":op})
        area=project_area(b,f)
        self.assertAlmostEqual(area.bounds[0],7.2-1.8-.855)
        parts=self.check_volumes(b,f)
        panes=[v for m,v,_ in parts if m in ("Pane","Slider")]
        self.assertEqual(len(panes),3)
        self.assertTrue(all(np.ptp(q[:,2])>.03 for q in panes))
        self.assertEqual(len({round(float(q[:,2].mean()),3)for q in panes}),2)
        self.assertIsNone(track_access(f,[photo(i)for i in range(4)],10.,4.))

    def test_empty_or_repeated_camera_cannot_add_deck(self):
        b=block(length=31.)
        b["stereo_structures"]=[
            dict(kind="balcony",edge=0,x=x,top=3.15,width=3.5,depth=2.32)for x in (2.,13.)]
        def reading(name,y):
            rng=np.random.default_rng(150)
            return dict(cam=name,eye=np.array([y,7.,8.]),
                        x=28.+.045*rng.standard_normal(350),d=rng.uniform(.63,2.68,350),
                        y=rng.uniform(3.0,4.22,350),rgb=np.tile([161,138,126],(350,1)))
        q=reading("revisit_00",0.)
        self.assertIsNone(terminal(b,0,[q,q,q]))
        near=[q,reading("revisit_01",9.),reading("revisit_02",15.)]
        self.assertIsNone(terminal(b,0,near))
        f=terminal(b,0,[*near,reading("revisit_06",29.)])
        self.assertTrue(acceptable(b,0,f,[b]))
        self.assertIn("outer_end",f["inferred"])
        self.check_volumes(b,f)
        b["revisit_structures"]=[f]
        check([b],{b["id"]:[f]})
        with self.assertRaises(ValueError):
            check([b],{})

    def test_appliance_requires_visible_ground_and_solid_fan(self):
        b=block()
        f=dict(kind="plant_box",edge=0,x=5.,width=.78,grade=.82,depth=.86,
               setback=.12,top=1.57)
        self.assertEqual(floor_boxes(b,0,[],.82),[])
        self.check_volumes(b,f)

    def test_rooftop_repetitions_require_independent_observations(self):
        b=block(length=15.)
        row=[(32+i*46,20)for i in range(11)]
        votes=[dict(camera=f"photo_{i}",eye=np.array([i*3.,7.,10.]),row=row)for i in range(3)]
        self.assertIsNone(match_rows(b,0,votes[:2]))
        self.assertIsNone(match_rows(b,0,[votes[0]]*3))
        f=match_rows(b,0,votes)
        self.assertEqual(len(f["fittings"]),11)
        self.check_volumes(b,f)
        votes[2]["row"]=row[1:]
        self.assertEqual(len(match_rows(b,0,votes)["fittings"]),10)

    def test_service_flight_and_open_terrain_boundaries(self):
        b=block(length=32.)
        f=dict(kind="service_return",edge=0,x=15.,width=18.,depth=1.93,top=3.24,
               direction=1,grade=.71,crest=4.5,stair_x=.8,steps=14,landing=3.12)
        self.check_volumes(b,f)
        b["revisit_structures"]=[f]
        points=np.array(next(side_terrain(b))["points"])
        self.assertAlmostEqual(points[:,1].max(),.71)
        self.assertTrue(np.allclose(points[np.isclose(points[:,0],points[:,0].min()),1],-.02))

    def test_ground_transition_needs_agreement_and_is_local(self):
        b=block()
        rng=np.random.default_rng(61)
        x,d=np.meshgrid(np.linspace(0.,10.,150),np.linspace(.4,5.4,60))
        x=x.ravel()
        d=d.ravel()
        h=.84+.035*rng.normal(size=len(x))
        edge=1.4+.7*np.sin(.6*x)+.6
        colors=np.where((d<edge)[:,None],[197,182,168],[85,124,59])
        def sample(i):
            return dict(cam=f"cam_{i}",eye=np.array([i*3.,18.,12.]),x=x,d=d,y=h,rgb=colors)
        samples=[sample(i)for i in range(3)]
        self.assertFalse(border_points(dict(samples[0],rgb=np.tile([79,125,55],(len(x),1))),10.,.8))
        self.assertIsNone(bed(b,0,samples[:1],.8))
        record=bed(b,0,samples,.8)
        self.assertGreater(len(record["samples"]),8)
        b["revisit_structures"]=[record]
        base=np.full((512,512,3),80,dtype=np.uint8)
        rough=np.full((512,512),235,dtype=np.uint8)
        apply_surface(base,[-3,15,-5,13],[b],rough)
        self.assertGreater(np.count_nonzero(base[...,0]!=80),1000)
        self.assertFalse(np.any(base[:20]!=80))
        self.assertFalse(np.any(rough[:20]!=235))


if __name__=="__main__":
    unittest.main()
