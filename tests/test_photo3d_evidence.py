"""Mechanism tests independent of installed depth weights or sample scenes."""
from pathlib import Path
import hashlib
import json
import math
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'skills/photo-to-realistic-3d/scripts'
sys.path[:0]=[str(SCRIPT),str(ROOT/'tools/blender_village'),str(ROOT/'tools/blender_bridge')]
import details
import fidelity
from blender_bridge_addon import colmap_intrinsics_to_blender_camera
from facade_geometry import wall_openings
from layout_fit import solve, choose_disjoint
from projection import project, silhouette, roof_planes, unproject_to_height
from survey import prepare, register_views, template, validate
from photo3d import choose_repair
from stages import save
from segment import candidates, suppress, tiles, decode_rle, service_segment
from surface_evidence import SurfaceEvidence


def look_at(eye, target=(0,2,0), fx=600, fy=570):
    eye=np.array(eye,dtype=float)
    f=np.subtract(target,eye)
    f/=np.linalg.norm(f)
    side=np.cross(f,[0,1,0])
    side/=np.linalg.norm(side)
    r=np.asarray([side,np.cross(f,side),f])
    return dict(fx=fx,fy=fy,cx=320,cy=240,width=640,height=480,r_cw=r.tolist(),t_cw=(-r@eye).tolist())


def building(x=0):
    corners=np.array([[-4,3],[4,3],[4,-3],[-4,-3]],dtype=float)+[x,0]
    return dict(id="block"+str(x), footprint_xz=corners.tolist(), roof_swatch="concrete_roof",
                archetype="flat_parapet",index=x,stories=2,height_m=6.,
                points_3d=[[u,6.,v] for u,v in corners],ridge_rise=0,
                walls=[dict(role="facade",neighbor_gap_m=5.,length_m=8. if i%2==0 else 6.,
                            outward_xz=[[0.,1.],[1.,0.],[0.,-1.],[-1.,0.]][i]) for i in range(4)])


class Array:
    def __init__(self,data):
        self.data=np.asarray(data)
    def detach(self):return self
    def cpu(self):return self
    def float(self):return self
    def numpy(self):return self.data
    def reshape(self,*shape):return self.data.reshape(*shape)


class PortableEvidence(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        self.img=self.path/'test.png'
        self.cam=look_at([0,23,32])
        self.rgb=np.full((480,640,3),128,np.uint8)
        Image.fromarray(self.rgb).save(self.img)
        self.job=self.path/'job'
        self.job.mkdir()

    def test_intrinsics_keep_both_aspect_components_legal(self):
        for w,h in [(640,480),(400,900)]:
            for fx,fy in [(400,200),(450,450),(460,510)]:
                c=colmap_intrinsics_to_blender_camera(fx,fy,100,145,w,h)
                self.assertGreaterEqual(min(c["pixel_aspect_x"],c["pixel_aspect_y"]),1.)
                self.assertAlmostEqual(c["pixel_aspect_x"]/c["pixel_aspect_y"],fy/fx)
                self.assertAlmostEqual(c["lens"]/c["sensor_width"]*w,fx)

    def test_reject_cross_photo_out_of_bounds_and_ambiguous_polygons(self):
        data=template(self.img)
        data['roofs']=[dict(id="x",polygon=[[20,30],[50,30],[50,70],[20,70]])]
        validate(data,self.img)
        for broken in ([[0,0],[70,70],[0,70],[70,0]],[[20,20],[700,20],[30,100]],
                       [[0,1],[9,0],[1,float('nan')]]):
            with self.assertRaises(ValueError):
                validate({**data,'roofs':[dict(id='x',polygon=broken)]},self.img)
        with self.assertRaises(ValueError):
            validate({**data,"source_sha256":"wrong"},self.img)
        with self.assertRaises(ValueError):
            validate({**data,'roofs':data['roofs']*2},self.img)
        with self.assertRaises(ValueError):
            validate({**data,'source':'machine','roofs':[dict(data['roofs'][0],height_m=7)]},self.img)

    def test_distinct_controls_and_measured_reprojection(self):
        points=np.random.default_rng(7).uniform([-9,0,-8],[9,7,8],(22,3))
        pixels,z=project(points,self.cam)
        pairs=[dict(world=q.tolist(),pixel=p.tolist()) for q,p in zip(points,pixels)]
        view=dict(id="side",file="test.png",intrinsics=[600,570,320,240],size=[640,480],
                  control=pairs[:16],check=pairs[16:],role="holdout",provenance="photo")
        data=dict(views=[view])
        fitted=register_views(data,self.job,self.cam,np.ones((480,640)))[0]
        np.testing.assert_allclose(fitted["r_cw"],self.cam["r_cw"],atol=.00001)
        self.assertTrue(fitted["holdout"])
        self.assertFalse(fitted["allow_facade_bake"])
        view["check"]=[dict(t,pixel=[t["pixel"][0]+60,t["pixel"][1]]) for t in pairs[16:]]
        with self.assertRaisesRegex(ValueError,"Independent"):
            register_views(data,self.job,self.cam,None)
        view["check"]=pairs[1:5]
        with self.assertRaisesRegex(ValueError,"overlap"):
            register_views(data,self.job,self.cam,None)

    def test_holdout_cannot_reuse_source_even_reencoded(self):
        duplicate=self.path/'copy.png'
        Image.fromarray(self.rgb).save(duplicate,compress_level=1)
        data=template(self.img)
        data['views']=[dict(id='x',file=duplicate.name,role='holdout',provenance="photo",
                            sha256=hashlib.sha256(duplicate.read_bytes()).hexdigest())]
        save(self.path/'survey.json',data)
        with self.assertRaisesRegex(ValueError,'Reused'):
            prepare(self.path/'survey.json',self.img,self.job)
        data['views'][0].update(file='../not_a_photo.jpg')
        save(self.path/'survey.json',data)
        with self.assertRaises(ValueError):
            prepare(self.path/'survey.json',self.img,self.job)

    def test_backprojection_matches_an_independent_plane(self):
        corners=np.array(building()['points_3d'])
        xy,_=project(corners,self.cam)
        np.testing.assert_allclose(unproject_to_height(xy,self.cam,6.),corners[:,::2],atol=1.e-6)
        self.assertIsNone(unproject_to_height(xy,self.cam,40.))

    def test_global_optimum_sacrifices_locally_best_candidate(self):
        shapes=[box(0,0,3,3),box(4,0,7,3),box(6,0,9,3),box(11,0,14,3)]
        indices,status=choose_disjoint(shapes,['a','a','b','b'],[.3,.9,.8,.1],[0,3])
        self.assertEqual(indices,[0,2])
        self.assertEqual(status,'optimal')

    def test_paired_constraints_preserve_vehicle_and_improve_placement(self):
        h=building()
        p=np.array(h['footprint_xz'])+[2.,0.]
        poly=silhouette(h,self.cam,p)
        survey=dict(roofs=[dict(id='e',polygon=np.asarray(poly.exterior.coords).tolist())],source='reviewed')
        car=dict(xz=[7.9,0.],yaw_rad=0.,source_box=[410,90,465,127])
        _,summary=solve([h],survey,self.cam,self.rgb,{}, {},[car],[],[])
        self.assertGreater(summary['changed'][h['id']]['after']['iou'],summary['before'][h['id']]['iou'])
        self.assertLess(Polygon(h['footprint_xz']).bounds[2],5.66)
        self.assertEqual(summary['protected_vehicle_boxes'],[car['source_box']])

    def test_assignment_cannot_score_two_marked_roofs_on_one_house(self):
        q=fidelity.score_roofs({'b':box(0,0,8,6)},[dict(id=str(i),polygon=list(box(x,0,x+4,6).exterior.coords)) for i,x in enumerate((0,4))])
        self.assertEqual((q['count'],q['matched'],q['above_half']),(2,1,1))
        self.assertEqual(q['median'],.25)

    def test_solid_window_override_and_clearance(self):
        b=building()
        w=b['walls'][0]
        aperture=dict(x=2.,bottom=1.,width=1.4,height=1.35,kind='window',depth=.145)
        w['apertures']=[aperture]
        self.assertEqual(wall_openings(b,0,8.,6.)[0].depth,.145)
        w['apertures'].append(dict(aperture,x=2.5))
        with self.assertRaisesRegex(ValueError,'overlap'):
            wall_openings(b,0,8.,6.)
        w['role']='party_wall'
        with self.assertRaisesRegex(ValueError,'shared'):
            wall_openings(b,0,8.,6.)

    def test_panel_follows_slope_and_has_no_overhang(self):
        b=building()
        b['ridge_rise']=1.4
        for plane in roof_planes(b):
            pix,_=project(plane,self.cam)
            region=Polygon(pix).buffer(-5.)
            pts=details.roof_panel(b,region,self.cam)
            if pts:
                self.assertEqual(len(pts),4)
                self.assertGreater(float(np.ptp(np.asarray(pts)[:,1])),.3)
                return
        self.fail("No aligned solar panel")

    def test_image_only_masks_and_deduplication(self):
        mask=np.zeros((90,110),np.uint8)
        mask[10:70,20:90]=1
        state=dict(scores=Array([.89]),masks=[Array(mask)])
        items=list(candidates(state,'roof',(0,0,110,90),(640,480),.3))
        self.assertEqual(len(items),1)
        self.assertEqual(len(suppress(items*3)),1)
        self.assertEqual(len(list(tiles(640,480,2))),5)
        mask[:40,5:90]=1
        self.assertFalse(list(candidates(state,'roof',(0,100,110,190),(640,480),.3)))

    def test_worker_masks_validate_dimension_order_and_stay_on_worker(self):
        raw=decode_rle({"size":[2,3],"counts":[1,3,2]},(3,2))
        np.testing.assert_array_equal(raw,[[0,1,1],[1,0,0]])
        for counts in ([1,2],[1,-1,6],[5,2],[1,True,4]):
            with self.assertRaises(ValueError):
                decode_rle({"size":[2,3],"counts":counts},(3,2))
        with self.assertRaises(ValueError):
            service_segment(self.img,"https://not-local.example.invalid",{},.3,1,640)

    def test_bounded_repair_reuses_only_this_attempts_unmodified_evidence(self):
        from stages import freeze_estimate,reuse_estimate
        base=self.job/'attempt-00'
        fresh=self.job/'attempt-01'
        base.mkdir()
        fresh.mkdir()
        (base/'swatches').mkdir()
        out=base/'swatches/x.png'
        out.write_bytes(self.img.read_bytes())
        save(base/'village_spec.json',{"photo":str(out),"nested":[{"foo":str(out)}]})
        save(base/'survey.json',{})
        save(base/'input_evidence.json',{})
        frozen=freeze_estimate(base)
        save(base/'village_spec.json',{"photo":"incorrect"})
        reuse_estimate(frozen,fresh)
        record=json.loads((fresh/'village_spec.json').read_text())
        self.assertEqual(record["photo"],str(fresh/'swatches/x.png'))
        self.assertTrue((fresh/'swatches/x.png').is_file())
        out.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"Changed preparation"):
            reuse_estimate(frozen,fresh)

    def test_unchanged_raw_depth_and_no_sampling_of_an_occluder(self):
        masks=dict(exclude=np.zeros((20,20),np.uint8),roof=np.ones((20,20),np.uint8),wall=np.zeros((20,20),np.uint8))
        masks["exclude"][5:9,7:12]=1
        np.savez_compressed(self.job/'surface_masks.npz',**masks)
        save(self.job/'survey.json',dict(roofs=[dict(id='r',polygon=[[0,0],[19,0],[19,19],[0,19]])]))
        spec=dict(layout_fit=dict(assignment={'b':'r'},changed={'b':{}},strategy='balanced'))
        evidence=SurfaceEvidence(spec,self.job)
        raw=np.full((20,20),23.,np.float32)
        v,u=np.indices(raw.shape,dtype=np.float32)
        rgb=np.full((20,20,3),110,np.float32)
        visible=np.ones_like(raw,bool)
        visible[0]=False
        raw[9,9]=0
        before=raw.copy()
        row=dict(surface='roof',building='b')
        weight=evidence.depth_weight(row,raw,np.full_like(raw,21.),u,v,visible,rgb,visible)
        self.assertEqual(row['offset_m'],2.)
        self.assertEqual(weight[9,9],0.)
        self.assertEqual(weight[6,8],0.)
        self.assertEqual(weight[0].max(),0.)
        self.assertGreater(weight[11,10],.9)
        np.testing.assert_array_equal(raw,before)
        evidence.conservative=True
        self.assertFalse(evidence.depth_weight(row,raw,np.full_like(raw,21.),u,v,visible,rgb,visible).any())

    def test_jamb_intervals_allow_different_sills_but_count_an_extra_storey(self):
        from photo3d_geometry import count_window_rows, jamb_spans
        pos=np.array([[0.,.8,0],[0.,.8,.145],[0.,2.1,0],[0.,2.1,.145]])
        edges=np.array([[0,1],[2,3],[0,2],[1,3]])
        spans=list(jamb_spans(pos,edges,np.array([True,True,False,False])))
        self.assertEqual(spans,[(.8,2.1)])
        self.assertEqual(count_window_rows(spans+[(.94,2.35),(1.2,2.06),(3.4,4.65)]),2)
        self.assertEqual(count_window_rows(spans+[(2.18,3.06),(3.4,4.65)]),3)
        self.assertFalse(list(jamb_spans(pos,edges[:3],np.array([True,True,False]))))

    def test_recovery_uses_unused_outlines_and_respects_obstructions(self):
        from roof_recovery import recover,retint_roofs
        from estimate_scene import reviewed_geometry
        mark=building(11)
        ring=[list(pt) for pt in silhouette(mark,self.cam).exterior.coords[:-1]]
        survey=template(self.img)
        survey["roofs"]=[dict(id='r2',polygon=ring,height_m=6.,stories=2)]
        masks=details.image_masks(survey,[])
        ground=dict(bounds_xz=[-5,5,-10,10])
        for occupied in (True,False):
            first=building()
            first["ridge_rise"]=1.5
            houses=[first]
            record=dict(assignment={},unmatched=["r2"],strategy="balanced")
            links={}
            result=recover(houses,links,record,survey,self.cam,self.rgb,np.zeros((480,640)),masks,
                           ground,{},[],[mark] if occupied else [],[],reviewed_geometry)
            self.assertEqual(len(result),int(not occupied))
            self.assertEqual(len(houses),1+int(not occupied))
            if not occupied:
                self.assertFalse(result[0]["inside_depth_grid"])
                self.assertTrue(houses[1]["has_eave_overhang"])
                self.assertFalse(record["unmatched"])
                self.assertTrue(retint_roofs(houses,links,self.cam,self.rgb,masks,False))
                self.assertTrue(json.dumps([houses,result],allow_nan=False))

    def test_reject_entire_roof_as_panel_and_discard_self_intersections(self):
        from segment import simple_ring
        self.assertFalse(simple_ring([[0,0],[3,4],[0,5],[3,0]]))
        self.assertTrue(simple_ring([[0,0],[4,0],[4,3],[2,1],[0,3]]))
        survey=template(self.img)
        q=[[110,110],[210,110],[210,152],[110,152]]
        survey["roofs"]=[dict(id="r",polygon=q)]
        survey["regions"]=[dict(id="p",kind="solar_panel",polygon=q,score=.71)]
        clean,problems=details.screen_regions(survey,self.rgb)
        self.assertEqual(problems[0]["reason"],"whole_roof")
        self.assertFalse(clean["regions"])
        self.assertEqual(len(survey["regions"]),1)

    def test_real_pose_requires_new_elevation_and_holdout_is_separate(self):
        self.assertGreater(fidelity.pose_separation(self.cam,look_at([33,14,0]),np.zeros(3)),88)
        self.assertLess(fidelity.pose_separation(self.cam,look_at([0,12,30]),np.zeros(3)),1.)
        fit=dict(provenance="photo",azimuth_from_reference=90,away_walls=0)
        hold=dict(provenance="photo",nearest_fit_azimuth=5,luma_corr=.62,mae_luma=18)
        report=dict(reference=hold,surface_summary=dict(wall_outcomes={"local":3}),fit_views={"a":fit},
                    holdouts={"b":hold},roof_evidence=dict(count=7,median=.86,matched=6))
        errors=fidelity.decide(report,"multiview")[0]
        self.assertIn("no_new_wall_observation",errors)
        self.assertIn("repeated_viewpoint",errors)
        hold["nearest_fit_azimuth"]=38
        fit["away_walls"]=2
        self.assertEqual(fidelity.decide(report,"multiview")[0],[])

    def test_shaded_paint_requires_distinct_measurements_and_consistent_colour(self):
        from bake_multiview import _lift_shaded_paint
        ref=np.full((22,22,3),160.,np.float32)
        shade=np.full_like(ref,90.)
        mask=np.ones_like(shade[:,:,0],bool)
        self.assertIs(_lift_shaded_paint(ref,shade,mask,{"distinct_probes":10}),shade)
        evidence={"distinct_probes":100}
        self.assertGreater(_lift_shaded_paint(ref,shade,mask,evidence).mean(),120.)
        shade[:,:,1]=160
        self.assertIs(_lift_shaded_paint(ref,shade,mask,evidence),shade)

    def test_road_preserves_unobserved_ground_and_does_not_extend_into_a_house(self):
        from street_evidence import trace_road,street_fields,paved_appearance
        path=np.column_stack([np.linspace(-8,8,9),np.zeros(9)])
        road=dict(detected=True,centerline_xz=path,road_left_edge_xz=path+[0,-3],road_right_edge_xz=path+[0,3])
        y,x=np.indices((480,640))
        ray=np.stack([(x-320)/600,(y-240)/570,np.ones_like(x)],axis=2)@np.asarray(self.cam["r_cw"])
        depth=(-23/ray[:,:,1]).astype(np.float32)
        cfg=template(self.img)
        rec=trace_road(road,[building(15)],[],self.cam,self.rgb,depth,cfg,[])
        self.assertGreater(rec["observed_m"],12)
        self.assertLess(max(p[0] for p in rec["centers"]),12.)
        xx,zz=np.meshgrid(np.arange(-24,24,.3),np.arange(-24,24,.3))
        bev=dict(bounds_xz=[-24,24,-24,24],res_m=.3,ndsm=xx,xx=xx,zz=zz)
        street_fields(bev,rec)
        terrain=np.full((*xx.shape,3),175.,np.float32)
        paved_appearance(bev["street_field"],rec,terrain,np.full_like(terrain,104.),0*xx,0*xx)
        self.assertLess(terrain[80,80].mean(),130)
        self.assertEqual(terrain[10,80].mean(),175)
        self.assertFalse(trace_road(road,[],[],self.cam,self.rgb,depth*0,cfg,[]))

    def test_nearest_chart_occlusion_and_backface(self):
        face=np.asarray([[-3,0,0],[3,0,0],[3,5,0],[-3,5,0]],float)
        views=[(face,np.array([0.,0.,1.])),(face+[0.,0.,2.],np.array([0.,0.,1.])),
               (face+[0.,0.,3.],np.array([0.,0.,-1.]))]
        counts=fidelity.visible_chart_counts(views,dict(eye=[0,2.5,12],target=[0,2.5,0],lens_mm=36))
        self.assertGreater(counts[1],1000)
        self.assertEqual(counts[0]+counts[2],0)

    def test_synthetic_view_cannot_satisfy_independent_acceptance_or_hide_lost_boxes(self):
        r=dict(roof_evidence=dict(count=10,matched=9,median=.72),surface_summary=dict(wall_outcomes={'local':16}),
               reference=dict(luma_corr=.58,mae_luma=22.),fit_views=dict(a=dict(provenance="synthetic")),
               holdouts=dict(b=dict(provenance="synthetic",luma_corr=.9,mae_luma=5)),missing_boxes=[])
        self.assertFalse(fidelity.decide(r,"reference")[0])
        self.assertIn("no_independent_views",fidelity.decide(r,"multiview")[0])
        self.assertIn("synthetic_fit",fidelity.decide(r,"multiview")[0])
        r['missing_boxes']=fidelity.dropped([[1,3,4,5]],[dict(source_box=[1,3,4,6])])
        self.assertIn('missing_protected_objects',fidelity.decide(r,"structure")[0])
        kw=dict(available=False,device="cpu",stage="geometry")
        self.assertEqual(choose_repair(["missing_protected_objects"],used=[],**kw),"conservative_layout")
        r['missing_boxes']=[]
        old=dict(local=18,reference=dict(luma_corr=.75,mae_luma=19.))
        errors=fidelity.decide(r,"reference",old)[0]
        self.assertIn("wall_evidence_regression",errors)
        self.assertIn("reference_regression",errors)
        self.assertEqual(choose_repair(errors,used=[],**kw),"refit_finishes")
        self.assertEqual(choose_repair(errors,used=["refit_finishes"],**kw),"conservative_layout")
        self.assertIsNone(choose_repair(errors,used=["refit_finishes","conservative_layout"],**kw))
        self.assertIsNone(choose_repair(["no_independent_views"],used=[],**kw))
        self.assertEqual(choose_repair(["weak_roof_alignment"],used=[],**kw),"refit_outlines")


if __name__=="__main__":
    unittest.main()
