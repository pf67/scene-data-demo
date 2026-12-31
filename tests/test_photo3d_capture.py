"""Reproducible calibration and rework tests. No user photographs, models or network."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon,box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"skills/photo-to-realistic-3d/scripts"),
                str(ROOT/"tools/blender_village"), str(ROOT/"tools/blender_bridge")]
import calibrated
import comparison
import fidelity
import metric_pose
from projection import project, roof_planes
from segment import boxes_from_regions
from stereo_capture import stereo_pairs, view_depth
from stereo_roofs import shape_profile, trimmed_neighbor
from street_props import clear_kerbs, poles
from survey import combine_capture, prepare, template
from view_details import fit_regions, registered_details
from visual_qc import facade_camera
from fit_sun import shortlist


def camera(eye=(0.,10.,22.)):
    eye = np.array(eye)
    front = np.array([0.,2.,0.])-eye
    front /= np.linalg.norm(front)
    right = np.cross(front,[0.,1.,0.])
    right /= np.linalg.norm(right)
    rot = np.array([right,np.cross(front,right),front])
    return dict(cam_key="survey_00",r_cw=rot.tolist(),t_cw=(-rot@eye).tolist(),fx=640.,fy=640.,
                cx=320.,cy=240.,width=640,height=480,holdout=False)


def record():
    c = camera()
    world = np.array([[x,y,z] for x in (-6,-3,3,6) for y,z in ((0,3),(2,1),(6,-2))], float)
    uv,_ = project(world,c)
    tracks = [dict(pixel=p.tolist(),world=q.tolist(),pair=[1,2]) for p,q in zip(uv,world)]
    return dict(rotation=c["r_cw"],translation=c["t_cw"],intrinsics=[640.,640.,320.,240.],tracks=tracks)


def house():
    quad = [[-4,3],[4,3],[4,-3],[-4,-3]]
    walls = [dict(role="facade",length_m=8. if i%2==0 else 6.,neighbor_gap_m=12.,outward_xz=n)
             for i,n in enumerate([[0,1],[1,0],[0,-1],[-1,0]])]
    return dict(id="building_01",index=1,height_m=6.,stories=2,footprint_xz=quad,
                points_3d=[[x,6.,z] for x,z in quad],ridge_rise=1.4,walls=walls,archetype="gable_slate_tile")


class CalibratedToolchain(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_frozen_stereo_block_excludes_distant_outliers(self):
        from measured_objects import in_reference_block
        primary = np.repeat([[0., 1., 2.], [10., 0., 9.]], 80, axis=0)
        points = np.array([[1.,1.,6.], [10.,8.,6.], [100.,0.,15.], [1.,4.,110.]])
        keep, stats = in_reference_block(primary, points)
        self.assertEqual(keep.tolist(), [True, True, False, False])
        self.assertEqual(stats["outside"], 2)
        with self.assertRaises(ValueError):
            in_reference_block(primary[:3], points)

    def test_crown_removal_requires_multiple_unobstructed_fit_rays_and_preserves_detector_trees(self):
        from canopy import prune_unseen_crowns
        original = dict(id="t", xz=[0.,0.], height_m=10., radius_m=3.)
        labelled = dict(original,id="confirmed",source_box=[7,8,21,26])
        views = [dict(role="fit", provenance="photo") for _ in range(3)]
        cameras = [dict(camera((k,9.,26.)),cam_key=str(k)) for k in (-6.,6.,0.)]
        depths = {c["cam_key"]:np.full((480,640),50.) for c in cameras}
        def run(frames, view_depths):
            trees=[original.copy(),labelled.copy()]
            record=prune_unseen_crowns(trees, frames, cameras, view_depths)
            self.assertIn(labelled,trees)
            return record
        self.assertEqual(run(views,depths)[0]["tree"],"t")
        self.assertFalse(run([views[0],dict(views[1],role="holdout"),dict(views[2],provenance="synthetic")],depths))
        self.assertFalse(run(views,{k:a*0 for k,a in depths.items()}))
        # A third view resolves the surface near the proposed tree.
        self.assertFalse(run(views,{**depths,"0.0":np.full((480,640),24.)}))
        cameras[1]=dict(cameras[0],cam_key="6.0")
        self.assertFalse(run(views[:2],depths))

    def test_supplemental_tree_needs_depth_and_cannot_replace_confirmed_roofs(self):
        from measured_objects import fit_canopies
        grid = np.ones((11,11), float)
        i,j = np.indices(grid.shape, dtype=float)
        bev = dict(xx=j-5., zz=10*grid, dsm=i+2., ndsm=grid*4., res_m=.4,
                   obs_count=grid, observed_roofs=i<4, veg_mask=i<0, grass_mask=i>=0)
        view = dict(size=[96,96], role="fit", provenance="photo",
                    calibration=dict(intrinsics=[20.,20.,48.,48.],rotation=np.eye(3),translation=np.zeros(3)),
                    regions=[dict(kind="tree", polygon=[[20,20],[86,20],[86,86],[20,86]])])
        depth = np.ones((96,96),np.float32)
        self.assertEqual(fit_canopies(bev, dict(views=[dict(view,role="holdout")]), {"survey_00":depth*10}), {})
        fit_canopies(bev, dict(views=[view]), {"survey_00":depth*3})
        self.assertFalse(bev["veg_mask"].any())
        fit_canopies(bev, dict(views=[view]), {"survey_00":depth*10})
        self.assertTrue(bev["veg_mask"][6:].all())
        self.assertFalse(bev["veg_mask"][:4].any())

    def test_road_samples_require_calibrated_fit_depth_and_low_unblocked_ground(self):
        from ground_materials import fit_paving
        grid = np.zeros((64,64),float)
        view = dict(size=(64,64), role="fit", provenance="photo",
                    regions=[dict(kind="road", polygon=[[4,4],[60,4],[60,60],[4,60]])])
        matrix = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        cam = dict(cam_key="survey_00", fx=10., fy=10., cx=32., cy=32., t_cw=[0.,0.,10.], r_cw=matrix)
        bev = dict(ndsm=grid.copy(), res_m=1., bounds_xz=[-32,32,-32,32], veg_mask=grid>0,
                   supplement_depth={"survey_00":np.full(grid.shape,10.)})
        bev["ndsm"][:,28:35]=4.
        self.assertEqual(fit_paving(bev, dict(views=[dict(view,role="holdout")]),[cam]), 0)
        self.assertGreater(fit_paving(bev, dict(views=[view]),[cam]), 100)
        self.assertEqual(bev["observed_pavement"][32,31], 0.)
        self.assertGreater(bev["observed_pavement"][32,20], .9)

    def test_calibrated_car_cannot_be_relabelled_as_a_primary_or_held_out_box(self):
        from measured_objects import valid_car_sources
        car = dict(id="car_00",source_region="region", source_view="survey_00",view_box=[42,20,54,44])
        measured = dict(status="placed", car="car_00",camera="survey_00", region="region",
                        median_y_m=1.3, support=86)
        spec = dict(metric_capture={"stereo":True}, parked_cars=[car],
                    detail_evidence=dict(supplemental_vehicle_records=[measured]),
                    layout_fit=dict(supplemental_cars=["car_00"]))
        v = dict(provenance="photo", role="fit", regions=[dict(kind="car", id="region",
                  polygon=list(box(42,20,54,44).exterior.coords))])
        self.assertTrue(valid_car_sources(spec,dict(views=[v])))
        for modified in (dict(v,role="holdout"),dict(v,provenance="synthetic")):
            self.assertFalse(valid_car_sources(spec,dict(views=[modified])))
        with patch.dict(car,source_box=[42,20,54,44]):
            self.assertFalse(valid_car_sources(spec,dict(views=[v])))
        with patch.dict(measured,support=8):
            self.assertFalse(valid_car_sources(spec,dict(views=[v])))

    def test_raw_roof_grouping_needs_stereo_continuity_and_keeps_audit(self):
        from roof_groups import group_rows
        cam = dict(intrinsics=[50.,50.,50.,50.], rotation=[[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]],
                   translation=[0.,0.,4.])
        def mark(k, shape):
            return dict(id=k,polygon=list(shape.exterior.coords[:-1]))
        rows = [mark("main",box(30,40,125,110)),mark("wing",box(60,30,83,44)),
                mark("neighbor",box(125,40,200,110)),mark("road",box(130,150,180,200)),
                mark("edge",box(0,120,14,180))]
        depth = np.full((220,220),3.,np.float32)
        depth[115:,:21]=0.
        depth[0:116,:]=12.
        depth[130:,100:]=4.1
        result, intake = group_rows(rows,depth,cam)
        self.assertEqual({q["id"] for q in result},{"main","neighbor"})
        self.assertEqual([q["part"] for q in intake["joined"]],["wing"])
        self.assertEqual({q["reason"] for q in intake["set_aside"]},{"ground","clipped_unmeasured"})
        self.assertEqual(len(intake["raw"]),5)
        depth[30:45,60:84] = 7.
        separate, _ = group_rows(rows, depth, cam)
        self.assertIn("wing",{q["id"]for q in separate})

    def test_revisit_priorities_cover_weak_directions_without_counting_one_wall_twice(self):
        from revisit import priorities
        def v(degrees, wall, fraction):
            return dict(degrees=degrees,local=.01,
                        targets=[dict(building=wall,edge=1,fraction=fraction)])
        report=dict(weak_angles=[0,180,345,90],views=[v(0,"front",.41),v(345,"near",.2),
                    v(90,"front",.21),v(180,"back",.26),v(270,"good",.8)])
        self.assertEqual([p["degrees"]for p in priorities(report)],[0,180])
        self.assertEqual(priorities({}), [])

    def test_camera_loader_rectifies_and_preserves_no_raw_image_tracks(self):
        (self.root/"cameras.txt").write_text("# test\n2 PINHOLE 640 480 600 596 310 239\n")
        (self.root/"images.txt").write_text("1 1 0 0 0 2 0 3 2 foo.png\n300 80 1\n")
        cams = calibrated.camera_table(self.root/"cameras.txt")
        pose = calibrated.extrinsics(self.root/"images.txt",["foo.png"],1.)["foo.png"]
        np.testing.assert_array_equal(pose["eye"],[-2,0,-3])
        source = self.root/"foo.png"
        Image.new("RGB",(640,480),(21,47,128)).save(source)
        k,grey = calibrated.normalize(source,cams["2"],320,self.root/"view.png")
        self.assertEqual(grey.shape,(240,320))
        self.assertEqual(k[1,1],298)
        with self.assertRaises(FileExistsError):
            calibrated.normalize(source,cams["2"],320,self.root/"view.png")

    def test_independent_roof_diagnostic_requires_an_annotated_real_holdout(self):
        from check_holdout import bind
        row = dict(id="roof", polygon=[[10,10],[40,10],[40,55],[10,55]])
        labels = dict(source="reviewed",source_sha256="held",roofs=[row])
        view = dict(sha256="held",role="holdout",provenance="photo")
        survey = dict(source_sha256="main",views=[dict(view,role="fit",sha256="fit"),view])
        self.assertEqual(bind(labels,survey),1)
        for bad in [dict(labels,source_sha256="main"),dict(labels,source_sha256="fit"),
                    dict(labels,source="machine"),dict(labels,roofs=[dict(row,building="house_01")])]:
            with self.assertRaises(ValueError):
                bind(bad,survey)
        for views in [[dict(view,provenance="synthetic")],[view,dict(view,role="fit")]]:
            with self.assertRaises(ValueError):
                bind(labels,dict(survey,views=views))

    def test_ply_axis_conversion_and_single_pixel_visibility(self):
        import struct
        import measure
        xyz=np.array([[1.,2.,3.],[1.,2.,3.]],float)
        color=np.array([[10,28,189],[14,18,20]],np.uint8)
        path=self.root/"points.ply"
        measure.write_ply(path,xyz,color)
        data=path.read_bytes().split(b"end_header\n")[1]
        self.assertEqual(len(data),32)
        self.assertEqual(struct.unpack("<fffBBBB",data[:16]),(1.,-3.,2.,10,28,189,255))
        self.assertEqual(measure.sample_coverage(xyz,dict(calibration=record(),size=[640,480]))["pixels"],1)
        with self.assertRaises(ValueError):
            measure.packed_points(xyz*np.nan,color)

    def test_camera_check_refuses_a_test_pair_or_reusing_target(self):
        item = record()
        check = metric_pose.checked_camera(item,(640,480),0,{0,1,2})
        self.assertEqual(check["registration"]["inliers"],12)
        for pair in ([1,3],[0,1],[2,2]):
            item["tracks"][0]["pair"]=pair
            with self.assertRaisesRegex(ValueError,"own view"):
                metric_pose.checked_camera(item,(640,480),0,{0,1,2})

    def test_calibrated_pose_rejects_wrong_intrinsics_and_repeated_points(self):
        item=record()
        item["intrinsics"][0]=120.
        with self.assertRaisesRegex(ValueError,"Independent camera"):
            metric_pose.checked_camera(item,(640,480),0,{0,1,2})
        item=record()
        item["tracks"][2]=item["tracks"][3]
        with self.assertRaisesRegex(ValueError,"Repeated"):
            metric_pose.checked_camera(item,(640,480),0,{0,1,2})

    def test_metric_scale_reprojects_triangulated_depth_without_synthesizing_gaps(self):
        y,x=np.indices((48,64),dtype=np.float32)
        true_depth=12.+.34*x+.15*y
        uv=np.array([[i,j] for i in range(5,60,4) for j in range(2,40,3)])
        raw=true_depth*.04
        raw[0,0]=0.
        recovered,stats=metric_pose.calibrated_depth(raw,{"uv":uv,"depth":true_depth[uv[:,1],uv[:,0]]})
        self.assertEqual(recovered[0,0],0.)
        np.testing.assert_allclose(recovered[1:],true_depth[1:],atol=.0001)
        self.assertLess(stats["median_relative_error"],.001)

    def test_fit_pair_selection_never_uses_holdout_and_z_buffer_keeps_nearest(self):
        a=dict(size=(100,80),r=np.eye(3),eye=np.array([0.,10.,20.]))
        b={**a,"eye":np.array([2.,10.,20.])}
        self.assertEqual(stereo_pairs([a,None,b]),[(0,2)])
        cam=dict(size=(50,50),r=np.eye(3),t=np.zeros(3),k_full=np.array([[10,0,25],[0,10,25],[0,0,1]]))
        z=view_depth(np.array([[0,0,5.],[0,0,8.]]),cam)
        self.assertEqual(z[25,25],5.)
        self.assertEqual(z[0,0],0.)

    def test_stereo_triangulation_never_imports_a_point_cloud(self):
        k = np.array([[200.,0.,120.],[0.,200.,100.],[0.,0.,1.]])
        a=dict(r=np.eye(3),eye=np.zeros(3),t=np.zeros(3),k=k)
        b=dict(r=np.eye(3),eye=np.array([2.,0,0]),t=np.array([-2.,0,0]),k=k)
        x=np.array([[1.,2.,12.],[-2.,1.,15.]])
        def pixels(c):
            z=(x+c["t"])@k.T
            return z[:,:2]/z[:,2:]
        points,keep=calibrated.triangulate(a,b,pixels(a),pixels(b))
        self.assertTrue(keep.all())
        np.testing.assert_allclose(points,x,atol=1e-5)

    def test_facade_revision_preserves_site_and_verifies_door_coordinates(self):
        from facade_revision import apply, fingerprint, verify_revision, unchanged_walls
        b = house()
        spec = dict(buildings=[b], detail_evidence={})
        source = dict(views=[dict(id="side",role="fit",provenance="photo")])
        row = dict(building=b["id"],camera="side",facades=[dict(edge=0,swatch="plaster_white",
                   openings=[dict(kind="shutter",x=4.,sill=.1,width=5.2,height=2.15)])])
        revision = dict(base="verified",sha256="review",layout=fingerprint(spec),
                        unchanged_walls=unchanged_walls(spec,[row]),
                        request=dict(format="photo3d-facades/1",changes=[row]))
        settings = dict(baseline=dict(manifest_sha256="verified"),facade_revision=revision)
        spec["detail_evidence"]["facade_revision"] = apply(spec,source,revision)
        self.assertEqual(fingerprint(spec),revision["layout"])
        self.assertEqual(b["walls"][0]["apertures"][0]["depth"],.15)
        self.assertNotIn("apertures",b["walls"][1])
        verify_revision(spec,source,settings)
        with patch.dict(b["walls"][2],swatch="red_brick"):
            with self.assertRaisesRegex(ValueError,"unrelated wall"):
                apply(spec,source,revision)
        with patch.dict(b["walls"][0]["apertures"][0],x=3.):
            with self.assertRaisesRegex(ValueError,"missing or changed"):
                verify_revision(spec,source,settings)
        with patch.dict(source["views"][0],role="holdout"):
            with self.assertRaisesRegex(ValueError,"Holdouts"):
                apply(spec,source,revision)
        b["footprint_xz"][1][1]+=.2
        with self.assertRaisesRegex(ValueError,"layout changed"):
            apply(spec,source,revision)

    def test_sectional_garage_requires_actual_panels_and_seal(self):
        from facade_revision import apply,fingerprint,unchanged_walls
        building = house()
        spec = dict(buildings=[building])
        shutter = dict(kind="shutter",style="sectional_white",x=4.,sill=.1,width=5.,height=2.3)
        changes = [dict(building=building["id"],camera="ref",facades=[dict(edge=0,openings=[shutter])])]
        revision=dict(request=dict(format="photo3d-facades/1",changes=changes),
                      layout=fingerprint(spec),unchanged_walls=unchanged_walls(spec,changes),
                      base="approved",sha256="sample")
        apply(spec,dict(views=[]),revision)
        self.assertEqual(building["walls"][0]["sectional_centers"],[4.])
        shell = np.array([[x,y,z]for x in (-2.5,2.5)for y in (.1,2.4)for z in (3.,2.85)])
        record = fidelity.measured_details(spec,{building["id"]:shell})
        self.assertEqual(record["checked"]["sectional_doors"],1)
        self.assertEqual(len(record["defects"]),5)
        with patch.dict(shutter,kind="door"):
            with self.assertRaisesRegex(ValueError,"sectional_white"):
                apply(spec,dict(views=[]),revision)

    def test_facade_edits_reject_geometry_duplicate_walls_and_unknown_fields(self):
        from facade_revision import review_rows
        entry = dict(building="home",camera="ref",facades=[dict(edge=1,openings=[])])
        for changes in ([entry,entry], [dict(entry,height_m=5.)], [dict(entry,facades=[dict(edge=4)])],
                        [dict(entry,facades=[dict(edge=1,openings=[dict(kind="window",x=3.,
                          sill=.1,width=2.,height=1.,depth=0.)])])]):
            with self.assertRaises(ValueError):
                list(review_rows(dict(format="photo3d-facades/1",changes=changes),dict(views=[])))

    def test_short_axis_ridge_and_unmeasured_small_patch(self):
        b=house()
        x,z=np.meshgrid(np.linspace(-3.95,3.95,20),np.linspace(-2.95,2.95,18))
        xyz=np.stack([x,5.+2.*(1.-np.abs(x)/4.),z],axis=-1).reshape(-1,3)
        fit=shape_profile(xyz,b["footprint_xz"])
        self.assertEqual(fit["ridge_axis"],1)
        self.assertAlmostEqual(fit["height_m"],5.)
        self.assertIsNone(shape_profile(xyz[:70],b["footprint_xz"]))
        b["ridge_axis"]=1
        ridge=roof_planes(b)[0][:2]
        self.assertAlmostEqual(ridge[0][0],ridge[1][0])

    def test_paired_roof_colour_cannot_override_an_explicit_finish_or_measured_red_tile(self):
        from scipy.spatial import cKDTree
        from stereo_roofs import adjust_profile
        x,z = np.meshgrid(np.linspace(-3.9,3.9,22), np.linspace(-2.9,2.9,18))
        xyz = np.stack([x, 5.+1.4*(1.-np.abs(z)/3.), z],axis=-1).reshape(-1,3)
        tree = cKDTree(xyz[:,::2])
        for pigment, record, expected in [
            ([127,117,117], {}, "slate_roof"),
            ([127,117,117], {"roof_swatch":"terracotta_tile"}, "terracotta_tile"),
            ([170,98,77], {}, "terracotta_tile"),
        ]:
            b = dict(house(), roof_swatch="terracotta_tile", archetype="gable_red_tile")
            adjust_profile(b, record, None, tree, {"xyz":xyz, "rgb":np.tile(pigment,(len(xyz),1))})
            self.assertEqual(b["roof_swatch"], expected)

    def test_supplementary_car_identity_survives_camera_reordering(self):
        from fidelity import supplemental_boxes
        camera = dict(sha256="a", provenance="photo", role="fit")
        other = dict(camera, sha256="b")
        car = dict(view_box=[34,66,74,90], source_view="survey_00")
        first = supplemental_boxes(dict(parked_cars=[car]),dict(views=[camera,other]))
        again = supplemental_boxes(dict(parked_cars=[dict(car,source_view="survey_01")]),dict(views=[other,camera]))
        self.assertEqual(first, again)
        self.assertNotEqual(first,supplemental_boxes(dict(parked_cars=[car]),dict(views=[other,camera])))

    def test_trim_an_attached_wing_without_moving_the_outer_end(self):
        b=house()
        obstacle=box(-7,-5,-2,5)
        fraction,p=trimmed_neighbor(b,obstacle)
        self.assertGreater(Polygon(p).distance(obstacle),.32)
        self.assertAlmostEqual(p[:,0].max(),4.)
        self.assertGreater(fraction,.5)
        self.assertIsNone(trimmed_neighbor(b,box(-5,-3,5,3)))

    def test_split_only_recovers_the_missing_part_of_a_previously_larger_roof(self):
        from projection import silhouette
        from roof_recovery import split_support
        cam = camera((0., 18., 36.))
        b = house()
        a = np.asarray(b["footprint_xz"], float)
        old = a.copy()
        old[old[:, 0] > 0, 0] += 9.
        row = dict(id="fragment", score=.24,
                   polygon=list(silhouette(b, cam, a+[9., 0.]).exterior.coords[:-1]))
        change = dict(method="outline", old=old.tolist())
        cue = dict(edge=.45, fill=.84)
        record = dict(changed={b["id"]: change}, outline_support={"fragment": cue})
        self.assertIs(split_support([b], record, row, cam), b)
        for shift in (0., 21.):
            unmatched = list(silhouette(b, cam, a+[shift, 0.]).exterior.coords[:-1])
            self.assertIsNone(split_support([b], record, dict(row, polygon=unmatched), cam))
        self.assertIsNone(split_support([b], record, dict(row, score=.07), cam))
        with patch.dict(cue, edge=.16):
            self.assertIsNone(split_support([b], record, row, cam))
        with patch.dict(cue, fill=.45):
            self.assertIsNone(split_support([b], record, row, cam))
        with patch.dict(change, old=a.tolist()):
            self.assertIsNone(split_support([b], record, row, cam))

    def test_recover_two_separate_measured_roofs_without_using_evaluation_views(self):
        from estimate_scene import reviewed_geometry
        from projection import silhouette
        from roof_recovery import recover
        cam=camera((0.,18.,36.))
        rgb=np.full((480,640,3),135,np.uint8)
        labels,patches=[],{}
        for loc,identifier in ((-11.,"a"),(11.,"b")):
            h=house()
            h["points_3d"]=(np.array(h["points_3d"])+[loc,0.,0.]).tolist()
            rect=np.array(h["footprint_xz"],float)+[loc,0.]
            x,z=np.meshgrid(np.linspace(-3.97,3.97,21),np.linspace(-2.95,2.95,19))
            xyz=np.stack([loc+x,6.+1.4*(1.-np.abs(z)/3.),z],axis=-1).reshape(-1,3)
            labels.append(dict(id=identifier,score=.65,polygon=list(silhouette(h,cam).exterior.coords[:-1])))
            patches[identifier]=dict(rect=rect,score=.65,area=48.,points=xyz)
        seen = dict(unmatched=["a","b"],strategy="balanced",assignment={},outline_support={})
        observed = recover([house()],{},seen,dict(roofs=labels,source="machine"),cam,rgb,
                           np.zeros((480,640)),dict(exclude=np.zeros((480,640),np.uint8)),
                           dict(bounds_xz=[-26,26,-18,18]),{},[],[],[],reviewed_geometry,measured=patches)
        self.assertEqual([item["mark"] for item in observed],["a","b"])
        self.assertTrue(all(q["height_source"]=="stereo" for q in observed))
        self.assertEqual(seen["unmatched"],[])

    def test_disagreeing_cameras_cannot_confirm_paint(self):
        from bake_multiview import consistent_shade
        surface=np.full((20,20,3),157.,np.float32)
        dark=np.full_like(surface,65.)
        score=np.ones((20,20))
        interior=score>0
        inputs=[("ref",dark,score),("back",dark+60.,score)]
        evidence={}
        self.assertIs(consistent_shade(inputs,surface,dark,interior,evidence),dark)
        self.assertEqual(evidence,{})
        inputs[-1]=("side",dark+2.,score)
        self.assertGreater(consistent_shade(inputs,surface,dark,interior,evidence).mean(),105.)
        self.assertEqual(evidence["stereo_paint"]["texels"],400)

    def test_paired_plaster_requires_distinct_source_pixels_in_two_agreeing_cameras(self):
        from bake_multiview import paired_paint
        y,x = np.indices((46,60))
        patch = np.full((*x.shape,3),155.,np.float32)
        weight = np.ones_like(x,dtype=float)
        for pigment in ([62.,80.,114.],[232.,223.,216.]):
            best = np.broadcast_to(pigment,patch.shape).astype(np.float32)
            samples = [("a",best,weight),("b",best+2.,weight)]
            coords = {"a":(x,y),"b":(x+6.,y+3.)}
            def try_patch(views, pixels, finish="plaster_grey"):
                row = dict(material=finish)
                value = paired_paint(views,patch,best,weight>0,row,pixels)
                return value,row
            value, row = try_patch(samples,coords)
            self.assertIsNotNone(value)
            self.assertEqual(set(row["paired_finish"]["witnesses"]),{"a","b"})
            self.assertTrue(np.all(value<=1.13))
            self.assertIsNone(try_patch(samples[:1],coords)[0])
            self.assertIsNone(try_patch(samples,dict(coords,b=(x*0,y*0)))[0])
            self.assertIsNone(try_patch(samples,coords,"red_brick")[0])
            self.assertIsNone(try_patch([samples[0],("b",best-40.,weight)],coords)[0])
            self.assertIsNone(try_patch([samples[0],("b",best,weight*(x<9))],coords)[0])

    def test_stereo_surface_filter_rejects_roof_and_preserves_grass(self):
        from ground_materials import estimate_ground,lay_paving
        x,z=np.meshgrid(np.arange(24)+.5,np.arange(24)+.5)
        xyz=np.repeat(np.stack([x,0*x,z],axis=2).reshape(-1,3),4,axis=0)
        rgb=np.full(xyz.shape,100,np.uint8)
        rgb[xyz[:,0]<10]=[75,145,45]
        bev=dict(bounds_xz=[0.,24.,0.,24.],res_m=1.,ndsm=np.zeros((24,24)))
        bev["ndsm"][-6:,:]=5.
        estimate_ground(bev,xyz,rgb)
        self.assertGreater(bev["paving_classes"][8,18,0],.9)
        self.assertLess(bev["paving_classes"][8,4,0],.1)
        self.assertLess(bev["paving_classes"][-2,18,0],.1)
        terrain=np.full((24,24,3),170.,np.float32)
        lay_paving(bev["paving_classes"],x*0,terrain,terrain.copy(),terrain.copy(),x*0)
        self.assertLess(terrain[8,18].mean(),120.)
        self.assertEqual(terrain[8,4].mean(),170.)

    def test_surface_details_use_confirmed_view_without_touching_manual_openings(self):
        b=house()
        c=camera()
        uv,_=project(np.array([[-1.,3.5,3.],[1.,3.5,3.],[1.,5.,3.],[-1.,5.,3.]]),c)
        v=dict(size=[640,480],provenance="photo",regions=[dict(kind="window",id="w1",polygon=uv.tolist())])
        self.assertFalse(fit_regions([b],v,c,np.full((480,640),2.,np.float32)))
        data=dict(views=[v])
        with patch("view_details.fit_regions",side_effect=AssertionError("holdout leaked")):
            self.assertEqual(registered_details([b],data,[{**c,"holdout":True}],{}),([],{}))
        self.assertTrue(fit_regions([b],v,c,None))
        measured=b["walls"][0]["registered_openings"][0]
        self.assertAlmostEqual(measured["width"],2.)
        self.assertAlmostEqual(measured["bottom"],3.5)
        b["walls"][0]["opening_evidence"]="reviewed"
        self.assertFalse(fit_regions([b],v,c,None))

    def test_measured_reveal_coordinates_are_checked_against_the_mesh(self):
        b=house()
        b["walls"][0]["apertures"]=[dict(x=4.,bottom=1.,height=1.5,width=2.,depth=.145)]
        xyz=np.array([[x,y,z] for x in (-1.,1.) for y in (1.,2.5) for z in (3.,2.855)])
        spec={"buildings":[b]}
        self.assertFalse(fidelity.measured_details(spec,{b["id"]:xyz})["defects"])
        self.assertTrue(fidelity.measured_details(spec,{b["id"]:xyz[:4]})["defects"])

    def test_pole_geometry_and_kerb_filter(self):
        c=camera()
        px,_=project(np.array([[5.,0.,0.],[5.,7.,0.]]),c)
        p=[px[0]+[-1,0],px[0]+[1,0],px[1]+[1,0],px[1]+[-1,0]]
        mask=dict(id="post",kind="pole",polygon=p)
        found=poles([mask,mask],c,[],{},[],[],[-40,40,-40,40])
        self.assertEqual(len(found),1)
        self.assertAlmostEqual(found[0]["height_m"],7.,delta=.1)
        row=dict(kind="kerb",a_xz=[2.,-3.],b_xz=[2.,4.])
        keep,removed=clear_kerbs([row,dict(row,kind="fence")],dict(centers=[[0,0],[6,0]],half_width_m=3.))
        self.assertEqual(len(keep),1)
        self.assertEqual(removed,[row])

    def test_mask_capture_binding_and_holdout_leak_rejection(self):
        im=self.root/"input.png"
        Image.new("RGB",(320,320),(4,5,6)).save(im)
        data=template(im)
        data["views"]=[dict(id="alt",file="alt.png",sha256="bad",role="holdout",provenance="photo")]
        capture=self.root/"a.json"
        labels=self.root/"b.json"
        capture.write_text(json.dumps(data))
        labels.write_text(json.dumps(template(im)))
        with self.assertRaisesRegex(ValueError,"Holdouts"):
            combine_capture(im,capture,labels,self.root/"c.json",[("alt",str(labels))])
        with self.assertRaisesRegex(ValueError,"Holdouts"):
            combine_capture(im,capture,labels,self.root/"c.json",[("alt.png",str(labels))])
        joined=combine_capture(im,capture,labels,self.root/"c.json")
        self.assertEqual(joined["views"],data["views"])
        region=dict(kind="car",score=.86,polygon=[[1,1],[8,1],[8,6],[1,6]])
        output=boxes_from_regions(dict(joined,regions=[region]))
        self.assertEqual(output["cars"],[[1,1,8,6,.86]])

    def test_mask_fit_alias_is_unique_and_verified(self):
        im=self.root/"input.png"
        view=self.root/"view-04.png"
        Image.new("RGB",(320,320),(4,5,6)).save(im)
        Image.new("RGB",(320,320),(14,25,36)).save(view)
        data=template(im)
        mark=template(view)
        data["views"]=[dict(id="shot-04",file=view.name,sha256=mark["source_sha256"],
                            role="fit",provenance="photo")]
        mark["regions"]=[dict(id="one",kind="window",polygon=[[1,1],[22,1],[22,26],[1,26]])]
        capture=self.root/"a.json"
        labels=self.root/"b.json"
        side=self.root/"d.json"
        capture.write_text(json.dumps(data))
        labels.write_text(json.dumps(template(im)))
        side.write_text(json.dumps(mark))
        def attach(*names):
            return combine_capture(im,capture,labels,self.root/"c.json",[(key,side) for key in names])
        self.assertEqual(attach("shot-04"),attach(view.name))
        self.assertEqual(attach(view.name)["views"][0]["regions"],mark["regions"])
        with self.assertRaisesRegex(ValueError,"unique"):
            attach("shot-04",view.name)
        view.write_bytes(im.read_bytes())
        with self.assertRaisesRegex(ValueError,"Unexpected fit photograph"):
            attach(view.name)

    def test_split_and_merge_flags_are_independent_of_a_best_shape_match(self):
        marks=[dict(id="ref",polygon=list(box(0,0,10,6).exterior.coords))]
        split={"a":box(0,0,4.5,6),"b":box(5,0,10,6)}
        self.assertEqual(comparison.conflicts(split,marks)["possible_splits"],{"ref":["a","b"]})
        marks=[dict(id=k,polygon=list(v.exterior.coords)) for k,v in split.items()]
        self.assertEqual(comparison.conflicts({"both":box(0,0,10,6)},marks)["possible_merges"],{"both":["a","b"]})

    def test_close_camera_and_sun_finalists_use_actual_geometry_and_keep_initial(self):
        b=house()
        view=facade_camera(dict(camera={"target":[0.,0.,0.]},buildings=[b]))
        self.assertIsNotNone(view)
        self.assertGreater(np.linalg.norm(np.subtract(view["eye"],view["target"])),8.)
        initial=dict(azimuth=10,elevation=30,energy=5.,score=.22,mae=36.)
        alternate=dict(azimuth=45,elevation=43,energy=4.,score=.29,mae=37.)
        rows=shortlist([initial,alternate])
        self.assertEqual(rows[0],dict(azimuth=10,elevation=30,energy=5.))
        self.assertIn(dict(azimuth=45,elevation=43,energy=4.),rows)


if __name__=="__main__":
    unittest.main()
