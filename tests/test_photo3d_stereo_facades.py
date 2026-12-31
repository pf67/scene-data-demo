"""Synthetic calibration, occlusion and volume tests. No network, weights or GPU."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"skills/photo-to-realistic-3d/scripts"),
                str(ROOT/"tools/blender_village"), str(ROOT/"tools/blender_bridge")]
import facade_scan as scan
from facade_checks import (bound_camera_pairs, verify_witnesses, verify_roof,
                           verify_structures, verify_caps, verify_basins)
from check_facades import compare, visible_openings, reserve_camera
from layout_solver import polygon_corner_skew_deg
from projection import roof_planes, silhouette
from stereo_envelope import (frame, local_grade, wall_plane, inset_walls, roof_profile,
                             safely_resize, extend_split, reconstruct)
from roof_fragments import rejoin
from stereo_structures import peaks, projected_tree_conflict, protect_site
from structure_solids import solids
from new_views import independent_inputs, validate_plan
from photo3d_geometry import sha
from canopy import fit_occluders
from stereo_crowns import crown_groups, lobe_vertices
from field_paint import estimate as field_estimate
from bake_multiview import field_gain
from fidelity import angles
from stereo_structures import service_walls


def house():
    footprint = [[-6,4],[6,4],[6,-4],[-6,-4]]
    return dict(id="unit",footprint_xz=footprint,height_m=4.,stories=1,index=0,
                points_3d=[[x,4.,z] for x,z in footprint],
                ridge_rise=2.,ridge_axis=0,height_source="stereo",archetype="gable_slate_tile",
                walls=[dict(length_m=12. if i%2==0 else 8.,neighbor_gap_m=15.,role="facade")
                       for i in range(4)])


def facade_patch(camera="ref",eye=0.):
    # Grid origin is at (PAD, PAD), rows increase upwards.
    z=np.full((121,313),85,np.uint8)
    z[:18,:]=27
    z[18:70,36:156]=175
    z[36:65,212:248]=26
    img=cv2.cvtColor(z,cv2.COLOR_GRAY2RGB)
    y,x=np.indices(z.shape)
    return scan.Patch(camera,np.array([eye,8.,12.]),.92,18.,z,img,np.ones_like(z,bool),
                      np.ones_like(z,bool),np.zeros_like(z,bool),
                      np.stack([x,y],axis=-1).astype(np.float32),{})


def shell_triangles(parts):
    groups={}
    for mat,v,faces in parts:
        for face in faces:
            for i in range(1,len(face)-1):
                groups.setdefault("Measured_"+mat,[]).append(v[[face[0],face[i],face[i+1]]])
    return {k:np.stack(values) for k,values in groups.items()}


class StereoWallMeasurement(unittest.TestCase):
    @staticmethod
    def extended_hip():
        house_start=house()
        x,z=np.meshgrid(np.linspace(-5.94,10.28,190),np.linspace(-3.96,3.96,110))
        y=4.+2.*np.minimum(1.-abs(z)/4.,np.minimum((10.3-x)/4.,(x+6.)/4.))
        roof=np.stack([x,y,z],axis=-1).reshape(-1,3)
        z,y=np.meshgrid(np.arange(-3.82,3.9,.14),np.arange(.26,3.8,.12))
        wall=np.stack([np.full_like(y,9.5),y,z],axis=-1).reshape(-1,3)
        points=np.vstack([roof,wall])
        part=dict(house(),id="part",ridge_rise=0.,footprint_xz=[[7,4],[10.3,4],[10.3,-4],[7,-4]])
        return [house_start,part],dict(xyz=points,pairs=np.arange(len(points))%2)

    def test_rejoin_only_across_continuous_confirmed_slope(self):
        blocks,cloud=self.extended_hip()
        link={"part":{"id":"cap"}}
        log={"assignment":{"part":"cap"}}
        joins=rejoin(blocks,link,log,cloud,[])
        self.assertEqual([b["id"] for b in blocks],["unit"])
        self.assertEqual(link,{"unit":{"id":"cap"}})
        self.assertEqual(log["assignment"],{"unit":"cap"})
        self.assertEqual(joins[0]["slope_cells"],72)
        log["adjoined_hips"]=joins
        measures=reconstruct(blocks,link,cloud)
        q=dict(buildings=blocks,layout_fit=log,metric_capture=dict(stereo=dict(pairs=[dict(kept=30000)]*2)))
        self.assertEqual(verify_caps(q,measures)[0]["edge"],1)
        joins[0]["gap_m"]+=.2
        with self.assertRaises(ValueError):
            verify_caps(q,measures)

    def test_never_join_gaps_obstacles_manual_or_one_pair(self):
        for case in ("gap","tree","review","single"):
            b,q=self.extended_hip()
            if case=="gap":
                keep=abs(q["xyz"][:,0]-6.5)>.54
                q={k:v[keep] for k,v in q.items()}
            if case=="single":
                q["pairs"][:]=0
            if case=="review":
                b[1]["walls"][1]["opening_evidence"]="reviewed"
            before=copy.deepcopy(b)
            self.assertFalse(rejoin(b,{},dict(assignment={}),q,[box(6.1,-.2,6.6,.2)] if case=="tree" else []))
            self.assertEqual(b,before)

    def test_split_recovery_needs_a_clear_volume_and_two_pairs(self):
        blocks,cloud=self.extended_hip()
        b=blocks[0]
        cam=dict(r_cw=[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],
                 t_cw=[0.,0.,44.],fx=480.,fy=480.,cx=240.,cy=180.)
        quad=np.array(b["footprint_xz"],float)
        quad[[1,2],0]=10.3
        mark=dict(id="whole",polygon=list(silhouette(b,cam,quad).exterior.coords))
        run=lambda tags,barriers:extend_split(b,mark,cam,cloud["xyz"],tags,[b],barriers)
        self.assertIsNone(run(np.zeros_like(cloud["pairs"]),[]))
        self.assertIsNone(run(cloud["pairs"],[box(6.08,-1,7.,1)]))
        row=run(cloud["pairs"],[])
        self.assertEqual(row["edge"],1)
        self.assertGreater(row["after"],row["before"])

    def test_ground_is_not_a_roof_or_landing(self):
        x,d=np.meshgrid(np.arange(.1,9.8,.16),np.arange(.7,3.,.14))
        y=1.26-.055*d
        y[:,4:8]=2.1
        result=local_grade(x.ravel(),y.ravel(),d.ravel(),10.)
        self.assertAlmostEqual(result["grade"],1.26,delta=.05)
        self.assertIsNone(local_grade(x.ravel(),y.ravel()+5.,d.ravel(),10.))

    def test_recover_wall_when_roof_extends_beyond_it(self):
        x,y=np.meshgrid(np.arange(.1,11.9,.11),np.arange(.7,3.7,.1))
        d=-.96+.035*(x-6)
        d[::5,::3]=1.9
        p=wall_plane(x.ravel(),y.ravel(),d.ravel(),12.,4.)
        self.assertAlmostEqual(p["offset"],-.96,delta=.03)
        self.assertAlmostEqual(p["slope"],.035,delta=.005)
        b=house()
        original=copy.deepcopy(b["footprint_xz"])
        self.assertTrue(inset_walls(b,{0:p}))
        self.assertEqual(b["roof_xz"],original)
        self.assertLess(polygon_corner_skew_deg(b["footprint_xz"]),.005)
        self.assertTrue(Polygon(original).covers(Polygon(b["footprint_xz"])))
        self.assertAlmostEqual(p["offset"],0.,delta=.01)

    def test_one_narrow_pole_cannot_define_a_plane(self):
        x,y=np.meshgrid(np.arange(1.,1.4,.01),np.arange(.8,3.5,.02))
        self.assertIsNone(wall_plane(x.ravel(),y.ravel(),np.zeros(y.size),12.,4.))

    def test_no_rewrite_of_reviewed_or_unsafe_width(self):
        b=house()
        b["walls"][0]["opening_evidence"]="reviewed"
        self.assertEqual(inset_walls(b,{0:{}}),{})
        before=copy.deepcopy(b)
        self.assertFalse(safely_resize(b,dict(corners=b["footprint_xz"]),[b],{},[box(-1,-1,1,1)],set()))
        self.assertEqual(before,b)

    def test_symmetric_and_one_sided_hip(self):
        x,z=np.meshgrid(np.linspace(-5.96,5.96,155),np.linspace(-3.95,3.95,118))
        h=4.+2.*np.minimum(1.-abs(z)/4.,(6.-x)/4.)
        xyz=np.stack([x,h,z],axis=-1).reshape(-1,3)
        b=house()
        profile=roof_profile(b,xyz)
        self.assertIsNotNone(profile)
        self.assertEqual(profile["insets_m"],[0.,4.])
        self.assertLess(profile["after_m"],profile["before_m"])
        b["hip_insets_m"]=profile["insets_m"]
        b["height_m"],b["ridge_rise"]=profile["height_m"],profile["ridge_rise"]
        mesh=np.vstack(roof_planes(b))
        # Check an explicit end triangle, not just coincident extrema.
        tris=np.stack([mesh[[0,1,2]],mesh[[0,2,3]],mesh[[4,5,6]],mesh[[4,6,7]],mesh[-3:]])
        verify_roof(b,dict(hip=profile,wall_insets_m={}),tris)
        with self.assertRaises(ValueError):
            verify_roof(b,dict(hip=profile,wall_insets_m={}),tris[:-1])

    def test_do_not_fit_hip_to_gable_or_sparse_cloud(self):
        x,z=np.meshgrid(np.linspace(-5.95,5.95,125),np.linspace(-3.9,3.9,100))
        xyz=np.stack([x,6.-abs(z)*.5,z],axis=-1).reshape(-1,3)
        self.assertIsNone(roof_profile(house(),xyz))
        self.assertIsNone(roof_profile(house(),xyz[:120]))


class OpeningEvidence(unittest.TestCase):
    def test_direct_measurement_masks_the_entire_aperture_and_replays(self):
        p,q=facade_patch(),facade_patch("survey_09",3.)
        b=house()
        w=b["walls"][0]
        w.update(swatch="plaster_grey",apertures=[
            dict(kind="shutter",x=4.,bottom=.10,width=5.5,height=2.6,depth=.15)])
        for view in (p,q):
            view.color[:]=[73,81,104]
            view.gray[:]=82
            view.color[16:70,43:170]=[204,204,204]
        run=lambda:field_estimate(b,0,[p,q],dict(grade=0.))
        result=run()
        self.assertEqual(result["median_rgb"],[73.,81.,104.])
        self.assertLess(result["field_cells"],.64*result["gross_cells"])
        self.assertEqual(result["full_fraction"],round(result["support_cells"]/result["gross_cells"],6))
        q.color[16:70,43:170]=[25,42,21]
        self.assertEqual(run(),result)
        self.assertEqual(len(result["witnesses"]),2)
        out={}
        applied=field_gain(np.full((24,45,3),119.),np.ones((24,45),bool),result,out)
        self.assertEqual(out["registered_paint"],result)
        self.assertGreater(np.max(abs(applied-1.)),.001)
        w["finish_source"]="reviewed"
        self.assertIsNone(run())

    def test_pigment_rejects_duplicated_pixels_occlusion_green_and_disagreement(self):
        b=house()
        b["walls"][0].update(swatch="plaster_grey",apertures=[])
        for case in ("duplicate","edge","tree","occluded","dark","change","same_eye"):
            a,c=facade_patch(),facade_patch("actual",3.)
            for view in (a,c):
                view.color[:]=[70,83,117]
                view.gray[:]=84
            if case=="duplicate":
                c.camera=a.camera
            if case=="edge":
                a.uv[:]=[30.,20.]
            if case=="tree":
                a.color[:]=c.color[:]=[60,140,63]
            if case=="occluded":
                c.blocked[:]=True
            if case=="dark":
                a.gray[:]=28
            if case=="change":
                c.color[:]=[195,209,206]
            if case=="same_eye":
                c.eye=a.eye
            self.assertIsNone(field_estimate(b,0,[a,c],dict(grade=0.)),case)

    def test_fractional_paint_cannot_receive_the_entire_projected_wall(self):
        cam=dict(r_cw=np.eye(3),t_cw=[0.,0.,-10.])
        face=dict(role="wall",wall_role="facade",normal_world=[0.,0.,1.],
                  origin_3d=[0.,0.,2.],u_span_3d=[1.,0.,0.],v_span_3d=[0.,1.,0.],
                  st_poly=[[0,0],[1,0],[1,1],[0,1]],building_id="block",edge_index=0)
        partial=dict(support_cells=95,gross_cells=1000,full_fraction=.095)
        row=dict(index=0,building="block",edge=0,surface="facade",outcome="local",
                 sources={"survey_03":94},registered_paint=partial)
        other=dict(index=1,building="other",edge=0,surface="facade",outcome="base")
        with patch("fidelity.visible_chart_counts",return_value=np.array([400,600])):
            def run():
                return angles(dict(cameras=[cam]),[face,dict(face,building_id="other")],
                              [row,other],[dict(degrees=315.)])
            result=run()
            self.assertEqual(result["views"][0]["local"],.038)
            self.assertEqual(result["views"][0]["supplement"],.038)
            self.assertEqual(result["views"][0]["base"],.962)
            self.assertEqual(result["weak_angles"],[315.])
            partial["full_fraction"]=1.
            with self.assertRaises(ValueError):
                run()

    def test_belt_is_continuous_and_not_a_row_of_windows(self):
        a,b=facade_patch(),facade_patch("survey_01",4.)
        for item in (a,b):
            item.gray[:]=110
            item.gray[54:66]=136
        self.assertIsNone(scan.belt_course([a,a],12.,4.,0.))
        course=scan.belt_course([a,b],12.,4.,0.)
        self.assertEqual(course["depth_source"],"inferred")
        self.assertEqual(len(course["witnesses"]),2)
        self.assertAlmostEqual(course["bottom"],1.75,delta=.065)
        item.blocked[51:69]=True
        self.assertIsNone(scan.belt_course([a,b],12.,4.,0.))
        item.blocked[:]=False
        item.gray[54:66,160:210]=47
        self.assertIsNone(scan.belt_course([a,b],12.,4.,0.))

    def test_bay_depth_requires_real_occlusion_free_returns(self):
        p=facade_patch()
        p.gray[18:70,36:156]=20
        rect=(36,18,156,70)
        check=lambda:scan.score_box(p,rect,.16,12.,4.)
        self.assertIsNone(check())
        p.behind=np.zeros_like(p.gray,float)
        self.assertIsNone(check())
        p.behind[18:70,36:156]=.76
        result=check()
        self.assertEqual(result["recess_m"],.76)
        self.assertAlmostEqual(scan.as_opening(result,12.,4.,.16)["depth"],.76)
        self.assertFalse(scan.agree(result,dict(result,recess_m=1.4)))
        self.assertIsNone(scan.as_opening(dict(result,recess_m=2.1),12.,4.,.16))
        p.uv[:]=0.
        self.assertIsNone(check())

    def test_unseen_camera_identity_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            src=folder/"photo-00.png"
            src.write_bytes(b"a different picture")
            survey=dict(source_sha256="ref",calibration={},views=[dict(role="fit",sha256="first"),
                        dict(role="holdout",sha256="second")])
            row=dict(file=src.name,sha256=sha(src),verification=dict(method="external_pose_only"))
            plan=dict(format="photo3d-reserve/1",source_sha256="ref",fit=["ref","first"],reference={},views=[row])
            validate_plan(plan,folder,survey)
            p=folder/"views.json"
            p.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,"checked feature"):
                reserve_camera(p,survey,dict(source_sha256=sha(src)))
            for changed in (dict(plan,reference={"new":1}),dict(plan,fit=["ref","second"]),
                             dict(plan,views=[dict(row,sha256="second")])):
                with self.assertRaises(ValueError):
                    validate_plan(changed,folder,survey)
            src.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                validate_plan(plan,folder,survey)

    def test_fit_only_loader_never_receives_holdout(self):
        calls=[]
        calibration=dict(role="holdout",provenance="photo",size=[312,122])
        cameras=[dict(cam_key="ref"),dict(cam_key="survey_00",holdout=True)]
        data=dict(views=[calibration])
        layout={"unit":{"planes":{"0":dict(offset=0.,slope=0.,grade=0.,support=.9,cells=45)}}}
        result=scan.observations([house()],layout,cameras,data,{"survey_00":np.ones((122,312))},calls.append)
        self.assertEqual(calls,[])
        self.assertEqual(result,{})

    def test_confirm_and_replay_garage_and_window(self):
        a,b=facade_patch(),facade_patch("survey_02",2.)
        target=house()
        row=scan.install(target,0,[a,b],dict(grade=.16),[])
        self.assertEqual(sorted(g["kind"] for g in row["measured"]),["shutter","window"])
        for g in json.loads(json.dumps(row["measured"])):
            verify_witnesses(g,{a.camera:a,b.camera:b},.16,12.,4.)
            g["witnesses"][0]["pixels"]-=1
            with self.assertRaises(ValueError):
                verify_witnesses(g,{a.camera:a,b.camera:b},.16,12.,4.)
        self.assertEqual(len(target["walls"][0]["sectional_centers"]),1)

    def test_duplicate_image_or_weak_baseline_not_a_second_vote(self):
        p=facade_patch()
        self.assertEqual(scan.consensus([p,p],.16,12.,4.),[])
        q=facade_patch("survey_02",.03)
        self.assertEqual(scan.consensus([p,q],.16,12.,4.),[])
        with self.assertRaises(ValueError):
            bound_camera_pairs([dict(camera="ref")]*2,{"ref":p})

    def test_no_fake_support_from_occlusion_or_wrong_depth(self):
        p,q=facade_patch(),facade_patch("survey_02",1.45)
        p.blocked[:]=True
        self.assertEqual(scan.consensus([p,q],.16,12.,4.),[])
        p.blocked[:]=False
        p.valid[:]=False
        self.assertEqual(scan.consensus([p,q],.16,12.,4.),[])
        p.valid[:]=True
        p.uv[:]=20.
        self.assertEqual(scan.consensus([p,q],.16,12.,4.),[])

    def test_manual_and_party_wall_precedence(self):
        a,b=facade_patch(),facade_patch("survey_02",3.)
        building=house()
        for extra in (dict(role="party_wall"),dict(opening_evidence="reviewed")):
            building["walls"][0]={**house()["walls"][0],**extra}
            snapshot=copy.deepcopy(building)
            self.assertIsNone(scan.install(building,0,[a,b],dict(grade=.16),[]))
            self.assertEqual(building,snapshot)

    def test_divided_lights_use_one_vote_per_camera(self):
        a=dict(kind="window",box=[2.,2.1,.68,1.23],confidence=.8232,
               witnesses=[dict(camera="ref"),dict(camera="other")])
        b=dict(a,box=[2.78,2.14,.65,1.19],confidence=.8035)
        pair=scan.paired_panes(a,b)
        self.assertAlmostEqual(pair["box"][2],1.445,places=3)
        self.assertEqual(pair,scan.paired_panes(*json.loads(json.dumps(pair["panes"]))))
        self.assertIsNone(scan.paired_panes(a,dict(b,witnesses=[dict(camera="ref")])))
        self.assertIsNone(scan.paired_panes(a,dict(b,box=[3.65,2.1,.65,1.2])))

    def test_two_real_frames_support_material_family_not_texture(self):
        a,b=facade_patch(),facade_patch("survey_05",4.)
        for patch in (a,b):
            patch.color[:]=[236,226,212]
            patch.gray[:]=226
        w=dict(stereo_openings=[dict(opening=dict(kind="window",bottom=.8,x=2.,width=1.,height=1.2))])
        h=scan.coating_hint([a,b],w,dict(grade=0.),12.,4.)
        self.assertEqual(h["swatch"],"plaster_warm")
        self.assertEqual(h["evidence"],"finish_family_only")
        b.color[:]=[30,121,70]
        self.assertIsNone(scan.coating_hint([a,b],w,dict(grade=0.),12.,4.))

    def test_partial_upper_row_is_not_a_confirmed_opening(self):
        p=facade_patch()
        p.gray[:]=231
        curtains=[]
        for x in [1.8,4.2,6.6,9.]:
            u=scan.PAD+round(x*scan.PPM)
            p.gray[85:102,u-22:u+22]=80
            curtains.append(dict(kind="window",opening=dict(x=x,width=1.82,height=1.86,bottom=.3)))
        row=scan.upper_strip([p],curtains,12.,4.,.08)
        self.assertEqual(len(row),4)
        self.assertTrue(all(r["height_source"]=="inferred" for r in row))
        self.assertFalse(scan.upper_strip([p],curtains[:2],12.,4.,.08))
        p.blocked[:]=True
        self.assertFalse(scan.upper_strip([p],curtains,12.,4.,.08))

    def test_no_false_high_windows_from_full_width_shadow(self):
        p=facade_patch()
        p.gray[:]=245
        p.gray[87:]=75
        row=[dict(kind="window",opening=dict(x=x,width=1.9,height=2.,bottom=.25))
             for x in (1.5,4.,6.5,9.)]
        self.assertFalse(scan.upper_strip([p],row,12.,4.,.18))

    def test_stair_access_needs_both_a_measured_stair_and_an_equipment_building(self):
        b=house()
        b["height_m"]=5.4
        w=b["walls"][0]
        op=dict(x=1.3,bottom=.64,width=1.47,height=1.20,depth=.145,kind="window")
        w.update(stereo_openings=[dict(opening=op)],apertures=[op],opening_evidence=[])
        b["walls"][1]["partial_openings"]=[{}]*4
        stair=dict(kind="stairs",edge=0,x=6.,top=2.4,width=1.32)
        service_walls(b,[stair])
        self.assertNotIn("service_layout",w)
        service_walls(b,[stair,dict(kind="roof_service",edge=0)])
        self.assertEqual(len(w["service_layout"]["landing_access"]),1)
        self.assertEqual(w["apertures"][1]["bottom"],2.435)

    def test_unseen_plan_excludes_duplicate_test_targets_and_unsafe_paths(self):
        capture=dict(images=[dict(name="source.jpg"),dict(name="hold.jpg")])
        independent_inputs(capture,["third.jpg","fourth.jpg"])
        for names in ([],["source.jpg"],["hold.jpg"],["other.jpg","other.jpg"],["../old.jpg"]):
            with self.assertRaises(ValueError):
                independent_inputs(capture,names)

    def test_diagnostic_scores_unmatched_labels_zero(self):
        poly=box(1.,2.,5.,6.)
        data=[dict(id=f"t{k}",kind="window",polygon=list(poly.exterior.coords))
              for k in range(2)]
        result=compare({"window":{"unit/0/0":poly}},data)
        self.assertEqual(result["kinds"]["window"]["median"],.5)
        self.assertEqual(compare({},data)["kinds"]["window"]["mean"],0.)

    def test_no_painted_or_missing_return_counts_as_a_window(self):
        b=house()
        cam=dict(r_cw=np.diag([1.,-1.,-1.]),t_cw=[0.,2.,20.],fx=200.,fy=200.,cx=240.,cy=180.)
        with self.assertRaises(ValueError):
            visible_openings({"buildings":[b]},{"unit":np.zeros((2,3,3))},cam,[480,360])


class FeatureGeometry(unittest.TestCase):
    def test_visible_ground_disproves_only_procedural_walls(self):
        from courtyard_visibility import remove_occluding_guesses, verify
        x,z=np.meshgrid(np.linspace(-3.3,3.3,100),np.linspace(-1.3,1.3,38))
        cloud=np.stack([x,0.*x,z],axis=-1).reshape(-1,3)
        def camera(k,u):
            return dict(cam_key=k,r_cw=np.diag([1.,-1.,-1.]),t_cw=[u,2.,24.],
                        fx=410.,fy=410.,cx=244.,cy=180.,allow_facade_bake=True,provenance="photo")
        cs=[camera("ref",0.),camera("other",2.)]
        views={k:np.full((360,488),25.,float)for k in ("ref","other")}
        row=dict(a_xz=[-3.,0.],b_xz=[3.,0.],height_m=1.05)
        originals=[dict(row,protected=True),dict(row,measured=True),dict(row,source_box=[1,2,4,5])]
        walls=[row,*originals]
        removed=remove_occluding_guesses(walls,cloud,cs,views)
        self.assertEqual(walls,originals)
        self.assertEqual(verify(walls,removed,cs,views),1)
        self.assertEqual(removed[0]["proof"]["common"],1.)
        for settings in (dict(holdout=True),dict(allow_facade_bake=False),dict(provenance="generated"),
                         dict(cam_key="ref"),dict(t_cw=[0.,2.,24.])):
            changed=[cs[0],dict(cs[1],**settings)]
            self.assertFalse(remove_occluding_guesses([row],cloud,changed,views))
        elevation=np.vstack([cloud,np.column_stack([np.linspace(-3,3,100),np.full(100,.86),np.zeros(100)])])
        self.assertFalse(remove_occluding_guesses([row],elevation,cs,views))
        views["other"][:]=24.
        with self.assertRaises(ValueError):
            verify(walls,removed,cs,views)
        self.assertFalse(remove_occluding_guesses([row],cloud,cs,views))

    def test_leaf_groups_are_deterministic_and_keep_real_open_sightlines(self):
        from twig_layers import twig_pattern
        sparse=twig_pattern([153,116,65],138,detail=.39)
        dense=twig_pattern([80,94,49],140,detail=.94)
        self.assertTrue(np.array_equal(sparse,twig_pattern([153,116,65],138,detail=.39)))
        fraction=lambda im:float((im[:,:,3]>0).mean())
        self.assertTrue(.10<fraction(sparse)<fraction(dense)<.63)
        self.assertEqual(set(np.unique(sparse[:,:,3])),{0,255})
        self.assertTrue(np.all(np.ptp(sparse[sparse[:,:,3]!=0,:3],axis=0)>25))

    def test_occluder_excludes_holdout_and_protected_trees(self):
        angle=np.arange(720)*np.pi/60.
        xyz=np.stack([np.cos(angle)*1.4,4.+np.arange(720)%9*.41,np.sin(angle)*1.4],axis=-1)
        cloud=dict(xyz=xyz,pairs=np.arange(720)%2,rgb=np.tile([92,143,81],(720,1)))
        plant=dict(id="a",xz=[0.,0.],radius_m=2.,height_m=8.,species="broad")
        cameras=[dict(cam_key=k,r_cw=np.diag([1.,-1.,-1.]),t_cw=[float(i),4.,24.],
                      fx=460.,fy=460.,cx=240.,cy=180.,provenance="photo",holdout=i==2)
                 for i,k in enumerate(("ref","another","held"))]
        depths={k:np.full((360,480),z)for k,z in [("ref",24.),("another",28.),("held",24.)]}
        survey=dict(views=[dict(role=role,provenance="photo")for role in ("fit","holdout")])
        locked=dict(plant,protected=True,id="b")
        self.assertEqual(fit_occluders([plant],cloud,cameras,survey,dict(depths,another=None)),[])
        self.assertEqual(fit_occluders([plant,locked],cloud,cameras,survey,depths),["a"])
        self.assertEqual(set(plant["occlusion_profile"]["through"]),{"ref","another"})
        self.assertNotIn("occlusion_profile",locked)

    def test_crown_volumes_are_stable_bounded_and_closed(self):
        from photo3d_geometry import shell_metrics
        for species in ("poplar","broad"):
            plant=dict(radius_m=2.,height_m=8.,xz=[3.,5.],species=species,
                       occlusion_profile=dict(direction_scale=[.55,None,.72]*4,open_fraction=.42))
            core,ends=crown_groups(plant)
            self.assertEqual((core,ends),crown_groups(plant))
            for i,group in enumerate([core,*ends]):
                pts,faces=lobe_vertices(group,i,large=i==0)
                self.assertLessEqual(np.max(np.linalg.norm(np.asarray(pts)[:,::2]-plant["xz"],axis=1)),2.)
                self.assertLessEqual(np.max(np.asarray(pts)[:,1]),8.)
                tris=shell_triangles([("leaf",np.asarray(pts),faces)])["Measured_leaf"]
                broken,flat,volume,_=shell_metrics(tris.reshape(-1,3),np.arange(tris.size//3).reshape(-1,3))
                self.assertEqual((broken,flat),(0,0))
                self.assertGreater(abs(volume),1.e-4)

    def test_ground_cannot_cover_a_real_recess(self):
        from photo3d_geometry import shell_metrics
        rim=np.array([[-2.,-2.],[2.,-2.],[2.,2.],[-2.,2.]])
        row=dict(rim=rim,outer_xz=rim*1.15,floor_xz=rim*.82,area_m2=16.,depth_m=1.1,overlap=.8,
                 photos=["a","b"],evidence=[dict(pair_index=i,samples=60)for i in range(2)])
        spec=dict(detail_evidence=dict(basins=[row]),metric_capture=dict(stereo=dict(pairs=[dict(kept=200)]*2)))
        def shell(levels,capped):
            points=np.array([[x,h,z]for key,h in levels for x,z in row[key]])
            faces=[(0,1,2,3),(15,14,13,12)] if capped else []
            for k in range(3 if capped else 4):
                for j in range(4):
                    a=k*4+j
                    b=k*4+(j+1)%4
                    faces.append((b,a,(a+4)%16,(b+4)%16))
            model=shell_triangles([("shell",points,faces)])["Measured_shell"]
            volume=shell_metrics(model.reshape(-1,3),np.arange(model.size//3).reshape(-1,3))[2]
            return model if volume>0 else model[:,::-1]
        meshes={"Measured_Basin_Lining_0":shell([("outer_xz",-1.21),("outer_xz",.006),
                 ("rim",.006),("floor_xz",-1.1)],True),"Measured_Basin_Coping_0":shell([("outer_xz",.004),
                 ("outer_xz",.089),("rim",.089),("rim",.004)],False),"village_ground":[]}
        self.assertEqual(verify_basins(spec,meshes,{"a","b"})[0]["depth_m"],1.1)
        with self.assertRaisesRegex(ValueError,"independent"):
            verify_basins(spec,meshes,{"a"})
        with self.assertRaisesRegex(ValueError,"Terrain"):
            verify_basins(spec,dict(meshes,village_ground=[np.array([[0,0,0],[0,0,1],[1,0,1]])]),{"a","b"})
        meshes["Measured_Basin_Lining_0"]=meshes["Measured_Basin_Lining_0"][:-1]
        with self.assertRaisesRegex(ValueError,"Open"):
            verify_basins(spec,meshes,{"a","b"})

    def test_missing_late_import_is_caught_when_packaging(self):
        from tools.package_photo3d_skill import check_dependencies
        with self.assertRaisesRegex(ValueError,"roof_fragments"):
            check_dependencies({"scripts/job.py":b"def build():\n    from roof_fragments import rejoin\n"})

    def test_triangle_requires_two_point_clouds(self):
        x,r=np.meshgrid(np.linspace(.0,12.,420),np.linspace(-.1,1.95,50))
        z=np.maximum(.5*r,1.65-.58*abs(x-5.95))
        v=np.tile(np.array([0,1]),x.size//2)
        args=x.ravel(),r.ravel(),z.ravel()
        self.assertEqual(peaks(*args,np.zeros_like(v),12.,.5,2.,[]),[])
        result=peaks(*args,v,12.,.5,2.,[])
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]["rise"],1.65,delta=.10)

    def test_export_checks_actual_solids_and_pair_indices(self):
        b=house()
        features=[dict(kind="annex",setback=1.35,depth=2.27,top=2.9),
                  dict(kind="stairs",depth=5.2,top=2.6,landing=1.35),
                  dict(kind="balcony",depth=1.84,top=2.9),
                  dict(kind="cross_gable",rise=1.44,depth=2.9),
                  dict(kind="roof_service",depth=2.45,top=7.1,units=[dict(x=5.,width=1.8,top=6.7)])]
        parts=[]
        for f in features:
            f.update(edge=0,width=3.45,x=5.25,evidence=[dict(pair_index=i,samples=52) for i in (0,1)])
            parts+=solids(b,f)
        for _,pts,polys in parts:
            self.assertEqual(np.linalg.matrix_rank(pts-pts.mean(axis=0)),3)
            directed=[tuple(sorted((p[i],p[i-1]))) for p in polys for i in range(len(p))]
            self.assertTrue(all(directed.count(e)==2 for e in directed))
        b["stereo_structures"]=features
        spec=dict(buildings=[b],metric_capture=dict(stereo=dict(pairs=[dict(pair=[i,i+1],kept=300) for i in (0,1)])),
                  detail_evidence=dict(structure_fits=[dict(building="unit",edge=0,kind=f["kind"]) for f in features]))
        mesh=shell_triangles(parts)
        self.assertEqual(verify_structures(spec,mesh)["solids"],len(parts))
        with self.assertRaises(ValueError):
            verify_structures(spec,dict(mesh,Measured_Gable=mesh["Measured_Gable"]+.10))
        features[0]["evidence"]=[dict(pair_index=0,samples=70)]
        with self.assertRaises(ValueError):
            verify_structures(spec,mesh)

    def test_protected_tree_never_removed(self):
        q=dict(xz=[0.,0.],height_m=4.,radius_m=1.1,id="tree")
        cloud=dict(xyz=np.tile([0.,3.2,0.],(110,1)),rgb=np.full((110,3),175),pairs=np.arange(110)%2)
        tree=cKDTree(cloud["xyz"][:,::2])
        balcony=dict(kind="balcony",top=3.)
        self.assertIsNotNone(projected_tree_conflict(q,balcony,cloud,tree))
        for protected in (dict(source_box=[1,2,3,4]),dict(measured=True),dict(protected=True)):
            self.assertIsNone(projected_tree_conflict(dict(q,**protected),balcony,cloud,tree))
        cloud["rgb"][:,1]=245
        self.assertIsNone(projected_tree_conflict(q,balcony,cloud,tree))

    def test_protected_shrub_conflict_fails_without_mutation(self):
        b=house()
        b["stereo_structures"]=[dict(kind="stairs",edge=0,x=6.,width=2.,depth=3.)]
        shrubs=[dict(xz=[0.,5.],radius_m=.5,protected=True)]
        with self.assertRaises(ValueError):
            protect_site([b],[],shrubs)
        self.assertEqual(len(shrubs),1)
