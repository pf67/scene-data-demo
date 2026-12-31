"""Measured end joins, occlusion, surface relief and optical response. No render device."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"skills/photo-to-realistic-3d/scripts"),str(ROOT/"tools/blender_village"),
              str(ROOT/"tools/blender_bridge")]
from test_photo3d_revisits import block, photo
from end_returns import depth_support, propose, restore, verify
from end_aprons import continuous, grade_curve
from facade_geometry import wall_openings
from garden_litter import positions
from glass_samples import register
from lawn_finish import Garden, apply
from occluded_heads import register as heads
from pane_finish import generate, variation
from siding_rhythm import measure
from site_grades import end_points
from structure_solids import components, solids


def pair():
    b=block(length=11.,height=5.13)
    q=block("receiver",11.4,height=5.84)
    for item,front,back in ((b,0.,-5.40),(q,-8.95,-30.)):
        pts=item["footprint_xz"]
        for j,p in enumerate(pts):
            p[1]=front if j<2 else back
        item.update(stories=2,ridge_axis=1,points_3d=[[x,item["height_m"],z]for x,z in pts],
                    height_source="stereo")
        for w in item["walls"]:
            w.pop("apertures")
    b.update(ridge_rise=1.39)
    q.update(ridge_rise=3.32)
    plane=dict(grade=1.04,cells=90,offset=.08,slope=.0,lateral_m=9.,vertical_m=2.55,support=.58)
    rng=np.random.default_rng(17)
    x=rng.uniform(.03,10.97,55000)
    d=rng.uniform(.1,9.,len(x))
    t=1.-abs(2*x/11.-1.)
    y=4.32+3.12*np.minimum(d/5.5,t)+np.clip((d-6.71)/2.24,0,1)*1.1+rng.normal(0,.045,len(x))
    roof=np.column_stack((x,y,-d))
    wall=np.column_stack((rng.uniform(.24,10.75,4400),rng.uniform(1.5,4.18,4400),
                          rng.normal(.08,.04,4400)))
    pts=np.vstack((roof,wall))
    return b,q,plane,(pts,rng.integers(0,4,len(pts)))


def check_solids(test,parts):
    for mat,v,faces in parts:
        test.assertTrue(np.isfinite(v).all(),mat)
        edges=Counter()
        for face in faces:
            a,p,c=v[list(face)[:3]]
            test.assertGreater(np.linalg.norm(np.cross(p-a,c-a)),1e-8,mat)
            edges.update(tuple(sorted(e))for e in zip(face,face[1:]+face[:1]))
        test.assertEqual(set(edges.values()),{2},mat)


class WingTests(unittest.TestCase):
    def test_restore_continuous_lower_hip_without_collapsing_neighbour(self):
        b,q,plane,cloud=pair()
        proposal=propose(b,0,q,plane,cloud,[b,q],[])
        self.assertIsNotNone(proposal)
        rec,profile=proposal
        self.assertEqual(rec["old_stories"],2)
        self.assertGreater(profile["test_cells"],40)
        self.assertAlmostEqual(profile["height_m"],4.32,delta=.08)
        self.assertEqual(profile["insets_m"][1],0.)
        self.assertGreater(profile["insets_m"][0],4.5)
        self.assertLess(profile["after_m"],.45*profile["before_m"])
        pieces=solids(dict(b,footprint_xz=rec["corners"]),rec)
        self.assertEqual(sum(k=="Layered" for k,p,f in pieces),24)
        check_solids(self,pieces)
        self.assertIsNone(depth_support(dict(b,end_transition=rec,hip_insets_m=profile["insets_m"]),
                                             plane,[],{}))

    def test_no_vote_from_one_pair_walls_or_unrelated_ends(self):
        b,q,plane,(pts,ids)=pair()
        self.assertIsNone(propose(b,0,q,plane,(pts,np.zeros_like(ids)),[b,q],[]))
        self.assertIsNone(propose(b,0,q,plane,(pts[:55000],ids[:55000]),[b,q],[]))
        self.assertIsNone(propose(b,0,q,dict(plane,grade=None),(pts,ids),[b,q],[]))
        q["walls"][0].update(opening_evidence="reviewed")
        self.assertIsNone(propose(b,0,q,plane,(pts,ids),[b,q],[]))

    def test_no_new_profile_without_fit_maps_or_over_explicit_geometry(self):
        b,q,plane,(pts,ids)=pair()
        layout={"test":dict(planes={"0":plane}),"receiver":dict(planes={},paired={"test_cells":83})}
        before=deepcopy([b,q])
        for links in ({},{"test":{"stories":2}}):
            out=restore([b,q],links,layout,dict(xyz=pts,pairs=ids),[],[],{})
            self.assertEqual(out,[])
            self.assertEqual([b,q],before)
        with self.assertRaises(ValueError):
            verify([dict(b,return_edge=2),q],layout,[],[],[],{})

    def test_gate_exclusion_and_grade_do_not_move_reviewed_frames(self):
        b=block(height=4.38)
        for w in b["walls"]:
            w.pop("apertures")
            w["length_m"]=10.
        b.update(end_transition=dict(edge=0,grade=.85),return_edge=2)
        self.assertFalse(wall_openings(b,0,10.,4.38))
        self.assertFalse(wall_openings(b,2,10.,4.38))
        self.assertTrue(all(op.bottom>1.8 for op in wall_openings(b,1,7.,4.38) if op.kind=="window"))
        b["walls"][0].update(apertures=[dict(kind="window",bottom=1.4,x=5.,width=1.6,height=1.,depth=.15)])
        self.assertEqual(wall_openings(b,0,10.,4.38)[0].bottom,1.4)


def twin():
    b=block()
    op=dict(kind="window",x=7.5,bottom=2.,width=1.,height=1.,depth=.15)
    b["walls"][0].update(apertures=[op],stereo_openings=[dict(opening=op,panes=[{},{}])],
        opening_evidence=[dict(evidence="stereo_frame",x=7.5)],field_paint=dict(median_rgb=[190,190,190]))
    patches=[]
    for i in range(5):
        p=photo(i)
        gray=np.full_like(p.gray,140)
        for center in (72,192):
            gray[60:84,center-12:center+13]=38
            for x in (center-12,center,center+12):
                gray[60:84,x-1:x+2]=171
        gray[58:72,51:93]=19
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        patches.append(replace(p,camera=("survey_" if i<2 else "revisit_")+str(i),gray=gray,color=rgb))
    return b,patches


class PartialHeadTests(unittest.TestCase):
    def test_head_is_not_a_second_full_measurement(self):
        b,patches=twin()
        row=heads([b],{("test",0):patches})
        self.assertEqual(len(row),1)
        self.assertAlmostEqual(row[0]["opening"]["x"],2.5,delta=.05)
        self.assertIn("sill",row[0]["inferred"])
        self.assertEqual(len(b["walls"][0]["stereo_openings"]),1)
        self.assertEqual(row,heads([b],{("test",0):patches},verify=True))
        b["walls"][0]["apertures"].pop()
        with self.assertRaises(ValueError):
            heads([b],{("test",0):patches},verify=True)

    def test_mixed_views_and_resolved_mullions_required(self):
        b,ps=twin()
        for bad in (ps[1:],ps[:3]+[ps[2]], [replace(p,eye=ps[0].eye) for p in ps]):
            self.assertFalse(heads([b],{("test",0):bad}))
        for p in ps:
            p.gray[:,70:75]=38
        self.assertFalse(heads([b],{("test",0):ps}))

    def test_no_propagation_onto_manually_reviewed_wall(self):
        b,ps=twin()
        b["walls"][0]["opening_evidence"]="reviewed"
        self.assertFalse(heads([b],{("test",0):ps}))


class MaterialTests(unittest.TestCase):
    def test_physical_joint_pitch_and_aperture_exclusion(self):
        b=block()
        b["walls"][0].update(field_paint={"median_rgb":[201.,201.,201.]},
            apertures=[dict(kind="window",x=5.,bottom=1.5,width=2.,height=1.6,depth=.12)])
        items=[photo(j) for j in range(4)]
        for p in items:
            tone=208.-8.*np.cos((np.arange(264)-12)*2.*np.pi/(.21*24))
            p.gray[:]=tone.astype(np.uint8)
            p.color[:]=p.gray[:,:,None]
        rec=measure(b,0,dict(grade=.2),items)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["axis"],"vertical")
        self.assertAlmostEqual(rec["pitch_m"],.21,delta=.005)
        parts=solids(b,rec)
        check_solids(self,parts)
        for _,v,faces in parts:
            if 4.<v[:,0].mean()<6.:
                self.assertTrue(v[:,1].max()<=1.5 or v[:,1].min()>=3.1)
        self.assertIsNone(measure(b,0,dict(grade=.2),items[:2]))
        self.assertIsNone(measure(b,0,dict(grade=.2),[replace(p,camera="same") for p in items]))

    def test_plain_or_unresolved_finish_has_no_repeat(self):
        b=block()
        b["walls"][0]["field_paint"]={"median_rgb":[201,201,201]}
        ps=[photo(j) for j in range(4)]
        self.assertIsNone(measure(b,0,{},ps))
        for p in ps:
            p.uv[:]*=.16
            p.gray[:,::4]=165
        self.assertIsNone(measure(b,0,{},ps))

    def test_continuous_siding_uses_height_and_revisit_evidence(self):
        b=block()
        b["walls"][0]["length_m"]=10.
        b["walls"][1]["sectional_centers"]=[2.,8.]
        ps=[photo(i) for i in range(5)]
        for i,p in enumerate(ps):
            p.camera=("survey_" if i<2 else "revisit_")+str(i)
            p.gray[:]=140
            p.gray[:58]=97
            p.gray[:58,::2]=106
        plane=dict(cells=72,support=.75,grade=.80)
        a=continuous(b,0,ps,plane)
        self.assertIsNotNone(a)
        self.assertAlmostEqual(a["top"],1.9,delta=.19)
        check_solids(self,solids(b,a))
        self.assertIsNone(continuous(b,0,ps[1:],plane))
        for p in ps:
            p.gray[62:88,70:96]=38
        self.assertIsNone(continuous(b,0,ps,plane))

    def test_reflection_variation_needs_a_shared_slope(self):
        b,ps=twin()
        op=b["walls"][0]["apertures"][0]
        for p in ps:
            p.gray[:]=120
            p.gray[72:86]=134
        group=dict(opening=op,columns=1,pane_tones=[dict(witnesses=[dict(camera=p.camera)for p in ps])])
        observations={p.camera:p for p in ps}
        self.assertIn("vertical",variation(group,0,observations))
        for p in ps[:3]:
            p.gray[72:86]=106
        self.assertNotIn("vertical",variation(group,0,observations))

    def test_apparent_colour_atlas_and_integrity(self):
        b=block()
        op=dict(kind="window",x=4.,bottom=1.,width=2.25,height=1.4,depth=.145)
        b["walls"][0].update(field_paint={"median_rgb":[212,211,209]},apertures=[op],
            stereo_openings=[dict(opening=op,divisions=3)])
        fields={("test",0):[photo(k,(70,77,95)) for k in range(3)]}
        register([b],fields)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            answer=generate(folder,[b],fields,{})
            self.assertEqual(len(answer["rows"]),3)
            self.assertEqual(answer["grid"],2)
            self.assertEqual(generate(folder,[b],fields,{},verify=True),answer)
            feature=next(q for q in components(b) if q["kind"]=="sampled_glass")
            self.assertEqual(sum(mat=="Tint" for mat,_,_ in solids(b,feature)),3)
            (folder/"swatches/lights_rough.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                generate(folder,[b],fields,{},verify=True)


class GardenTests(unittest.TestCase):
    def test_grade_support_and_outer_boundary(self):
        b=block()
        b["walls"][0]["length_m"]=10.
        xx,dd=np.meshgrid(np.linspace(.25,9.75,45),np.linspace(.3,6.95,83))
        records=[dict(cam=f"revisit_{k}",eye=np.array([k*1.8,5.,10.]),
                      x=xx.ravel(),d=dd.ravel(),y=1.19-.099*dd.ravel()) for k in range(3)]
        slope=grade_curve(records,10.,1.19)
        self.assertIsNotNone(slope)
        self.assertIsNone(grade_curve(records[:2],10.,1.19))
        b["end_apron"]=dict(edge=0,**slope)
        points=np.array(end_points(b)).reshape(36,-1,3)
        self.assertAlmostEqual(points[:,:,1].max(),1.19,places=2)
        self.assertTrue(np.allclose(points[[0,-1],:,1],-.02))
        self.assertTrue(np.allclose(points[:,[0,-1],1],-.02))

    def test_ground_cells_have_multiple_source_heights(self):
        g=Garden([block()])
        self.assertIsNone(g.finish())
        for j in range(3):
            tag=f"cam-{j}"
            g.eyes[tag]=np.array([j*1.38,4.,10.])
            cells=np.arange(25)
            ids=(cells//5+2)*g.keep.shape[1]+cells%5
            g.rows.append((tag,ids,np.ones(25),np.tile([126.,99.,54.],(25,1)),
                           np.full(25,.44),np.full(25,13.)))
        info=g.finish()
        self.assertEqual(len(info["cells"]),25)
        self.assertEqual(len(info["cells"][0][-1]),3)
        self.assertEqual(list(positions(info)),list(positions(info)))
        self.assertTrue(list(positions(info)))
        ground=np.full((128,128,3),112,np.uint8)
        ground[:64]=np.array([114,118,63])
        old=ground.copy()
        x,z=info["base"]
        apply(ground,np.full(ground.shape[:2],230,np.uint8),[x,x+10,z,z+10],info)
        self.assertTrue(np.any(old!=ground))
        self.assertTrue(np.array_equal(old[64:],ground[64:]))
        g.rows[-1][2][:]+=1.5
        self.assertIsNone(g.finish())

    def test_ground_rejects_holdout_and_repeated_camera(self):
        g=Garden([block()])
        g.visit(dict(holdout=True),None,None)
        self.assertEqual(g.eyes,{})
        g.eyes["survey_01"]=np.zeros(3)
        g.visit(dict(cam_key="survey_01"),None,np.ones((28,16)))
        self.assertFalse(g.rows)


class ForegroundAndLightTests(unittest.TestCase):
    def test_glass_response_respects_relative_brightness(self):
        from pane_finish import display_level
        for luma in [73,118,179,235]:
            values=[display_level([luma]*3,v)for v in np.linspace(.12,.98,129)]
            self.assertGreater(min(np.diff(values)),0.)
            self.assertTrue(.08<min(values)<max(values)<1.)
        self.assertGreater(display_level([82]*3,.65),display_level([232]*3,.65))

    @staticmethod
    def observations():
        rng=np.random.default_rng(12)
        rec=[]
        for j in range(6):
            key=("survey_" if j<2 else "revisit_")+str(j)
            n=3300
            m=6500
            wall_x=rng.uniform(.2,9.8,m)
            wall_y=rng.uniform(1.24,3.89,m)
            az=rng.uniform(0.,np.pi*2,n)
            rad=np.sqrt(rng.random(n))
            x0=2.5+.85*np.cos(az)*rad
            y0=2.43+.89*np.sin(az)*rad
            d=.97+.74*np.sqrt(1.-rad**2)+rng.normal(0.,.04,n)
            rgb=np.vstack((rng.normal(30.,4.,(n,3)),np.full((m,3),148.)))
            rec.append(dict(cam=key,eye=np.array([j*2.,10.,12.]),
                            rgb=rgb,x=np.r_[x0,wall_x],y=np.r_[y0,wall_y],d=np.r_[d,rng.normal(.16,.06,m)]))
        return rec

    def test_occluder_has_real_extent_and_requires_depth(self):
        from screening import detect
        b,ps=twin()
        heads([b],{("test",0):ps})
        b["end_apron"]=dict(edge=0)
        plane={"grade":1.02,"offset":.16}
        rr=self.observations()
        plants=detect(b,0,rr,plane)
        self.assertEqual(len(plants),1)
        self.assertGreater(len(plants[0]["observations"]),4)
        pieces=solids(b,plants[0])
        self.assertGreater(len(pieces),150)
        self.assertTrue(np.isfinite(np.vstack([p for _,p,_ in pieces])).all())
        check_solids(self,pieces[:36])
        self.assertEqual(detect(b,0,rr[:4],plane),[])
        for r in rr:
            r["d"][:]=.16
        self.assertFalse(detect(b,0,rr,plane))

    def test_no_obstruction_added_across_access(self):
        from screening import detect
        b,ps=twin()
        heads([b],{("test",0):ps})
        b["end_apron"]=dict(edge=0)
        b["walls"][0]["apertures"].append(dict(kind="door",x=2.75,width=1.2))
        self.assertEqual(detect(b,0,self.observations(),dict(grade=1.02,offset=.16)),[])


if __name__=="__main__":
    unittest.main()
