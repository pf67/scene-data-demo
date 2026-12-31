"""Independent geometry, masking and tone regressions for stepped building wings."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/photo-to-realistic-3d/scripts"),
                str(ROOT / "tools/blender_village"), str(ROOT / "tools/blender_bridge")]

from test_photo3d_revisits import block, photo
from facade_geometry import Opening
from finish_fragments import sample, fragments
from glass_samples import register, tone
from rail_finish import measure as rail_measure, swatches
from roof_junctions import joint
from site_grades import yard_points
from stepped_shell import check, geometry, keep_opening, wall_profile
from structure_solids import solids
from wing_steps import roof_fit, wing_points
from yard_cover import consensus, observations
from yard_profiles import above_ground, yard_profile


def shell(sign=-1,edge=0):
    b = block(length=28.,height=5.)
    b["footprint_xz"] = [[0.,0.],[28.,0.],[28.,-11.],[0.,-11.]]
    b["roof_xz"] = [[-.7,.5],[28.7,.5],[28.7,-11.5],[-.7,-11.5]]
    b["points_3d"] = [[x,5.,z] for x,z in b["footprint_xz"]]
    for k in ("footprint_xz","roof_xz","points_3d"):
        b[k] = np.roll(b[k],edge,axis=0).tolist()
    b.update(stories=2, ridge_rise=3.6, ridge_axis=edge%2, height_source="stereo",
             revisit_structures=[dict(kind="lower_landing",edge=edge,
                 roof_fit=dict(edge=edge,sign=sign,low_m=3.55,break_m=7.63,hip_m=5.81))])
    return b


def roof_observations():
    rng=np.random.default_rng(202)
    result=[]
    for k,label in enumerate(("survey_04","survey_10","revisit_05","revisit_06")):
        x=rng.uniform(-.62,11.,17000)
        inward=rng.uniform(.05,11.8,len(x))
        depth=.5-inward
        y=np.where(x<7.68,3.55+.60*np.minimum(x+.70,np.minimum(inward,12.-inward)),
                   5.+.60*np.minimum(inward,12.-inward))
        result.append(dict(x=x,d=depth,y=y+rng.normal(0.,.043,len(y)),cam=label,
                           eye=np.array([k*7.,6.,12.])))
    return result


def surface_rows(rgb=(94,108,62)):
    rng=np.random.default_rng(404)
    out=[]
    for k,label in enumerate(("survey_06","survey_07","revisit_00","revisit_01")):
        x=rng.uniform(0,18.,26000)
        d=rng.uniform(2.,7.9,len(x))
        y=.94+.003*x+rng.normal(0,.034,len(x))
        out.append(dict(x=x,y=y,d=d,rgb=np.tile(rgb,(len(x),1)),cam=label,eye=np.array([k*3.,8.,10.])))
    return out


def border():
    return dict(kind="ground_border",edge=0,step=.55,first=.275,
                slope=.003,base=.94,distances=[2.93]*20,use_terrace_grade=False,
                samples=[dict(column=k,witnesses=[dict(grade=.94+.003*k*.55)]) for k in range(20)])


class StepGeometry(unittest.TestCase):
    def test_step_all_rotations_and_mirrors(self):
        for i in range(4):
            for sign in (-1,1):
                with self.subTest(i=i,sign=sign):
                    b=shell(sign,i)
                    geo=geometry(b)
                    self.assertEqual(len(wall_profile(b,i,geo)),6)
                    verts=lambda pts:[tuple(np.round(p,5))for p in pts]
                    bottom=np.array(b["points_3d"])
                    bottom[:,1]=0.
                    polys=[bottom]+[p for _,_,p in geo["surfaces"]]
                    for j,upper in geo["walls"].items():
                        polys.append(np.vstack([bottom[j],bottom[(j+1)%4],upper[::-1]]))
                    counts=Counter()
                    for face in polys:
                        v=verts(face)
                        for p,q in zip(v,v[1:]+v[:1]):
                            self.assertNotEqual(p,q)
                            counts[tuple(sorted([p,q]))]+=1
                    self.assertEqual(set(counts.values()),{2})
                    self.assertEqual(len({p for pair in counts for p in pair})-len(counts)+len(polys),2)
                    near=Opening("window",2.4 if sign<0 else 25.6,3.1,1.2,1.,.15)
                    self.assertFalse(keep_opening(b,i,near,geo))
                    self.assertTrue(keep_opening(b,i,replace(near,x=14.),geo))

    def test_every_split_surface_is_verified(self):
        geo=geometry(shell())
        raw=np.array([[r[0],r[k],r[k+1]]for _,_,r in geo["surfaces"]for k in range(1,len(r)-1)])
        check(geo,raw)
        with self.assertRaises(ValueError):
            check(geo,raw[:-1])
        with self.assertRaises(ValueError):
            check(geo,np.vstack([raw,raw[[0]]]))
        b=shell()
        b["revisit_structures"][0]["roof_fit"]["hip_m"]=9.
        with self.assertRaises(ValueError):
            geometry(b)

    def test_height_step_requires_an_independent_arc(self):
        b=shell()
        records=roof_observations()
        result=roof_fit(b,0,-1,7.95,records)
        self.assertAlmostEqual(result["low_m"],3.55,delta=.07)
        self.assertAlmostEqual(result["break_m"],7.68,delta=.19)
        self.assertAlmostEqual(result["hip_m"],6.,delta=.25)
        self.assertIsNone(roof_fit(b,0,-1,7.95,records[:2]))
        for r in records:
            r["y"][:]=5.+.6*(.5-r["d"])
        self.assertIsNone(roof_fit(b,0,-1,7.95,records))

    def test_no_held_out_or_synthetic_camera(self):
        for c in ({"holdout":True},{"provenance":"synthetic"}):
            self.assertIsNone(wing_points(c,None,None,0,-1,8.))

    def test_joint_must_follow_high_roof(self):
        low=block("low",height=3.6)
        high=block("tall",height=5.)
        low["walls"][1]["role"]=high["walls"][3]["role"]="party_wall"
        high["footprint_xz"]=(np.array(high["footprint_xz"])+[10.63,0]).tolist()
        screen=dict(kind="party_screen",edge=0,direction=1,corner=10.,neighbor="tall")
        d,x=np.meshgrid(np.linspace(.45,2.46,42),np.linspace(.06,.59,16))
        views=[dict(cam=c["cam"],eye=c["eye"],d=-d.ravel(),x=-x.ravel(),
                    y=5.+d.ravel()*1.9/3.5)for c in surface_rows()]
        row=joint(low,screen,[low,high],views)
        self.assertEqual(len(row["witnesses"]),4)
        self.assertIsNone(joint(low,screen,[low,high],views[:3]))
        for c in views:
            c["y"]-=1.4
        self.assertIsNone(joint(low,screen,[low,high],views))


class YardProfile(unittest.TestCase):
    def test_ground_extends_beyond_gravel(self):
        records=surface_rows()
        line=border()
        p=yard_profile(records,line,18.)
        self.assertGreater(len(p["near"])*p["step"],len(line["distances"])*line["step"]+5.)
        self.assertIsNone(yard_profile(records[:1],line,18.))
        line["profile"]=p
        pts=np.array(yard_points(block(length=18.),line))
        k=(abs(pts[:,0]-15.)<1.)&(abs(pts[:,2]-2.)<.55)
        self.assertGreater(k.sum(),3)
        self.assertGreater(pts[k,1].min(),.84)
        self.assertLess(np.ptp(pts[k,1]),.09)
        self.assertTrue(np.allclose(pts[pts[:,0]==pts[:,0].min(),1],-.02))

    def test_no_measured_jamb_is_moved(self):
        line=border()
        line["profile"]=yard_profile(surface_rows(),line,18.)
        a=dict(x=4.,bottom=.86,width=1.40,height=1.29,depth=.145,kind="window")
        w=dict(stereo_openings=[dict(opening=a)])
        old=[a,dict(a,x=12.)]
        new=above_ground(w,old,line)
        self.assertEqual(new[0],old[0])
        self.assertGreater(new[1]["bottom"],1.23)
        self.assertEqual(old[1]["bottom"],.86)

    def test_colours_exclude_gray_paving_and_isolated_looks(self):
        views=surface_rows()
        estimates=yard_profile(views,border(),18.)
        eyes={r["cam"]:r["eye"] for r in views}
        def colors(rows):
            measurements=[q for r in rows for q in observations(r,18.,.94)]
            return consensus(eyes,measurements,estimates)
        self.assertGreater(len(colors(views)["cells"]),80)
        self.assertIsNone(colors(views[:2]))
        self.assertIsNone(colors(surface_rows((105,110,114))))


class SecondaryMaterials(unittest.TestCase):
    def test_hints_are_not_full_wall_support(self):
        b=block()
        b["height_source"]="stereo"
        ps=[photo(k,(78,85,109))for k in range(3)]
        self.assertIsNone(sample(b,0,{},ps[:2]))
        self.assertIsNone(sample(b,0,{},[ps[0],ps[0],ps[2]]))
        row=sample(b,0,{},ps)
        self.assertEqual(row["evidence"],"small_neutral_fragment_only")
        fields={("test",0):ps}
        stored=fragments([b],{},fields)
        self.assertEqual(fragments([b],{},fields,verify=True),stored)
        self.assertNotIn("field_paint",b["walls"][0])
        ps[2].blocked[:]=True
        with self.assertRaises(ValueError):
            fragments([b],{},fields,verify=True)

    def test_glass_rejects_single_view_highlights(self):
        rows=[dict(camera=str(k),eye=np.array([2.*k,0.,0.]),color=np.array([level]*3,dtype=float),
                   relative=np.ones(3)*level/200.,ratio=level/200.,distinct=54)
              for k,level in enumerate([74,75,201])]
        self.assertIsNone(tone(rows[:1]))
        self.assertIsNone(tone(rows[1:]))
        obs=tone(rows)
        self.assertEqual(obs["material"],"Deep")
        self.assertEqual(len(obs["witnesses"]),2)

    def test_pane_link_and_replay(self):
        b=block()
        op=dict(kind="window",x=4.,bottom=1.,width=2.25,height=1.4,depth=.145)
        b["walls"][0].update(field_paint={"median_rgb":[212,211,209]},apertures=[op],
            stereo_openings=[dict(opening=op,divisions=3)])
        ps=[photo(k,(70,77,95)) for k in range(3)]
        fields={("test",0):ps}
        ledger=register([b],fields)
        self.assertEqual(ledger[0]["panes"],3)
        self.assertEqual(ledger,register([b],fields,verify=True))
        g=b["walls"][0]["measured_lights"][0]
        parts=solids(b,dict(kind="sampled_glass",edge=0,frame=g))
        self.assertEqual(sum(k=="Rubber"for k,p,f in parts),12)
        self.assertTrue(all(np.ptp(p,axis=0).min()>.001 for k,p,f in parts))
        g["pane_tones"][0]["median_rgb"]=[0,0,0]
        with self.assertRaises(ValueError):
            register([b],fields,verify=True)

    def test_timber_corroboration_and_replay(self):
        b=block()
        f=dict(x=6.,width=3.4,depth=2.42,top=2.8,kind="balcony")
        records=surface_rows()
        for r in records:
            r["x"]=np.linspace(4.5,7.5,110)
            r["d"]=np.full(110,2.33)
            r["y"]=np.full(110,2.71)
            r["rgb"]=np.tile([190,172,161],(110,1))
        self.assertIsNone(rail_measure(b,0,f,records[:2]))
        row=rail_measure(b,0,f,records)
        self.assertEqual(len(row["observations"]),4)
        with tempfile.TemporaryDirectory()as tmp:
            base=Path(tmp)
            expected=swatches(base,[row])
            self.assertEqual(swatches(base,[row],verify=True),expected)
            (base/"swatches/grain_normal.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                swatches(base,[row],verify=True)
        for r in records:
            r["rgb"][:]=[48,108,35]
        self.assertIsNone(rail_measure(b,0,f,records))


if __name__=="__main__":
    unittest.main()
