"""Synthetic checks for second-pass openings. No measured house identifiers or camera answers."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from copy import deepcopy

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"skills/photo-to-realistic-3d/scripts"),str(ROOT/"tools/blender_village")]
from test_photo3d_revisits import block,photo
from facade_scan import PAD,PPM
from revisit_frames import resolve,candidates,refine,upright_divisions,transoms
from structure_solids import solids


def candidate(x, names=("revisit_00","revisit_01","revisit_02"), typ="window", frame=None):
    return dict(kind=typ,box=frame or [x,3.12,2.0,1.53],confidence=.85,
                witnesses=[dict(camera=m,rgb=[71,74,80]) for m in names])


def sample():
    b=block(height=5.3)
    b["stories"]=2
    fixed=dict(kind="window",x=2.,bottom=.82,width=1.33,height=1.56,depth=.145)
    inferred=dict(kind="window",x=5.,bottom=3.18,width=1.8,height=.81,depth=.145)
    b["walls"][0].update(stereo_openings=[dict(opening=fixed)],partial_openings=[dict(opening=inferred)],
        apertures=[fixed,inferred],service_layout={"landing_access":[]},
        opening_evidence=[dict(kind="window",x=2.,evidence="stereo_frame"),
                          dict(kind="window",x=5.,evidence="partial_sill")])
    return b


class SupplementalFrames(unittest.TestCase):
    def test_insufficient_or_duplicate_sources(self):
        for names in (("revisit_01","revisit_01","revisit_02"),("revisit_01","revisit_02"),
                      ("ref","survey_00","revisit_02")):
            self.assertEqual(candidates([candidate(5.,names)],10.,5.3,.05),[])

    def test_only_promote_matching_sills(self):
        b=sample()
        w=b["walls"][0]
        def accept(rows):
            return resolve(b,0,w["apertures"],w["partial_openings"],rows,.08)
        self.assertFalse(accept([candidate(5.47)]))
        self.assertFalse(accept([candidate(5.,frame=[5.,3.12,1.18,1.54])]))
        self.assertFalse(accept([candidate(5.,frame=[5.,2.39,2.,1.43])]))
        result=accept([candidate(5.),candidate(7.4)])
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]["retired"],[w["apertures"][1]])
        self.assertEqual(result[1]["retired"],[])
        self.assertNotEqual(result[0]["opening"],w["apertures"][1])
        with patch("revisit_frames.consensus",return_value=[candidate(5.)]):
            layout={"test":{"planes":{"0":dict(grade=.08,cells=34,support=.65)}}}
            frames={("test",0):[photo(i)for i in range(3)]}
            before=deepcopy(w["apertures"])
            self.assertEqual(len(refine([b],layout,frames)),1)
            self.assertIn(before[0],w["apertures"])
            self.assertNotIn(before[1],w["apertures"])
            self.assertFalse(any(r["evidence"]=="partial_sill"for r in w["opening_evidence"]))
            w["revisit_openings"][0]["opening"]["width"]=.99
            with self.assertRaises(ValueError):
                refine([b],layout,frames,verify=True)

    def test_door_needs_corresponding_frame(self):
        doorway=candidate(8.,names=("revisit_01","revisit_02"),typ="door",frame=[8.,.4,.82,1.98])
        pane=candidate(8.,frame=[8.,.48,.83,1.20])
        self.assertFalse(candidates([doorway],10.,5.3,.14))
        self.assertEqual(candidates([doorway,pane],10.,5.3,.14)[0]["opening"]["kind"],"door")
        b=sample()
        self.assertFalse(resolve(b,0,[],[],[doorway,pane],.32))
        b["walls"][0]["service_layout"]=None
        self.assertFalse(resolve(b,0,[],[],[doorway,pane],.14))

    def test_divisions_supported_in_multiple_views_form_separate_solids(self):
        op=dict(kind="window",x=4.5,bottom=1.5,height=1.5,width=3.,depth=.145)
        pp=[photo(i,color=(42,48,55))for i in range(3)]
        for p in pp:
            for x in (4.,5.):
                col=PAD+round(x*PPM)
                p.gray[:,col-1:col+2]=194
            p.gray[PAD+round(2.15*PPM),:]=180
        self.assertIsNone(upright_divisions(op,pp[:1]))
        uprights=upright_divisions(op,pp)
        self.assertEqual(uprights["panes"],3)
        bars=transoms(op,pp)
        self.assertEqual(len(bars),1)
        row=dict(kind="revisit_frame",edge=0,frame=dict(opening=op,uprights=uprights,transoms=bars,
                                                        glazing_class="Loft"))
        pieces=solids(block(),row)
        panes=[verts for material,verts,_ in pieces if material=="Loft"]
        self.assertEqual(len(panes),6)
        self.assertTrue(all(np.ptp(v[:,2])>.04 for v in panes))


if __name__=="__main__":
    unittest.main()
