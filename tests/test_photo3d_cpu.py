"""The CPU flag must control previews, comparisons, denoising and inspection."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"skills/photo-to-realistic-3d/scripts"),str(ROOT/"tools/blender_village")]
from cpu_run import wrapped_args
from fidelity import check_cpu_passes
from matched_views import camera_keys, sources
from render_policy import configure_cpu, cpu_only, require_cpu
from stages import environment, save
from photo3d_geometry import sha
from fit_sun import sky_loss, preferred_sky


def scene():
    return SimpleNamespace(render=SimpleNamespace(compositor_device="GPU",threads=0),
                           cycles=SimpleNamespace(denoising_use_gpu=True,preview_denoising_use_gpu=True))


class CPUContract(unittest.TestCase):
    def test_sky_rejects_flattened_shadows_and_unstable_colour(self):
        import numpy as np
        scene_rgb=np.random.default_rng(34).uniform(30,190,(44,54,3))
        original=sky_loss(scene_rgb*.78,scene_rgb)
        good=sky_loss(scene_rgb*.92,scene_rgb)
        self.assertLess(good["loss"],original["loss"])
        base=dict(correlation=.58,mae=32.,color=original)
        trial=dict(correlation=.571,mae=27.,color=good)
        self.assertIs(preferred_sky(base,[trial]),trial)
        self.assertIs(preferred_sky(base,[dict(trial,correlation=.51),dict(trial,mae=33.),
                                          dict(trial,color=original)]),base)

    def test_device_records_include_every_fitted_render(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ,{"PHOTO3D_CPU_THREADS":"2"}):
            root=Path(tmp)
            (root/"qc").mkdir()
            (root/"orbit").mkdir()
            full=configure_cpu(scene(),6)
            preview=configure_cpu(scene(),2,denoise=False)
            cases={"01_ref_raw.png":"CAM_ref","06_rear_180.png":"custom","survey_03_raw.png":"CAM_survey_03"}
            save(root/"qc/rendered_meta.json",cases)
            save(root/"qc/renderer.json",dict.fromkeys(cases,full))
            save(root/"sun_fit.json",dict(render_policy=dict(search=preview,finalists=full)))
            settings=dict(threads=2,samples=6)
            for changed in (dict(full,device="GPU"),dict(full,gpu_denoising=True),dict(full,threads=6)):
                save(root/"orbit/views.json",dict(device="CPU",renderer="CYCLES",render_policy=changed))
                with self.assertRaises(ValueError):
                    check_cpu_passes(root,settings,True)
            save(root/"orbit/views.json",dict(device="CPU",renderer="CYCLES",render_policy=full))
            self.assertTrue(check_cpu_passes(root,settings,True)["orbit_verified"])

    def test_device_reaches_the_child_processes(self):
        with patch.dict(os.environ,{"PHOTO3D_CPU_ONLY":"0","CUDA_VISIBLE_DEVICES":"1"}):
            self.assertFalse(cpu_only())
            env=environment("cpu",3)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"-1")
            self.assertEqual(env["HIP_VISIBLE_DEVICES"],"-1")
            self.assertEqual(env["OPENCV_OPENCL_RUNTIME"],"disabled")
            self.assertEqual(env["OIDN_DEFAULT_DEVICE"],"CPU")
            self.assertEqual(env["PHOTO3D_CPU_THREADS"],"3")
            with patch.dict(os.environ,env):
                self.assertTrue(cpu_only())
                self.assertEqual(environment("auto",4)["CUDA_VISIBLE_DEVICES"],"-1")
                self.assertEqual(environment("auto",4)["PHOTO3D_CPU_THREADS"],"4")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"1")

    def test_cpu_guard_rejects_device_overrides(self):
        args=wrapped_args(["--","build","--photo","sample.png"])
        self.assertEqual(args[-2:],["--device","cpu"])
        self.assertIn("build",args)
        for arg in (["build","--device=auto"],["inspect","--device","cpu"],["run"],[]):
            with self.assertRaises(ValueError):
                wrapped_args(arg)

    def test_backend_changes_fail_before_a_frame_is_rendered(self):
        with patch.dict(os.environ,{"PHOTO3D_CPU_THREADS":"3"}):
            sc=scene()
            row=configure_cpu(sc,6)
            self.assertEqual(row["engine"],"CYCLES")
            self.assertEqual(row["device"],"CPU")
            self.assertEqual(row["denoise"],"OPENIMAGEDENOISE")
            self.assertFalse(sc.cycles.denoising_use_gpu)
            self.assertEqual(sc.render.compositor_device,"CPU")
            self.assertEqual(sc.render.threads,3)
            for obj,field,value in (
                    (sc.render,"engine","BLENDER_EEVEE_NEXT"),(sc.render,"use_compositing",True),
                    (sc.render,"use_sequencer",True),(sc.cycles,"device","GPU"),
                    (sc.cycles,"denoising_use_gpu",True),(sc.cycles,"denoiser","OPTIX")):
                setattr(obj,field,value)
                with self.assertRaisesRegex(RuntimeError,"before frame"):
                    require_cpu(sc)
                configure_cpu(sc,6)

    def test_cpu_audit_rejects_an_eevee_probe_or_missing_views(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ,{"PHOTO3D_CPU_THREADS":"3"}):
            root=Path(tmp)
            (root/"qc").mkdir()
            (root/"orbit").mkdir()
            cases={"01_ref_raw.png":"CAM_ref","06_rear_180.png":"custom"}
            full=configure_cpu(scene(),6)
            preview=configure_cpu(scene(),2,denoise=False)
            settings=dict(threads=3,samples=6)
            save(root/"sun_fit.json",dict(render_policy=dict(search=preview,finalists=full)))
            save(root/"qc/rendered_meta.json",cases)
            save(root/"qc/renderer.json",dict.fromkeys(cases,full))
            save(root/"orbit/views.json",dict(renderer="CYCLES",device="CPU",render_policy=full))
            self.assertEqual(check_cpu_passes(root,settings,True)["comparison_frames"],2)
            save(root/"qc/renderer.json",{"01_ref_raw.png":full})
            with self.assertRaises(ValueError):
                check_cpu_passes(root,settings,False)
            save(root/"qc/renderer.json",dict.fromkeys(cases,full))
            save(root/"sun_fit.json",dict(render_policy=dict(search=dict(preview,engine="BLENDER_EEVEE_NEXT"),
                                                            finalists=full)))
            with self.assertRaises(ValueError):
                check_cpu_passes(root,settings,False)

    def test_matched_views_excludes_fit_and_duplicate_reserve_images(self):
        import cv2
        import numpy as np
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def image(name,value):
                path=folder/name
                cv2.imwrite(str(path),np.full((20,32,3),value,dtype=np.uint8))
                return sha(path)
            ref=image("ref_clean.png",12)
            fit=image("fit.png",42)
            hidden=image("hold.png",100)
            calibration=dict(rotation=[],translation=[],intrinsics=[],tracks=[])
            def photo(file,key,role):
                return dict(sha256=key,role=role,size=[32,20],provenance="photo",file=file,calibration=calibration)
            survey=dict(source_sha256=ref,calibration=calibration,size=[32,20],
                        views=[photo("fit.png",fit,"fit"),photo("hold.png",hidden,"holdout")])
            self.assertEqual(len(camera_keys(survey)),3)
            plan=dict(format="photo3d-reserve/1",source_sha256=ref,reference=calibration,fit=[ref,fit],
                      views=[dict(photo("photo-00.png",image("photo-00.png",128),"extra"),
                                  verification=dict(method="external_pose_only"))])
            p=folder/"plan.json"
            p.write_text(json.dumps(plan))
            report,images=sources(folder,survey,[p])
            self.assertEqual([v["role"]for v in report["views"]],["reference","holdout","reserve-1"])
            self.assertNotIn(folder/"fit.png",images)
            with self.assertRaisesRegex(ValueError,"separate"):
                sources(folder,survey,[p,p])
            with self.assertRaises(ValueError):
                camera_keys(dict(source_sha256=ref,views=[]))
