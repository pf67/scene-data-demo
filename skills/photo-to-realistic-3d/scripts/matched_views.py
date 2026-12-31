"""Render verified GLBs under the same sun, camera calibration and CPU settings.

The frozen reference only supplies illumination and camera identities. No render
from this diagnostic is a replacement for a build's acceptance frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fidelity import appearance
from new_views import validate_plan
from photo3d_geometry import sha
from preflight import SKILL, engine, runtime
from stages import environment, execute, save
from validate import check_run, code_of, read


def verified(root):
    job=read(root/"run.json")
    audit=check_run(root)
    if audit["status"]!="pass" or not job["selected"]:
        raise ValueError("This diagnostic requires a previously accepted export")
    base=root/job["selected"]
    model=base/(code_of(job["settings"]["code"])+".glb")
    if sha(model)!=audit["geometry"]["sha256"]:
        raise ValueError("GLB digest mismatch")
    return base,model,read(base/"survey.json"),audit["fidelity"]["lighting"]


def camera_keys(survey):
    if "calibration" not in survey:
        raise ValueError("Calibrated photographs are required")
    return [(survey["source_sha256"],survey["size"],survey["calibration"],"reference")]+[
        (v["sha256"],v["size"],v["calibration"],v["role"]) for v in survey["views"]]


def sources(folder,survey,plans):
    """Reject any overlap between a target photograph and an anchor in any plan."""
    rows=[]
    images=[]
    known={key for key,_,_,_ in camera_keys(survey)}
    def include(key,role,img,info,verification):
        if img.is_symlink() or not img.is_file() or sha(img)!=key:
            raise ValueError("Changed source photograph")
        pixels=cv2.imread(str(img),cv2.IMREAD_UNCHANGED)
        if pixels is None or list(pixels.shape[1::-1])!=info["size"]:
            raise ValueError("Frame size changed")
        rows.append(dict(role=role,sha256=key,size=info["size"],calibration=info["calibration"],
                         verification=verification))
        images.append(img)
    reference=folder/"ref_clean.png"
    include(sha(reference),"reference",reference,survey,"reference")
    for v in survey["views"]:
        if v["role"]=="holdout":
            image=folder/v["file"]
            if v["provenance"]!="photo" or image.resolve().parent!=folder.resolve():
                raise ValueError("Use real, bound holdout photos")
            include(v["sha256"],"holdout",image,v,"calibrated_tracks")
    groups=[]
    for index,filename in enumerate(plans):
        plan=read(filename)
        validate_plan(plan,filename.parent,survey)
        anchors={v["sha256"] for v in plan.get("anchors",[])}
        targets={v["sha256"] for v in plan["views"]}
        if not targets or known.intersection(anchors|targets) or anchors.intersection(targets):
            raise ValueError("Plans must have separate photographs and calibration anchors")
        known.update(anchors|targets)
        groups.append(sha(filename))
        for v in plan["views"]:
            include(v["sha256"],"reserve-"+str(index+1),filename.parent/v["file"],v,
                    v["verification"]["method"])
    return dict(format="photo3d-comparison/1",views=rows,plans=groups),images


def run(args):
    folder,model,survey,original=verified(args.run)
    if args.reference.resolve()==args.run.resolve():
        ref,other,light=folder,survey,original
    else:
        ref,_,other,light=verified(args.reference)
    if (camera_keys(other)!=camera_keys(survey) or
            sha(ref/"ref_clean.png")!=sha(folder/"ref_clean.png")):
        raise ValueError("Comparison requires exactly the same source and registered cameras")
    plan,files=sources(folder,survey,args.plans)
    settings=dict(photo3d_version=8,sun_azimuth_deg=light["azimuth"],sun_elevation_deg=light["elevation"],
                  sun_energy=light["energy"])
    if light.get("sky"):
        settings["sky_fit"]=light["sky"]
    plan.update(lighting=settings,width=args.width,samples=args.samples)
    args.out.mkdir(parents=True,exist_ok=False)
    camera_plan=args.out/"cameras.json"
    spec=args.out/"lighting.json"
    save(camera_plan,plan)
    save(spec,settings)
    digest,signature=sha(model),sha(camera_plan)
    execute([engine(),"--factory-startup","--disable-autoexec","-b","-t",args.threads,"--python-exit-code","1",
             "--python",SKILL/"scripts/render_glb.py","--","--device","cpu","--glb",model,"--spec",spec,
             "--runtime",runtime(),"--camera-plan",camera_plan,"--out",args.out,"--width",args.width,
             "--samples",args.samples],args.out,"comparison",environment("cpu",args.threads),timeout=10800)
    actual=read(args.out/"views.json")
    if (sha(model)!=digest or actual["glb_sha256"]!=digest or sha(camera_plan)!=signature or
            actual["plan_sha256"]!=signature or read(spec)!=settings or actual["device"]!="CPU" or
            actual["samples"]!=args.samples or actual.get("render_policy",{}).get("gpu_denoising") is not False or
            actual["render_policy"]["engine"]!="CYCLES" or actual["render_policy"]["device"]!="CPU" or
            actual["render_policy"]["threads"]!=args.threads or actual["render_policy"]["samples"]!=args.samples):
        raise ValueError("Unexpected model, plan, renderer or lighting")
    views=[]
    for i,(frame,image,info) in enumerate(zip(actual["frames"],files,plan["views"],strict=True)):
        path=args.out/f"extra-{i:02d}.png"
        if (frame["filename"]!=path.name or sha(path)!=frame["sha256"] or
                sha(image)!=info["sha256"] or frame["max_error_px"]>.25):
            raise ValueError("Comparison frame does not match its recording")
        if cv2.imread(str(path),cv2.IMREAD_GRAYSCALE).shape[1]!=args.width:
            raise ValueError("Comparison resolution mismatch")
        views.append(dict(file=path.name,role=info["role"],photo_sha256=info["sha256"],
                          registration=info["verification"],**appearance(path,image)))
    save(args.out/"review.json",dict(scope="fixed_camera_diagnostic",manual_review="pending",
            glb_sha256=digest,plan_sha256=signature,recorded_sun=original,comparison_sun=settings,
            device=actual["render_policy"],views=views))
    print("Verified",len(views),"comparison frames for",digest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","run","out"):
        parser.add_argument("--"+name,required=True,type=lambda p:Path(p).resolve())
    parser.add_argument("--plans",nargs="*",type=lambda p:Path(p).resolve(),default=[])
    parser.add_argument("--threads",default=3,type=int,choices=range(1,65))
    parser.add_argument("--samples",default=6,type=int)
    parser.add_argument("--width",default=1152,type=int)
    options=parser.parse_args()
    if not 2<=options.samples<=128 or not 480<=options.width<=2880:
        parser.error("Check width and sample count")
    cv2.setNumThreads(2)
    run(options)
