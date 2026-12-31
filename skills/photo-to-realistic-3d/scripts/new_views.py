"""Rephotograph a frozen GLB from additional survey cameras. Never refit the scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from calibrated import camera_checks, camera_table, extrinsics, landmarks, normalize, pose_record
from fidelity import appearance, read
from metric_pose import checked_camera
from photo3d_geometry import sha
from preflight import engine, runtime, SKILL
from stages import save, execute, environment


def independent_inputs(capture, names):
    if (not 1<=len(names)<=32 or len(set(names))!=len(names) or
            any(Path(name).name!=name for name in names) or
            set(names)&{x["name"] for x in capture["images"]}):
        raise ValueError("Supply 1 to 32 new, distinct filenames from the same camera table")


def describe(view,grey):
    uv,desc=landmarks(grey)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=72))
    matcher.add([desc])
    matcher.train()
    view.update(uv=uv,desc=desc,matcher=matcher)


def prepare(args):
    """No output, fitted lights or rendered pixels are available to camera validation."""
    capture=read(args.capture)
    independent_inputs(capture,args.names+args.anchors)
    if sha(args.images)!=capture["images_sha256"] or sha(args.cameras)!=capture["cameras_sha256"]:
        raise ValueError("Source camera tables have changed")
    reference=read(args.capture.parent/"survey.json")
    basis,origin=map(np.asarray,(capture["basis"],capture["origin"]))
    existing=[c for c in capture["images"] if c["role"] in ("reference","fit")]
    old_digests={v[k] for v in capture["images"] for k in ("sha256","source_sha256")}
    table=camera_table(args.cameras)
    poses=extrinsics(args.images,[v["name"] for v in existing]+args.names+args.anchors,capture["meters_per_unit"])
    args.out.mkdir(parents=True,exist_ok=False)
    fit=[]
    cv2.setRNGSeed(3104)
    for i,c in enumerate(existing):
        image=(args.capture.parent/c["file"]).resolve()
        if image.parent!=args.capture.parent.resolve() or sha(image)!=c["sha256"]:
            raise ValueError("Changed camera input")
        src=next((v for v in reference["views"] if v["sha256"]==c["sha256"]),reference)
        if src.get("role","reference")!=c["role"] or src.get("provenance","photo")!="photo":
            raise ValueError("Inconsistent fit view")
        record=src["calibration"]
        fx,fy,cx,cy=record["intrinsics"]
        rec=dict(**poses[c["name"]],name=c["name"],role=c["role"],k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]))
        if not (np.allclose(rec["r"]@basis,record["rotation"]) and
                np.allclose(rec["r"]@origin+rec["t"],record["translation"])):
            raise ValueError("Camera frame mismatch")
        describe(rec,cv2.imread(str(image),cv2.IMREAD_GRAYSCALE))
        fit.append(rec)
    # Optional calibration-only neighbours do not enter the fitted model or
    # its colour evidence. Never let two verification targets confirm each other.
    anchors=[]
    for i,name in enumerate(args.anchors):
        src=(args.directory/name).resolve()
        if src.parent!=args.directory.resolve() or sha(src) in old_digests:
            raise ValueError("Repeated or unsafe pose anchor")
        dst=args.out/f"anchor-{i:02d}.png"
        camera=dict(**poses[name],name=name,role="anchor")
        k,gray=normalize(src,table[camera["camera"]],1536,dst)
        if sha(dst) in old_digests:
            raise ValueError("Duplicate rectified anchor")
        old_digests.update((sha(dst),sha(src)))
        camera["k"]=k
        describe(camera,gray)
        anchors.append(dict(name=name,source_sha256=sha(src),sha256=sha(dst),file=dst.name))
        fit.append(camera)
    records=[]
    for i,name in enumerate(args.names):
        src=(args.directory/name).resolve()
        if src.parent!=args.directory.resolve() or sha(src) in old_digests:
            raise ValueError("Repeated or unsafe photo")
        dst=args.out/f"photo-{i:02d}.png"
        view=dict(**poses[name],name=name,role="holdout")
        k,gray=normalize(src,table[view["camera"]],1536,dst)
        if sha(dst) in old_digests:
            raise ValueError("Duplicate rectified photograph")
        old_digests.update((sha(dst),sha(src)))
        view["k"]=k
        describe(view,gray)
        size=list(gray.shape[::-1])
        reg=None
        try:
            tracks=camera_checks(fit+[view],len(fit),{})
            record=pose_record(view,tracks,basis,origin)
            reg=checked_camera(record,size,len(fit),set(range(len(fit))))["registration"]
        except ValueError as exc:
            record=pose_record(view,[],basis,origin)
            reg=dict(method="external_pose_only",reason=str(exc))
        print(name,reg,flush=True)
        records.append(dict(name=name,file=dst.name,size=size,source_sha256=sha(src),
                            sha256=sha(dst),calibration=record,verification=reg))
    save(args.out/"views.json",dict(format="photo3d-reserve/1",capture_sha256=sha(args.capture),
         reference=reference["calibration"],source_sha256=reference["source_sha256"],
         fit=[v["sha256"] for v in existing],anchors=anchors,views=records))


def validate_plan(plan,source,survey):
    if (plan["format"]!="photo3d-reserve/1" or plan["source_sha256"]!=survey["source_sha256"]
            or plan["reference"]!=survey["calibration"] or
            plan["fit"]!=[survey["source_sha256"]]+[r["sha256"] for r in survey["views"] if r["role"]=="fit"]):
        raise ValueError("New camera plan and model are from different surveys")
    used={survey["source_sha256"],*(r["sha256"] for r in survey["views"])}
    revisits=survey.get("revisits",[])
    used.update(r["sha256"] for r in revisits)
    originals={r["source_sha256"] for r in revisits}
    filenames={r["name"] for r in revisits}
    for row in [*plan.get("anchors",[]),*plan["views"]]:
        if row.get("source_sha256") in originals or row.get("name") in filenames:
            raise ValueError("Revisit photos are fit data, never evaluation views or anchors")
    for i,record in enumerate(plan.get("anchors",[])):
        name=f"anchor-{i:02d}.png"
        image=(source/name).resolve()
        if (record["file"]!=name or record["sha256"] in used or image.parent!=source.resolve()
                or sha(image)!=record["sha256"]):
            raise ValueError("Repeated, modified or unsafe pose anchor")
        used.add(record["sha256"])
    for i,row in enumerate(plan["views"]):
        name=f"photo-{i:02d}.png"
        photo=(source/name).resolve()
        if (name!=row["file"] or row["sha256"] in used or photo.parent!=source.resolve()
                or sha(photo)!=row["sha256"]):
            raise ValueError("New camera reused a known image, or the photo changed")
        used.add(row["sha256"])
        if row["verification"]["method"]=="calibrated_tracks":
            n=len(plan["fit"])+len(plan.get("anchors",[]))
            check=checked_camera(row["calibration"],row["size"],n,set(range(n)))
            if row["verification"]!=check["registration"]:
                raise ValueError("Camera validation changed")
        elif row["verification"]["method"]!="external_pose_only":
            raise ValueError("Unknown validation status")


def compare(args):
    from validate import check_run, code_of
    job=read(args.run/"run.json")
    report=check_run(args.run)
    if report["status"]!="pass":
        raise ValueError("A checked, finalized GLB is required")
    folder=args.run/job["selected"]
    glb=folder/(code_of(job["settings"]["code"])+".glb")
    plan=read(args.plan)
    validate_plan(plan,args.plan.parent,read(folder/"survey.json"))
    args.out.mkdir(parents=True,exist_ok=False)
    execute([engine(),"--factory-startup","--disable-autoexec","-b","-t",args.threads,
             "--python-exit-code","1","--python",SKILL/"scripts/render_glb.py","--","--device","cpu",
             "--spec",folder/"village_spec.json","--glb",glb,"--runtime",runtime(),"--camera-plan",args.plan,
             "--out",args.out,"--width",args.width,"--samples",args.samples],
            args.out,"new_views",environment("cpu",args.threads),timeout=7200)
    rendered=read(args.out/"views.json")
    if (rendered["glb_sha256"]!=report["geometry"]["sha256"] or rendered["plan_sha256"]!=sha(args.plan)
            or rendered["device"]!="CPU"):
        raise ValueError("Render was not produced by the verified model and camera plan")
    results=[]
    for i,(frame,photo) in enumerate(zip(rendered["frames"],plan["views"],strict=True)):
        if frame["filename"]!=f"extra-{i:02d}.png" or sha(args.out/frame["filename"])!=frame["sha256"]:
            raise ValueError("Changed reserve frame")
        q=appearance(args.out/frame["filename"],args.plan.parent/photo["file"])
        results.append(dict(name=photo["name"],verified=photo["verification"]["method"]=="calibrated_tracks",
                            max_camera_error_px=frame["max_error_px"],**q))
    save(args.out/"review.json",dict(scope="separate_diagnostic",glb_sha256=rendered["glb_sha256"],
        plan_sha256=sha(args.plan),views=results,manual_review="pending"))
    for row in results:
        print(row)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    prep=sub.add_parser("prepare")
    review=sub.add_parser("review")
    for menu,names in ((prep,("directory","capture","images","cameras","out")),(review,("plan","run","out"))):
        for name in names:
            menu.add_argument("--"+name,required=True,type=lambda v:Path(v).resolve())
    prep.add_argument("--names",nargs="+",required=True)
    prep.add_argument("--anchors",nargs="+",default=[],help="Additional photographs solely for camera checks")
    review.add_argument("--threads",type=int,default=3,choices=range(1,65))
    review.add_argument("--width",type=int,default=1152)
    review.add_argument("--samples",type=int,default=6)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    if args.cmd=="prepare":
        prepare(args)
    else:
        if not 480<=args.width<=2880 or not 2<=args.samples<=128:
            raise ValueError("Check the width and sample count")
        compare(args)


if __name__=="__main__":
    main()
