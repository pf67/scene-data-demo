"""Calibrate optional triples for coverage and material recovery without changing primary poses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from calibrated import camera_table, extrinsics, camera_checks, normalize, pose_record
from metric_pose import checked_camera
from new_views import describe
from photo3d_geometry import sha


def digest_pixels(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def camera_set(rows, index):
    """Each group has its own track indices. A measured view cannot check itself."""
    if len(rows) != 3 or len({r["file"] for r in rows}) != 3:
        raise ValueError("Require three distinct photographs in each revisit")
    cameras=[]
    for j, row in enumerate(rows):
        if (set(row) != {"id","name","role","provenance","file","sha256","source_sha256","size","calibration"}
                or row["id"] != f"revisit_{3*index+j:02d}" or row["role"] != "revisit"
                or row["provenance"] != "photo" or Path(row["name"]).name != row["name"]
                or len(row["size"]) != 2 or not all(type(n) is int and 128<=n<=4096 for n in row["size"])):
            raise ValueError("Invalid revisit role, source, index or dimensions")
        cam=checked_camera(row["calibration"],row["size"],j,{0,1,2})
        reg=cam["registration"]
        if reg["median_px"] > 2. or reg["fraction"] < .85:
            raise ValueError("Revisit failed independent position checks")
        cameras.append(dict(r=cam["r"],t=cam["t"],eye=-cam["r"].T@cam["t"],k_full=cam["k"],
                            size=tuple(row["size"]),key=row["id"],registration=reg))
    if len({c["size"] for c in cameras})!=1:
        raise ValueError("Revisit frames must have the same scale")
    a=cameras[0]
    offsets=[]
    for other in cameras[1:]:
        d=other["eye"]-a["eye"]
        gap=np.linalg.norm(d)
        lateral=max(min(abs(c["r"][axis]@d) for c in (a,other)) for axis in (0,1))
        if (gap < .55 or lateral < .80*gap
                or a["r"][2]@other["r"][2]<.93):
            raise ValueError("Incompatible revisit pair or insufficient physical baseline")
        offsets.append(d/gap)
    if offsets[0]@offsets[1]>-.45:
        raise ValueError("Use neighbours on opposite sides of the centre view")
    return cameras


def validate_set(survey):
    rows=survey.get("revisits",[])
    if not isinstance(rows,list) or len(rows)>36 or len(rows)%3 or (rows and "calibration" not in survey):
        raise ValueError("Revisits require a calibrated base survey and up to twelve triples")
    prior={survey["source_sha256"],*(x["sha256"]for x in survey["views"])}
    for field in ("name","sha256","source_sha256"):
        values=[r[field]for r in rows]
        if len(set(values))!=len(rows) or (field!="name" and prior.intersection(values)):
            raise ValueError("Reused revisit or evaluation input")
    return [camera_set(rows[i:i+3],i//3) for i in range(0,len(rows),3)]


def stage(survey,base,folder,hashes):
    validate_set(survey)
    for row in survey["revisits"]:
        source=(base/row["file"]).resolve(strict=True)
        if not source.is_relative_to(base.resolve()) or sha(source)!=row["sha256"]:
            raise ValueError("Changed revisit input or unsafe path")
        with Image.open(source) as im:
            if im.format!="PNG" or list(im.size)!=row["size"]:
                raise ValueError("Revisit size does not match the calibrated PNG")
        signature=digest_pixels(source)
        if signature in hashes:
            raise ValueError("Reused photograph in the revisit input")
        hashes.add(signature)
        dest=folder/(row["id"]+".png")
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copyfile(source,dest)
        if sha(dest)!=row["sha256"]:
            raise ValueError("Revisit changed while copying")
        row["file"]=dest.name


def read(p):
    return json.loads(p.read_bytes())


def collect(capture,survey,cameras,images,directory,manifest,out,side):
    """Record only the new camera evidence. Fit/holdout membership stays immutable."""
    meta=read(capture)
    base=read(survey)
    if (out.parent.resolve()!=survey.parent.resolve() or out.exists() or "revisits" in base
            or "calibration" not in base or not 1200<=side<=3072):
        raise ValueError("Use a new filename beside the original calibrated survey")
    if sha(cameras)!=meta["cameras_sha256"] or sha(images)!=meta["images_sha256"]:
        raise ValueError("Camera tables changed")
    original=[("reference",base["source_sha256"])]+[(v["role"],v["sha256"])for v in base["views"]]
    if original!=[(e["role"],e["sha256"])for e in meta["images"]]:
        raise ValueError("Revisits must match the base capture and its image roles")
    raw=read(manifest)
    groups=[s['names']if isinstance(s,dict)else s for s in raw["sets"]]
    names=[name for group in groups for name in group]
    if (not 1<=len(groups)<=12 or any(len(r)!=3 for r in groups)
            or any(not isinstance(n,str) or Path(n).name!=n for n in names)
            or len(set(names))!=len(names) or {r["name"] for r in meta["images"]}.intersection(names)):
        raise ValueError("Use new, disjoint triples of original photographs")
    sources={r["source_sha256"] for r in meta["images"]}
    poses=extrinsics(images,names,meta["meters_per_unit"])
    table=camera_table(cameras)
    origin=np.array(meta["origin"])
    basis=np.array(meta["basis"])
    root=out.parent/(out.stem+"-views")
    root.mkdir(exist_ok=False)
    result=[]
    cv2.setNumThreads(1)
    for index, group in enumerate(groups):
        views, rows = [], []
        cv2.setRNGSeed(3104)
        for j, name in enumerate(group):
            source=(directory/name).resolve(strict=True)
            if source.parent!=directory.resolve():
                raise ValueError("Unexpected revisit location")
            uid=f"revisit_{3*index+j:02d}"
            digest=sha(source)
            if (digest in sources or ("images" in raw and raw["images"][name]["sha"]!=digest)):
                raise ValueError("Repeated or changed revisit photograph")
            sources.add(digest)
            png=root/(uid+".png")
            pose=poses[name]
            k, grey=normalize(source,table[pose["camera"]],side,png)
            v=dict(**pose,name=name,role="fit",k=k)
            describe(v,grey)
            views.append(v)
            rows.append(dict(id=uid,name=name,role="revisit",provenance="photo",source_sha256=digest,
                             sha256=sha(png),file=png.relative_to(out.parent).as_posix(),size=list(grey.shape[::-1])))
        matches={}
        for j,row in enumerate(rows):
            row["calibration"]=pose_record(views[j],camera_checks(views,j,matches),basis,origin)
        poses_checked=camera_set(rows,index)
        print(index,*[(r["id"],c["registration"]["inliers"],c["registration"]["median_px"])
                       for r,c in zip(rows,poses_checked)],flush=True)
        result.extend(rows)
    base["revisits"]=result
    validate_set(base)
    with out.open("x",encoding="utf8") as f:
        json.dump(base,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("capture","survey","cameras","images","directory","manifest","out"):
        cli.add_argument("--"+field,required=True,type=Path)
    cli.add_argument("--side",type=int,default=2048)
    collect(**vars(cli.parse_args()))
