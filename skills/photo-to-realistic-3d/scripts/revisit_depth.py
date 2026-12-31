"""Revisit depth is local evidence, never an input into block extent or initial camera fitting."""
from __future__ import annotations

from pathlib import Path
import hashlib

import cv2
import numpy as np

from capture_revisits import validate_set
from photo3d_geometry import sha
from stereo_capture import stereo_map, view_depth


def read_image(folder,row):
    path=folder/row["file"]
    if (not path.resolve().is_relative_to(folder.resolve()) or not path.is_file()
            or sha(path)!=row["sha256"]):
        raise ValueError("Missing, changed or external revisit image")
    image=cv2.imread(str(path))
    if image is None or image.shape[:2][::-1]!=tuple(row["size"]):
        raise ValueError("Revisit dimensions changed")
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


def pinhole(c):
    k=c["k_full"]
    return dict(cam_key=c["key"],r_cw=c["r"],t_cw=c["t"],width=c["size"][0],height=c["size"][1],
                fx=k[0,0],fy=k[1,1],cx=k[0,2],cy=k[1,2],provenance="photo",holdout=False)


def along_sensor_y(camera):
    """Rotate the matching pair counterclockwise, leaving the original calibration untouched."""
    rot=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    pixels=rot.copy()
    pixels[1,2]=camera["rgb"].shape[1]-1
    return dict(camera,r=rot@camera["r"],t=rot@camera["t"],
                k=pixels@camera["k"]@rot.T,rgb=np.ascontiguousarray(np.rot90(camera["rgb"])))


def measure_triple(cams,images):
    """Triangulate the centre image in both directions. Keep holes and nearer returns."""
    for camera,image in zip(cams,images,strict=True):
        w,h=camera["size"]
        scale=min(1.,1440./max(w,h))
        shape=round(w*scale),round(h*scale)
        camera.update(rgb=cv2.resize(image,shape,interpolation=cv2.INTER_AREA),
                      k=np.diag([shape[0]/w,shape[1]/h,1.])@camera["k_full"])
    depths=[]
    pair_counts=[]
    for i in (1,2):
        a,c=cams[0],cams[i]
        xy=np.abs(a["r"][:2]@(c["eye"]-a["eye"]))
        if xy[1]>xy[0]:
            a,c=along_sensor_y(a),along_sensor_y(c)
        result=stereo_map(a,c,alpha=.50)
        if result is None:
            raise ValueError("No consistent range on revisit pair "+cams[i]["key"])
        xyz,_=result
        depths.append((view_depth(xyz,cams[0]),view_depth(xyz,cams[i])))
        pair_counts.append(len(xyz))
    d0,d1=depths[0][0],depths[1][0]
    visible=np.where((d0>0)&(d1>0),np.minimum(d0,d1),np.maximum(d0,d1))
    return [visible,depths[0][1],depths[1][1]],pair_counts


def extra_views(folder,survey,replay=False):
    """Stream one set at a time. Pin the original depth maps and photograph hashes."""
    groups=validate_set(survey)
    primary={v["sha256"]for v in survey["views"]}|{survey["source_sha256"]}
    seen=set(primary)
    for idx,cam_set in enumerate(groups):
        rows=survey["revisits"][idx*3:idx*3+3]
        for row in rows:
            if row["sha256"] in seen:
                raise ValueError("Duplicate visit")
            seen.add(row["sha256"])
        images=[read_image(folder,r)for r in rows]
        cache=folder/f"revisit_range_{idx:02d}.npz"
        if replay:
            with np.load(cache,allow_pickle=False)as f:
                depths=[f[q["id"]] for q in rows]
                counts=f['pair_counts'].tolist()
        else:
            measured,counts=measure_triple(cam_set,images)
            depths=[np.clip(np.rint(q*100.),0,65535).astype(np.uint16) for q in measured]
            np.savez_compressed(cache,pair_counts=np.array(counts,dtype=np.int64),
                                **{r["id"]:d for r,d in zip(rows,depths,strict=True)})
        if len(counts)!=2 or min(counts)<256:
            raise ValueError("Not enough revisit correspondences")
        for index,(row,cam,rgb,cm) in enumerate(zip(rows,cam_set,images,depths,strict=True)):
            if cm.dtype!=np.uint16 or cm.shape!=rgb.shape[:2] or np.count_nonzero(cm)<120:
                raise ValueError("Invalid revisit depth")
            record=dict(camera=cam["key"],sample_sha256=row["sha256"],registration=cam["registration"],
                        depth_sha256=hashlib.sha256(cm.tobytes()).hexdigest(),
                        source_sha256=row["source_sha256"],source=row['name'],group=idx,
                        matches=counts if index==0 else [counts[index-1]],observed_pixels=int(np.count_nonzero(cm)))
            yield pinhole(cam),rgb,cm.astype(np.float32)*.01,record
