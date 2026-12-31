"""Quantify architectural occlusion without changing a calibrated opening's identity.

Run after an independent contour review. The full projection remains the primary
metric. This supplementary score clips it by opaque exported shells, eaves,
gable wedges and structural attachments. Foliage, glass, recesses and thin trim
are excluded deliberately. Do not interpret this as a segmentation of the photo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"skills/photo-to-realistic-3d/scripts"),str(ROOT/"tools/blender_village")]
from check_facades import holdout_camera, reserve_camera, visible_openings
from photo3d_geometry import active_nodes, accessor, read_glb, sha
from projection import project
from stereo_envelope import frame
from validate import code_of, read


def opaque_triangles(model):
    doc,blob=read_glb(model)
    pieces=[]
    for node,mesh,m in active_nodes(doc,doc["scenes"][doc["scene"]]):
        key=node.get("name",mesh.get("name",""))
        if not (node.get("extras",{}).get("closed_building")
                or key.startswith("Detail_Roof_") or key in {
                    "Measured_Gable","Measured_Layered","Measured_Slate","Measured_Cladding",
                    "Measured_Panel","Measured_Metal","Measured_Deck","Measured_Board"}):
            continue
        for primitive in mesh["primitives"]:
            pos=accessor(doc,blob,primitive["attributes"]["POSITION"],True)
            ids=accessor(doc,blob,primitive["indices"]).ravel() if "indices" in primitive else np.arange(len(pos))
            points=pos@m[:3,:3].T+m[:3,3]
            pieces.append(points[ids.reshape(-1,3)])
    if not pieces:
        raise ValueError("No registered shell")
    return np.concatenate(pieces)


def clip_plane(vertices,normal,base,margin=.003):
    """Clip in world coordinates before perspective division."""
    side=(vertices-base)@normal-margin
    clipped=[]
    for k,d in enumerate(side):
        prev=side[k-1]
        if (prev>0)!=(d>0):
            point=vertices[k-1]+prev/(prev-d)*(vertices[k]-vertices[k-1])
            clipped.append(point)
        if d>0:
            clipped.append(vertices[k])
    return np.asarray(clipped)


def projection_cache(triangles,camera):
    xy,z=project(triangles,camera)
    return dict(xy=xy,lo=xy.min(axis=1),hi=xy.max(axis=1),front=z.min(axis=1)>.03,
                z=z,xyz=triangles,cam=camera)


def uncovered(cache,opening,origin,normal):
    """For a planar opening, a point in front of the facade lies before the camera ray hits it."""
    lo,hi=np.array(opening.bounds).reshape(2,2)
    relevant=(cache["front"] & (cache["hi"]>=lo).all(axis=1) & (cache["lo"]<=hi).all(axis=1))
    hits=np.flatnonzero(relevant)
    dist=(cache["xyz"][hits]-origin)@normal
    blocks=[]
    for q in np.flatnonzero(dist.max(axis=1)>.003):
        j=hits[q]
        if dist[q].min()>.003:
            xy=cache["xy"][j]
        else:
            poly=clip_plane(cache["xyz"][j],normal,origin)
            if len(poly)<3:
                continue
            xy,_=project(poly,cache["cam"])
        outline=Polygon(xy)
        if outline.is_valid and outline.area>.0001 and outline.intersects(opening):
            blocks.append(outline)
    return opening.difference(unary_union(blocks)) if blocks else opening


def score(cache,opening,observed,origin,normal):
    shape=uncovered(cache,opening,origin,normal)
    parts=[]
    for p in ([shape] if shape.geom_type=="Polygon" else shape.geoms):
        if p.geom_type=="Polygon" and p.area>.0001:
            parts.append([np.round(curve.coords,2).tolist()for curve in [p.exterior,*p.interiors]])
    return dict(visible_iou=round(shape.intersection(observed).area/shape.union(observed).area,5),
                hidden=round(1.-shape.area/opening.area,5),visible_parts=parts)


def audit(run,results,plans):
    job=read(run/"run.json")
    if job["status"]!="pass":
        raise ValueError("Review requires a successful prior build")
    folder=run/job["selected"]
    model=folder/(code_of(job["settings"]["code"])+".glb")
    spec=read(folder/"village_spec.json")
    survey=read(folder/"survey.json")
    control=read(results)
    for f in (model,folder/"village_spec.json",folder/"survey.json"):
        if sha(f)!=job["files"][f.name]:
            raise ValueError("Selected asset changed: "+f.name)
    if sha(model)!=control["glb"]:
        raise ValueError("Opening table belongs to another mesh")
    from photo3d_geometry import check_model
    meshes={}
    if check_model(model,require_clearance=True,mesh_output=meshes)["errors"]:
        raise ValueError("Invalid export")
    opaque=opaque_triangles(model)
    by_hash={v["sha256"]:p for p in plans for v in read(p)["views"]}
    objects={b["id"]:b for b in spec["buildings"]}
    rows=[]
    for code,photo in control["records"].items():
        group=[r for r in photo["regions"] if r["kind"]in ("window","door","shutter")]
        if not group:
            continue
        sig=photo["sha256"]
        if sig in by_hash:
            _,cam,source=reserve_camera(by_hash[sig],survey,dict(source_sha256=sig))
        else:
            _,cam,source=holdout_camera(folder,spec,survey,sig)
        if sha(source)!=sig:
            raise ValueError("Changed test photograph")
        cache=projection_cache(opaque,cam)
        full=visible_openings(spec,meshes,cam,photo["size"])
        for r in group:
            row=dict(view=code,tier=photo["phase"],kind=r["kind"],id=r["id"],full_iou=r["iou"],
                     opening=r["opening"],hidden=None,visible_iou=0.,visible_parts=[])
            if r["opening"]:
                bid,edge,_=r["opening"].split("/")
                a,_,n,_=frame(objects[bid],int(edge))
                origin=np.array([a[0],0.,a[1]])
                normal=np.array([n[0],0.,n[1]])
                aperture=full[r["kind"]][r["opening"]]
                observed=Polygon(r["observed"])
                before=aperture.intersection(observed).area/aperture.union(observed).area
                if abs(before-r["iou"])>1.e-4:
                    raise ValueError("Full opening projection changed")
                row.update(score(cache,aperture,observed,origin,normal))
            rows.append(row)
    return dict(scope="opaque structural occlusion only, original assignment and misses kept",
                glb=control["glb"],source_sha256=sha(results),rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run","results","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--plans",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    result=audit(args.run,args.results,args.plans)
    with args.out.open("x",encoding="utf8") as dest:
        json.dump(result,dest,indent=1)
    print("Kept",len(result["rows"]),"original opening labels",result["glb"])
