"""Recover local seasonal foliage colours without projecting tree images onto the ground."""
from __future__ import annotations

import cv2
import numpy as np


def foliage_evidence(trees, bev, folder):
    if not trees or "seasonal_mask" not in bev:
        return {}
    from scipy.spatial import cKDTree
    cloud = bev.get("stereo_cloud")
    if cloud is None:
        return {}
    xyz, rgb = cloud["xyz"], cloud["rgb"]
    groups = {}
    lookup = cKDTree(xyz[:,::2])
    for t in trees:
        ids = lookup.query_ball_point(t["xz"],max(1.4,t["radius_m"]*1.05))
        if len(ids)<30:
            continue
        pts, samples = xyz[ids], rgb[ids]
        valid = pts[:,1]>max(1.65,.34*t["height_m"])
        px = samples[valid]
        if len(px)<24:
            continue
        h, s, v = cv2.cvtColor(px.reshape(-1,1,3),cv2.COLOR_RGB2HSV).reshape(-1,3).T
        warm = ((h<35)|(h>165)) & (s>62) & (v>64)
        if warm.sum()<22 or warm.mean()<.26:
            continue
        pigment = np.median(px[warm],axis=0)
        if pigment[0]<86 or pigment[0]-pigment[2]<32:
            continue
        palette = "rust" if pigment[0]>pigment[1]*1.48 else "gold"
        # Dense, warm leaves on broad crowns constrain the crown type as well as its paint.
        spread = np.ptp(np.percentile(pts[valid][:,::2],[10,90],axis=0),axis=0)
        if np.min(spread) > .7*t["radius_m"]:
            t["species"]="broadleaf"
        t.update(canopy_palette=palette, leaf_samples=int(warm.sum()), observed_canopy_rgb=pigment.tolist())
        groups.setdefault(palette,[]).append(pigment)
    result = {}
    if not groups:
        return result
    folder = folder/"swatches"
    # Only the supplied generic leaf material provides the microtexture and alpha.
    source = cv2.imread(str(folder/"leaf_broadleaf_rgba.png"),cv2.IMREAD_UNCHANGED)
    if source is None or source.shape[-1]!=4:
        raise ValueError("Missing generic broadleaf material for measured seasonal foliage")
    luma = source[:,:,:3].mean(axis=2)
    norm = max(8.,float(np.median(luma[source[:,:,3]>125])))
    variation = np.clip((luma/norm)**.82,.34,1.72)
    for name, colors in groups.items():
        rgb_tint = np.median(colors,axis=0)
        rgba = source.copy()
        rgba[:,:,:3] = np.clip(rgb_tint[::-1]*variation[:,:,None],0,255).astype(np.uint8)
        path = folder/("canopy_"+name+".png")
        if not cv2.imwrite(str(path),rgba):
            raise OSError("Could not produce canopy swatch")
        result[name] = dict(file=str(path),rgb=rgb_tint.round(1).tolist(),trees=len(colors))
    return result


def fit_occluders(trees, cloud, cameras, survey, depths):
    """Measure the silhouette that may hide a side or rear wall, independently of its paint."""
    from scipy.spatial import cKDTree
    from projection import project
    from stereo_structures import support
    if not cloud or not len(trees):
        return []
    xyz=cloud["xyz"]
    tree=cKDTree(xyz[:,::2])
    sampled=[(c,depths[c["cam_key"]]) for i,c in enumerate(cameras)
             if not c.get("holdout") and depths.get(c["cam_key"]) is not None and
             (not i or (survey["views"][i-1]["role"]=="fit" and
                        survey["views"][i-1]["provenance"]=="photo" and c.get("provenance")=="photo"))]
    records=[]
    for t in trees:
        if t.get("protected") or t.get("measured"):
            continue
        x,z=t["xz"]
        h,r=float(t["height_m"]),float(t["radius_m"])
        if h<3.2 or r<.78:
            continue
        ids=np.array(tree.query_ball_point([x,z],r),int)
        local=xyz[ids]
        y=local[:,1]
        rgb=cloud["rgb"][ids].astype(np.float32)
        warm=(rgb[:,0]-rgb[:,2]>19)&(rgb[:,0]>65)
        green=2*rgb[:,1]-rgb[:,0]-rgb[:,2]>10
        wake=(y>max(2.1,h*.36))&(y<h*1.85)&(warm|green)
        evidence=support(cloud["pairs"][ids],wake,16)
        if len(evidence)<2 or wake.sum()<74:
            continue
        # Use one estimate per baseline. Several oversampled rays in a
        # single image pair cannot raise the crown on their own.
        heights=[np.percentile(y[wake&(cloud["pairs"][ids]==p["pair_index"])],91) for p in evidence]
        level=float(np.median(heights))
        if not .68*h<level<1.66*h:
            continue
        tall=float(np.clip(level,.78*h,1.34*h))
        pts=local[wake]
        angles=np.arctan2(pts[:,2]-z,pts[:,0]-x)
        sector=np.floor((angles+np.pi)*12/(2*np.pi)).astype(int)%12
        reach=np.linalg.norm(pts[:,::2]-[x,z],axis=1)
        radii=[]
        for k in range(12):
            obs=(sector==k)&(pts[:,1]>.44*tall)
            radii.append(round(float(np.clip(np.percentile(reach[obs],83)/r,.30,1.)),3)
                         if obs.sum()>=6 else None)
        if sum(v is not None for v in radii)<5:
            continue
        # Check sight lines at several heights in a plane parallel to the image,
        # avoiding double-counts from repeated samples on a camera ray.
        visible={}
        for cam,d in sampled:
            eye=-np.asarray(cam["r_cw"]).T@cam["t_cw"]
            delta=eye[[0,2]]-[x,z]
            side=np.array([delta[1],-delta[0]])/max(.01,np.linalg.norm(delta))
            lateral=np.linspace(-.82,.82,11)
            heights=np.linspace(.37,.96,10)
            probe=np.array([[x+s*r*side[0],tall*level,z+s*r*side[1]] for level in heights for s in lateral
                            if abs(s)<(np.sin(np.pi*(level-.25)/.75)**.48)])
            uv,expected=project(probe,cam)
            px=np.rint(uv).astype(int)
            inside=(expected>2)&(px>=0).all(1)&(px<d.shape[::-1]).all(1)
            if np.unique(px[inside],axis=0).shape[0]<45:
                continue
            gap=d[px[inside,1],px[inside,0]]-expected[inside]
            valid=gap>-1.35*r
            if valid.sum()<22:
                continue
            visible[cam["cam_key"]]=round(float((gap[valid]>1.02*r).mean()),3)
        if len(visible)<2:
            continue
        sparse=float(np.percentile(list(visible.values()),64))
        # Keep the trunk location. Unknown sectors are explicitly inferred.
        t["occlusion_profile"]=dict(previous_m=h,height_m=round(.40*h+.60*tall,3),
                    direction_scale=radii,through=visible,open_fraction=round(sparse,3),evidence=evidence)
        if not t.get("source_box") and not t.get("source_view"):
            t["height_m"]=t["occlusion_profile"]["height_m"]
        records.append(t["id"])
    return records


def prune_unseen_crowns(trees, views, cameras, depths):
    """Test inferred tree volumes against unobstructed, stereo-measured lines of sight."""
    samples = []
    for v, c in zip(views, cameras):
        key = c["cam_key"]
        if (v["role"] != "fit" or v["provenance"] != "photo" or c.get("holdout") or key not in depths):
            continue
        rotation, translation = np.asarray(c["r_cw"]), np.asarray(c["t_cw"])
        samples.append((key, depths[key], rotation, translation, -rotation.T@translation,
                        np.array([c["fx"],c["fy"]]), np.array([c["cx"],c["cy"]])))
    if len(samples) < 2:
        return []
    probes = np.array([(a,y,b) for a in np.linspace(-.55,.55,5) for b in np.linspace(-.55,.55,5)
                       for y in (.43,.57,.71,.84) if a*a+b*b < .45])
    rejected, kept = [], []
    for tree in trees:
        # Never remove or renumber protected detections.
        if tree.get("source_box") or tree.get("source_view"):
            kept.append(tree)
            continue
        r, h = tree["radius_m"], tree["height_m"]
        x, z = tree["xz"]
        pts = probes*[r,h,r]+[x,0.,z]
        rays, opposing = [], []
        for key, depth, rotation, translation, eye, lens, center in samples:
            q = pts@rotation.T+translation
            uv = np.rint(q[:,:2]*lens/np.maximum(.1,q[:,2:])+center).astype(int)
            ids = np.flatnonzero((q[:,2]>1.) & np.all((uv>=0)&(uv<depth.shape[::-1]),axis=1))
            if len(ids) < .55*len(pts) or len(np.unique(uv[ids],axis=0)) < 36:
                continue
            u,v = uv[ids].T
            actual = depth[v,u]
            gap = actual-q[ids,2]
            # A zero is an unknown depth, not an occluder or a sight line.
            near = (actual > 0.) & (gap > -1.8*r) & (gap < .2*r)
            clear = gap > max(1.6,.7*r)
            if near.mean() >= .30:
                opposing.append(key)
            if clear.mean() >= .58 and len(np.unique(uv[ids[clear]],axis=0)) >= 28:
                ray = eye - [x,.65*h,z]
                rays.append((ray/max(.01,np.linalg.norm(ray)), key, round(float(clear.mean()),4)))
        # Distinct directions are needed even when a pair shares a disparity map.
        separate = any(a[0]@b[0] < np.cos(np.deg2rad(5.)) for j,a in enumerate(rays) for b in rays[j+1:])
        if separate and not opposing:
            rejected.append(dict(tree=tree["id"], xz=tree["xz"], height_m=h, radius_m=r,
                                 through={key:fraction for _,key,fraction in rays}))
        else:
            kept.append(tree)
    trees[:] = kept
    return rejected
