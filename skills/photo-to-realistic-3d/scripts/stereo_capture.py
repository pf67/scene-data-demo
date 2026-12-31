"""Depth from calibrated stereopairs. Only the reference and fit images can enter reconstruction."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import minimum_filter


def stereo_pairs(records):
    """Prefer close lateral baselines and similar optical axes; never use a holdout."""
    pairs = set()
    for i, a in enumerate(records):
        if a is None:
            continue
        choices = []
        for j, b in enumerate(records):
            if b is None or i == j or a["size"] != b["size"]:
                continue
            rel = a["r"] @ (b["eye"] - a["eye"])
            gap = np.linalg.norm(rel)
            lateral = abs(rel[0])/max(.01,gap)
            direction = a["r"][2]@b["r"][2]
            ratio = gap/max(1.,abs(a["eye"][1]))
            if not (.04 < ratio < .48 and direction > .93 and lateral > .82):
                continue
            choices.append((abs(ratio-.19)+.3*(1.-lateral), j))
        if choices:
            j = min(choices)[1]
            pairs.add((min(i,j),max(i,j)))
    return sorted(pairs)


def rectify(a, b, alpha=.12):
    h, w = a["rgb"].shape[:2]
    r = b["r"] @ a["r"].T
    t = b["t"] - r@a["t"]
    dist = np.zeros(5)
    return cv2.stereoRectify(a["k"], dist, b["k"], dist, (w,h), r, t,
                             flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)[:5]


def stereo_map(first, second, *, alpha=.12):
    """Left-right consistency, photometric agreement and positive depth are required."""
    a, b = first, second
    r1,r2,p1,p2,q = rectify(a,b,alpha)
    if p2[0,3] > 0.:
        a,b = b,a
        r1,r2,p1,p2,q = rectify(a,b,alpha)
    h,w = a["rgb"].shape[:2]
    if p2[0,3] >= -1. or abs(p2[1,3]) > .1:
        return None
    def warp(c, rotation, projection):
        maps = cv2.initUndistortRectifyMap(c["k"],np.zeros(5),rotation,projection,(w,h),cv2.CV_32FC1)
        view = cv2.remap(c["rgb"],*maps,cv2.INTER_LINEAR)
        return cv2.cvtColor(view,cv2.COLOR_RGB2GRAY), view
    left, color = warp(a,r1,p1)
    right,_ = warp(b,r2,p2)
    max_disp = abs(p2[0,3])/max(4.,.49*min(a["eye"][1],b["eye"][1]))
    count = int(np.clip(math.ceil(max_disp/16),4,min(26,w//36)))*16
    # Pad with reflected pixels only to permit the matcher to visit the left
    # boundary. Correspondences outside the real pair are explicitly rejected.
    def match(x,y):
        matcher = cv2.StereoSGBM_create(minDisparity=0,numDisparities=count,blockSize=5,
            P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,
            speckleWindowSize=48,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        def pad(z):
            return cv2.copyMakeBorder(z,0,0,count,0,cv2.BORDER_REFLECT101)
        return matcher.compute(pad(x),pad(y))[:,count:].astype(np.float32)/16.
    forward = match(left,right)
    reverse = match(right[:,::-1],left[:,::-1])[:,::-1]
    yy,xx = np.indices((h,w),dtype=np.float32)
    u = xx-forward
    delta = np.abs(cv2.remap(reverse,u,yy,cv2.INTER_LINEAR)-forward)
    photo = np.abs(left.astype(float)-cv2.remap(right,u,yy,cv2.INTER_LINEAR))
    valid = (forward>1.5)&(forward<count-1)&(u>2.)&(delta<1.25)&(photo<24)&(left>10)
    points = cv2.reprojectImageTo3D(forward,q)
    valid &= (points[:,:,2]>3.) & (points[:,:,2]<500.) & np.isfinite(points).all(axis=2)
    xyz = (points[valid] @ r1 - a["t"]) @ a["r"]
    keep = (xyz[:,1]>-4.) & (xyz[:,1]<min(30.,.84*a["eye"][1]))
    if keep.sum() < 256:
        return None
    return xyz[keep].astype(np.float32), color[valid][keep]


def view_depth(points, cam):
    """Sparse measured Z buffer. Keep holes unknown instead of extrapolating over occluders."""
    w,h = cam["size"]
    local = points@cam["r"].T+cam["t"]
    uv = local@cam["k_full"].T
    x,y = np.rint(uv[:,:2]/np.maximum(1.e-5,uv[:,2:])).astype(int).T
    mask = (x>=0)&(x<w)&(y>=0)&(y<h)&(local[:,2]>2.)
    z = np.full((h,w),np.inf,np.float32)
    np.minimum.at(z,(y[mask],x[mask]),local[mask,2])
    z = minimum_filter(z, size=3)
    z[~np.isfinite(z)] = 0.
    return z


def prepare(folder, data, *, max_side=1000.):
    from metric_pose import checked_camera
    allowed = {0}|{i+1 for i,v in enumerate(data["views"]) if v["role"]=="fit"}
    records = []
    for i, view in enumerate([data]+data["views"]):
        if i not in allowed:
            records.append(None)
            continue
        size = tuple(view["size"])
        cam = checked_camera(view["calibration"],size,i,allowed)
        file = "ref_clean.png" if i==0 else view["file"]
        image = cv2.imread(str(folder/file))
        if image is None or image.shape[:2] != size[::-1]:
            raise ValueError("Invalid calibrated fit frame")
        scale = min(1., max_side/max(size))
        dims = tuple(round(k*scale) for k in size)
        rgb = cv2.cvtColor(cv2.resize(image,dims,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        k = cam["k"]
        records.append(dict(r=cam["r"],t=cam["t"],k_full=k,size=size,rgb=rgb,
                            k=np.diag([dims[0]/size[0],dims[1]/size[1],1.])@k,eye=-cam["r"].T@cam["t"]))
    return records


def measure(folder, data):
    records = prepare(folder, data)
    pairs = stereo_pairs(records)
    rows, clouds, colors, by_cam = [], [], [], {}
    for i,j in pairs:
        result = stereo_map(records[i],records[j])
        if result is None:
            continue
        xyz, rgb = result
        for index in (i,j):
            by_cam.setdefault(index,[]).append(xyz)
        # Retain a representative sample rather than letting a close camera
        # dominate all world-space surfaces by its pixel density.
        step = max(1,len(xyz)//110000)
        clouds.append(xyz[::step])
        colors.append(rgb[::step])
        rows.append(dict(pair=[i,j],valid=len(xyz),kept=len(clouds[-1])))
    if not clouds:
        return {},None,None,[]
    depths = {("ref" if i==0 else f"survey_{i-1:02d}"):view_depth(np.concatenate(cloud), records[i])
              for i,cloud in by_cam.items()}
    return depths,np.vstack(clouds),np.vstack(colors),rows


def separate_canopies(bev, data, pose, estimate):
    """Combine elevated, locally variegated foliage, semantic masks and roof exclusions."""
    from projection import region_mask
    rgb = bev["ortho"]
    observed = bev["obs_count"] > 0
    height = bev["ndsm"]
    grid = np.stack([bev["xx"],bev["dsm"],bev["zz"]],axis=-1)
    camera = grid@pose["r_cw"].T + pose["t_cw"]
    projected = camera@estimate["intrinsics"].T
    uv = (projected[:,:,:2]/np.maximum(projected[:,:,2:],.05)).astype(np.float32)
    def lookup(field):
        return cv2.remap(field,uv,None,cv2.INTER_NEAREST)
    depth = lookup(estimate["depth"])*pose["scale_factor"]
    near = (projected[:,:,2]>2.) & (np.abs(depth-projected[:,:,2]) < 2.)
    roof = lookup(region_mask([{**r,"kind":"roof"} for r in data["roofs"]],data["size"],{"roof"})) > 0
    labeled = lookup(region_mask(data["regions"],data["size"],{"tree"})) > 0
    h, s, v = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV).transpose(2,0,1)
    grey = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    variation = cv2.blur(np.abs(grey-cv2.GaussianBlur(grey,(5,5),1.1)),(5,5))
    chroma = ((h < 38) | (h > 166)) & (s > 70) & (v > 49)
    seasonal = cv2.blur((chroma & observed).astype(np.float32),(7,7)) > .29
    summer = cv2.blur(((h>=38)&(h<92)&(s>47)&observed).astype(np.float32),(7,7)) > .34
    elevated = observed & (height>1.5)
    new = (labeled & near) | ((summer | seasonal) & (variation > 5.5))
    new |= ((summer | seasonal) & (height>8.))
    mask = cv2.dilate((new & elevated).astype(np.uint8),np.ones((5,5),np.uint8)) > 0
    mask &= elevated & ~(near & roof)
    bev["veg_mask"] |= mask
    bev["grass_mask"] &= ~mask
    bev["seasonal_mask"] = seasonal & mask
    # Pavement must be wide and continuous. A pale pool deck or a short
    # garden path cannot provide a full-width street axis.
    road = bev["road_prior"]
    marked = lookup(region_mask(data["regions"], data["size"], {"road"})) > 0
    diameter = (max(3,round(3.4/bev["res_m"]))|1)
    core = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)))
    if np.any(marked):
        # Only trace a driving axis through a measured pavement component.
        # Unrelated paths and pool decks retain their surface classification.
        _, labels = cv2.connectedComponents(core)
        candidates = [k for k in np.unique(labels[marked & near]) if k and
                      np.sum((labels==k) & marked & near) * bev["res_m"]**2 > 25.]
        core = np.isin(labels, candidates)
    if (core>0).sum() * bev["res_m"]**2 < 145:
        bev["no_road_axis"] = True
    else:
        bev["road_axis_prior"] = core>0
    return int(mask.sum())


def fuse(folder, data):
    """Fuse only fit-view rays. The input depth remains a separate image for visibility checks."""
    def apply(pose, estimate, focus):
        from reconstruct_from_photo import rasterize_single_view_bev
        depth_maps, xyz, rgb, rows = measure(folder, data)
        if xyz is None:
            raise ValueError("No supported stereo pair. Add close overlapping fit views.")
        primary = depth_maps.get("ref")
        observed = pose["pts_world"].copy()
        if primary is not None:
            d = estimate["depth"]
            # Trust agreement between triangulation and monocular depth,
            # avoiding foreground spill across rectification discontinuities.
            good = (primary>0) & (np.abs(primary-d)<np.maximum(1.,.12*d))
            fixed = np.where(good, primary*.85+d*.15, d).astype(np.float32)
            step = 1 if len(observed)==d.size else 2
            ratio = (fixed[::step,::step]/np.maximum(d[::step,::step],1.e-6)).ravel()
            eye = np.asarray(pose["eye_w"], np.float32)
            observed = eye+(observed-eye)*ratio[:,None]
            pose["pts_world"] = observed
            estimate["depth"] = fixed
        valid = pose["valid_mask_flat"]
        from measured_objects import in_reference_block, fit_canopies
        keep, block = in_reference_block(observed[valid], xyz)
        # Only an already measured facade can use these exterior observations.
        # They may not influence the site block, the road, or initial buildings.
        tags = np.repeat(np.arange(len(rows),dtype=np.int16),[r["kept"] for r in rows])
        perimeter = (~keep & (xyz[:,1] > -.75) & (xyz[:,1] < 12.) &
                     (xyz[:,::2] >= np.asarray(block["min_xz"]) - 12.).all(1) &
                     (xyz[:,::2] <= np.asarray(block["max_xz"]) + 12.).all(1))
        margin = dict(xyz=xyz[perimeter], rgb=rgb[perimeter], pairs=tags[perimeter])
        block["perimeter_samples"] = int(perimeter.sum())
        xyz, rgb = xyz[keep], rgb[keep]
        cloud = np.concatenate((observed[valid],xyz))
        colors = np.concatenate((pose["pts_rgb"][valid],rgb))
        weights = np.concatenate((pose["pts_conf"][valid],np.full(len(xyz),2.,np.float32)))
        bev = rasterize_single_view_bev(cloud, colors, weights, np.ones(len(cloud),bool), center_xz=focus)
        cells = separate_canopies(bev,data,pose,estimate)
        # A roof is stronger evidence than a nearby colour that resembles
        # autumn foliage. Only a direct, triangulated roof observation votes.
        from stereo_roofs import measured_patch
        confirmed = np.zeros_like(bev["ndsm"],np.uint8)
        x0,_,z0,_ = bev["bounds_xz"]
        for idx,v in enumerate([data]+data["views"]):
            if idx and (v["role"]!="fit" or v["provenance"]!="photo"):
                continue
            key = "ref" if idx==0 else f"survey_{idx-1:02d}"
            pose_data = v["calibration"]
            camera = dict(cam_key=key,r_cw=pose_data["rotation"],t_cw=pose_data["translation"],
                          **dict(zip(("fx","fy","cx","cy"),pose_data["intrinsics"])))
            for label in v.get("roofs",[]):
                record = measured_patch(label,camera,depth_maps.get(key))
                if not record or record["score"] < .30:
                    continue
                p = record["points"][:,::2]
                px = np.rint((p-[x0,z0])/bev["res_m"]-.5).astype(int)
                inside = (px[:,0]>=0)&(px[:,1]>=0)&(px[:,0]<confirmed.shape[1])&(px[:,1]<confirmed.shape[0])
                confirmed[px[inside,1],px[inside,0]]=1
        grid = cv2.morphologyEx(confirmed,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        bev["observed_roofs"] = cv2.dilate(grid,np.ones((3,3),np.uint8))>0
        bev["veg_mask"] &= ~bev["observed_roofs"]
        bev["grass_mask"] &= ~bev["observed_roofs"]
        crowns = fit_canopies(bev, data, depth_maps)
        bev["stereo_cloud"] = dict(xyz=xyz,rgb=rgb,pairs=tags[keep],perimeter=margin)
        bev["primary_stereo"] = primary
        from ground_materials import estimate_ground
        estimate_ground(bev, xyz, rgb)
        pose["calibrated"]["stereo"] = dict(pairs=rows, points=len(keep), block=block,
            vegetation_cells=cells, supplemental_tree_cells=crowns,
            coverage={key:round(float(np.mean(v>0)),5) for key,v in depth_maps.items()})
        bev["supplement_depth"] = {k:v for k,v in depth_maps.items() if k!="ref"}
        return bev
    return apply
