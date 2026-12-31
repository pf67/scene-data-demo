"""Check calibrated poses against real cross-view tracks. Align depth without changing the measured camera."""
from __future__ import annotations

import math

import cv2
import numpy as np


def checked_camera(record, size, index, allowed):
    """Only accept a Z-up conversion verified against tie points from two other non-test images."""
    from survey import number, point
    if set(record) != {"rotation", "translation", "intrinsics", "tracks"}:
        raise ValueError("Unknown calibrated camera fields")
    w, h = size
    r = np.asarray(record["rotation"], float)
    t = np.asarray(record["translation"], float)
    lens = record["intrinsics"]
    if (r.shape != (3,3) or t.shape != (3,) or not np.isfinite(r).all() or
            not np.isfinite(t).all() or np.linalg.norm(t) > 5000 or
            np.max(np.abs(r.T@r-np.eye(3))) > 1.e-6 or abs(np.linalg.det(r)-1.) > 1.e-6 or
            not isinstance(lens, list) or len(lens) != 4):
        raise ValueError("Invalid metric camera")
    fx, fy = [number(x, .1*max(w,h), 20*max(w,h)) for x in lens[:2]]
    cx, cy = point(lens[2:], size)
    tracks = record["tracks"]
    if not isinstance(tracks, list) or not 12 <= len(tracks) <= 2048:
        raise ValueError("Need at least 12 independent tracks for a calibrated camera")
    uv, xyz = [], []
    for landmark in tracks:
        pair = landmark["pair"]
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(a) is not int for a in pair)
                or pair[0] == pair[1] or index in pair or not set(pair).issubset(allowed)):
            raise ValueError("Track used its own view or an independent holdout")
        uv.append(point(landmark["pixel"], size))
        if len(landmark["world"]) != 3:
            raise ValueError("Expected X,Y,Z")
        xyz.append([number(v,-5000.,5000.) for v in landmark["world"]])
    uv, xyz = np.array(uv), np.array(xyz)
    if len(np.unique(uv.round(1), axis=0)) < .96*len(uv) or len(np.unique(xyz.round(3), axis=0)) < .96*len(xyz):
        raise ValueError("Repeated calibration track")
    k = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    q = (xyz@r.T+t)@k.T
    e = np.linalg.norm(q[:,:2]/np.maximum(q[:,2:],.1)-uv, axis=1)
    limit = max(3., .006*max(size))
    usable = (q[:,2] > .2) & (e <= limit)
    fraction = float(usable.mean())
    if (usable.sum() < 10 or fraction < .75 or
            cv2.contourArea(cv2.convexHull(uv[usable].astype(np.float32))) < .025*w*h):
        raise ValueError(f"Independent camera checks failed for view {index}: {int(usable.sum())} of {len(e)} within {limit:.2f}px")
    report = dict(method="calibrated_tracks", checks=len(e), inliers=int(usable.sum()),
                  fraction=round(fraction, 4), median_px=round(float(np.median(e)), 4),
                  p90_px=round(float(np.percentile(e,90)), 4), max_px=round(float(e.max()), 4))
    return dict(r=r,t=t,k=k,uv=uv[usable],xyz=xyz[usable],depth=q[usable,2],registration=report)


def verify_capture(data):
    allowed = {0} | {i+1 for i,v in enumerate(data["views"]) if v["role"] == "fit"}
    primary = checked_camera(data["calibration"], data["size"], 0, allowed)
    if len(allowed)<3:
        raise ValueError("Need two additional fit photographs")
    for i,v in enumerate(data["views"]):
        if "calibration" not in v or any(k in v for k in ("intrinsics","control","check")):
            raise ValueError("Supply a complete calibrated set or use independent manual controls")
        checked_camera(v["calibration"], v["size"], i+1, allowed)
    return primary


def camera_records(data, folder):
    from blender_bridge_addon import colmap_pose_to_blender_matrix, colmap_intrinsics_to_blender_camera
    allowed = {0} | {i+1 for i,v in enumerate(data["views"]) if v["role"] == "fit"}
    result = []
    for i, row in enumerate(data["views"]):
        cam = checked_camera(row["calibration"], row["size"], i+1, allowed)
        r, t = cam["r"].tolist(), cam["t"].tolist()
        fx, fy, cx, cy = row["calibration"]["intrinsics"]
        w, h = row["size"]
        eye, _, matrix = colmap_pose_to_blender_matrix(r, t)
        holdout = row["role"] == "holdout"
        result.append(dict(cam_key=f"survey_{i:02d}", source_clip="survey", survey_view=True,
                           survey_id=row["id"], provenance=row["provenance"],
                           image_path=str((folder/row["file"]).resolve()), width=w, height=h,
                           fx=fx, fy=fy, cx=cx, cy=cy, r_cw=r, t_cw=t, blender_eye=list(eye),
                           blender_mat4=matrix, blender_intrinsics=colmap_intrinsics_to_blender_camera(fx,fy,cx,cy,w,h),
                           gain_rgb=[1.,1.,1.], watermark_box=[1.,1.], allow_facade_bake=not holdout,
                           holdout=holdout, priority=0. if holdout else 1.6, registration=cam["registration"]))
    return result


def calibrated_depth(raw, cam):
    """Robustly fit the metric inverse-depth scale. Reject unstable calibration or unsupported extrapolation."""
    uv, observed = cam["uv"], cam["depth"]
    depth = cv2.remap(raw.astype(np.float32), uv[:,0].astype(np.float32),uv[:,1].astype(np.float32),
                      cv2.INTER_LINEAR).ravel()
    ok = np.isfinite(depth) & (depth > 1.e-6) & (observed > 2.)
    if ok.sum() < 10:
        raise ValueError("Too few valid depth anchors")
    depth, observed, uv = depth[ok], observed[ok], uv[ok]
    x = 1./depth
    y = 1./observed
    keep = np.ones(len(x),bool)
    a, b = np.median(y/x), 0.
    if np.ptp(np.percentile(y,[10,90])) > .16*np.median(y):
        for _ in range(5):
            alpha, bias = np.linalg.lstsq(np.column_stack([x[keep], np.ones(keep.sum())]),
                                          y[keep],rcond=None)[0]
            if alpha <= 0 or abs(bias) > .6*np.median(y):
                break
            a, b = float(alpha), float(bias)
            error = np.abs((a*x+b)/y-1.)
            keep = error <= max(.03, 3.*np.median(error))
            if keep.sum() < 10:
                break
    relative = np.abs(1./np.maximum(a*x+b, .0001)/observed-1.)
    if np.median(relative) > .16:
        raise ValueError("Metric depth does not agree with measured camera tracks")
    predicted = 1./np.maximum(a/np.maximum(raw,1e-6)+b, 1./1500.)
    predicted = np.where(np.isfinite(raw)&(raw>0), predicted, 0.).astype(np.float32)
    record = dict(scale=float(a), offset=float(b), anchors=len(uv),
                  median_relative_error=round(float(np.median(relative)), 5),
                  p90_relative_error=round(float(np.percentile(relative,90)), 5))
    return predicted, record


def fit_pose(data):
    from blender_bridge_addon import colmap_pose_to_blender_matrix, colmap_intrinsics_to_blender_camera
    cam = verify_capture(data)
    def calibrate(estimate):
        depth, stats = calibrated_depth(estimate["depth"], cam)
        h, w = depth.shape
        if (w,h) != tuple(data["size"]):
            raise ValueError("Calibrated camera requires original rectified image dimensions")
        k, r, t = cam["k"], cam["r"], cam["t"]
        fx, fy, cx, cy = k[0,0], k[1,1], k[0,2], k[1,2]
        eye = -r.T@t
        if eye[1] <= 4. or r[2,1] >= -.12:
            raise ValueError("Calibrated reference must look down from above the block")
        estimate.update(intrinsics=k,depth=depth)
        step = 2 if max(h,w) > 1100 else 1
        y,x = np.mgrid[0:h:step,0:w:step]
        d = depth[::step,::step]
        grid = np.stack([(x-cx)/fx*d,(y-cy)/fy*d,d], axis=2)
        xyz = (grid.reshape(-1,3)-t) @ r
        valid = (d > 2.) & (d < 1500.) & np.isfinite(d)
        conf = estimate["conf"]
        weights = np.ones(d.shape, np.float32) if conf is None else conf[::step,::step]
        beye, _, mat = colmap_pose_to_blender_matrix(r.tolist(),t.tolist())
        return dict(r_cw=r,t_cw=t,eye_w=eye,fov_y_deg=math.degrees(2.*math.atan(h/(2.*fy))),
                    pitch_deg=math.degrees(math.asin(-r[2,1])), blender_eye=list(beye),blender_mat4=mat,
                    blender_intrinsics=colmap_intrinsics_to_blender_camera(fx,fy,cx,cy,w,h),
                    scale_factor=1.,scale_relief=1.,scale_car=None,relief_p90_raw=float(np.percentile(xyz[:,1],90)),
                    pts_world=xyz.astype(np.float32),pts_rgb=estimate["rgb_u8"][::step,::step].reshape(-1,3),
                    pts_conf=weights.reshape(-1).astype(np.float32),valid_mask_flat=valid.ravel(),
                    calibrated=dict(registration=cam["registration"],depth_fit=stats))
    return calibrate
