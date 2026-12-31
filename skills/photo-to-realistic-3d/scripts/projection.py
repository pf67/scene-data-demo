"""Geometry shared by footprint selection, roof checks and wall measurement. World Y is up."""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def project(xyz, cam):
    view = np.asarray(xyz) @ np.asarray(cam['r_cw']).T + cam['t_cw']
    z = view[..., 2]
    return (view[..., :2]/np.maximum(view[..., 2:3], 1e-6) *
            [cam['fx'], cam['fy']] + [cam['cx'], cam['cy']]), z


def unproject_to_height(pixels, cam, height):
    r = np.asarray(cam["r_cw"])
    eye = -r.T @ np.asarray(cam["t_cw"])
    uv = (np.asarray(pixels)-[cam["cx"], cam["cy"]])/[cam["fx"], cam["fy"]]
    rays = np.column_stack([uv, np.ones(len(uv))]) @ r
    if np.any(np.abs(rays[:, 1]) < .03):
        return None
    z = (height-eye[1])/rays[:, 1]
    if np.min(z) < 1. or np.max(z) > 1500.:
        return None
    return (eye+rays*z[:, None])[:, [0, 2]]


def roof_planes(b, corners=None):
    if corners is None:
        top = np.asarray(b['points_3d'], dtype=float)
        if b.get("roof_xz"):
            top = top.copy()
            top[:,::2] = b["roof_xz"]
    else:
        top = np.column_stack([corners[:, 0], np.full(4, b['points_3d'][0][1]), corners[:, 1]])
    h = b['ridge_rise']
    if h <= .05 or len(top) != 4:
        return [top]
    e = np.linalg.norm(top-np.roll(top, -1, axis=0), axis=1)
    if b.get("ridge_axis", int(e[0]+e[2] < e[1]+e[3])) == 1:
        top = np.roll(top, -1, axis=0)
    a, u, k, d = top
    f = (a+d)*.5 + [0,h,0]
    g = (u+k)*.5 + [0,h,0]
    start,end = b.get("hip_insets_m",(0.,0.))
    axis = (g-f)/np.linalg.norm(g-f)
    f += axis*start
    g -= axis*end
    faces = [np.array([g,f,a,u]), np.array([f,g,k,d])]
    if start:
        faces.append(np.array([a,f,d]))
    if end:
        faces.append(np.array([u,k,g]))
    return faces


def silhouette(b, cam, corners=None):
    polys = []
    for plane in roof_planes(b, corners):
        pix, depth = project(plane, cam)
        if depth.min() < .1:
            return Polygon()
        polys.append(Polygon(pix).buffer(0))
    return unary_union(polys)


def iou(a, b):
    if a.is_empty or b.is_empty or not a.intersects(b):
        return 0.
    overlap = a.intersection(b).area
    return float(overlap/max(a.area+b.area-overlap, 1e-8))


def region_mask(regions, size, kinds):
    import cv2
    mask = np.zeros((size[1], size[0]), np.uint8)
    for item in regions:
        if item["kind"] in kinds and item.get("score", 1.) >= .28:
            cv2.fillPoly(mask, [np.rint(item["polygon"]).astype(np.int32)], 1)
    return mask


def edge_fields(rgb):
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3,3), .85)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    norm = np.maximum(np.hypot(dx, dy), 48.)
    return dx/norm, dy/norm


def edge_support(points, edges):
    """Directional support along a projected perimeter. A single bright edge cannot carry the score."""
    dx, dy = edges
    p = np.asarray(points)
    if len(p) < 3:
        return 0.
    delta = np.roll(p, -1, axis=0)-p
    length = np.linalg.norm(delta, axis=1)
    normal = np.column_stack([-delta[:,1], delta[:,0]]) / np.maximum(1.,length[:,None])
    center = p[:,None,:]+delta[:,None,:]*np.linspace(.06,.94,18)[None,:,None]
    samples = center[:,:,None,:]+normal[:,None,None,:]*np.arange(-1,2)[None,None,:,None]
    x,y = np.rint(samples).astype(int).transpose(3,0,1,2)
    good = (x>=0)&(x<dx.shape[1])&(y>=0)&(y<dx.shape[0])
    x = np.clip(x, 0, dx.shape[1]-1)
    y = np.clip(y, 0, dx.shape[0]-1)
    response = dx[y,x]*normal[:,None,None,0]+dy[y,x]*normal[:,None,None,1]
    aligned = np.max(np.where(good, response**4, 0.), axis=2).mean(axis=1)
    return float(np.mean(aligned))
