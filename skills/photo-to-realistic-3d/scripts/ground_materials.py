"""World-space paving classes measured from triangulation. No photographic objects are transferred."""
from __future__ import annotations

import cv2
import numpy as np


def estimate_ground(bev, xyz, rgb):
    """Fuse ground observations by surface category, never by copying source pixels."""
    x0,_,z0,_ = bev["bounds_xz"]
    step = bev["res_m"]
    h,w = bev["ndsm"].shape
    px = np.floor((xyz[:,::2]-[x0,z0])/step).astype(int)
    ix,iz = px.T
    inside = (ix>=0)&(ix<w)&(iz>=0)&(iz<h)&(xyz[:,1]<2.4)&(xyz[:,1]>-3.0)
    ix,iz = ix[inside],iz[inside]
    if len(ix)<20:
        return
    # Estimate ground on a local patch. Ignore material samples above the patch,
    # especially tree crowns, roofs, parked vehicles and low side structures.
    low = np.full((h,w), np.inf,np.float32)
    np.minimum.at(low,(iz,ix),xyz[inside,1])
    low = cv2.erode(low,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    keep = (xyz[inside,1]-low[iz,ix])<.50
    ix,iz = ix[keep],iz[keep]
    color = rgb[inside][keep].astype(np.float32)
    r,g,b = color.T
    luma = color.mean(axis=1)
    green = (g>b*1.07)&(g>=.92*r)&(r>b*.80)
    cool = (b>r)&(g<r*1.13)&(g<b*.96)
    neutral = (np.ptp(color, axis=1)<np.maximum(26.,luma*.24))|cool
    # Open sky tints shaded asphalt blue. Limit this correction to dark, near-neutral
    # ground returns. Strongly coloured water, roof tiles and plants stay excluded.
    shade = ((luma>26.) & (luma<104.) & (g>=r*.96) & (b>g*1.07) & (g-r<.71*(b-r)) &
             (b-r<np.minimum(44.,.68*luma)))
    pavement = (neutral | shade) & ~green & (luma>16.) & (luma<245.)
    concrete = pavement & (luma>115.)
    def mass(mask):
        return np.bincount(iz[mask]*w+ix[mask],minlength=h*w).reshape(h,w).astype(np.float32)
    support = mass(np.ones(len(ix),bool))
    def mix(field):
        return cv2.GaussianBlur(field,(0,0),max(.7,.28/step))
    net = mix(support)
    asphalt = mix(mass(pavement))/np.maximum(.01,net)
    bright = mix(mass(concrete))/np.maximum(.01,net)
    weight = np.clip(net*.55,0.,1.) * np.clip((asphalt-.50)*2.8,0.,1.)
    weight[bev["ndsm"]>1.6] = 0.
    # Close only short gaps in a paved surface. A car or plant cannot become a road marking.
    weight = cv2.morphologyEx(weight,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    street = cv2.GaussianBlur(weight,(3,3),.52)
    height = np.where(np.isfinite(low),low,0.)
    bev["paving_classes"] = np.stack([street,bright],axis=2)
    # The low relief on a garden path can resemble a thin hedge in a
    # depth estimate. Require actual vertical support for such shrubs.
    hi = np.zeros((h,w),np.float32)
    np.maximum.at(hi,(px[inside,1],px[inside,0]),xyz[inside,1])
    bev["shrub_support"] = cv2.dilate(np.maximum(0.,hi-height),np.ones((3,3),np.uint8))>.52


def fit_paving(bev, survey, cameras):
    """Transfer ground classes, never image colour, from measured side-view street pixels."""
    from projection import region_mask
    x0, _, z0, _ = bev["bounds_xz"]
    g = np.zeros(bev["ndsm"].shape, np.uint8)
    for view, camera in zip(survey["views"], cameras):
        key = camera["cam_key"]
        labels = view.get("regions", [])
        if (camera.get("holdout") or view["role"] != "fit" or view["provenance"] != "photo" or
                key not in bev.get("supplement_depth", {}) or not any(r["kind"] == "road" for r in labels)):
            continue
        road = region_mask(labels, view["size"], {"road"})
        blocked = region_mask(labels, view["size"], {"car","tree","wall","exclude"})
        depth = bev["supplement_depth"][key]
        y, x = np.where((road > 0) & (blocked == 0) & (depth > 0.))
        if not len(x):
            continue
        rays = np.column_stack([(x-camera["cx"])/camera["fx"], (y-camera["cy"])/camera["fy"], np.ones(len(x))])
        xyz = (rays*depth[y,x,None]-camera["t_cw"])@camera["r_cw"]
        low = xyz[(xyz[:,1]>-3.) & (xyz[:,1]<1.75)]
        u, v = np.floor((low[:,::2]-[x0,z0])/bev["res_m"]).astype(int).T
        keep = (u>=0) & (v>=0) & (u<g.shape[1]) & (v<g.shape[0])
        g[v[keep],u[keep]] = 1
    if not g.any():
        return 0
    patch = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    patch[(bev["ndsm"]>1.25) | bev["veg_mask"] | bev.get("vehicle_mask",False)] = 0
    material = cv2.GaussianBlur(patch.astype(np.float32),(3,3),.68)
    bev["observed_pavement"] = np.maximum(material,bev.get("observed_pavement",0.))
    return int(patch.sum())


def lay_paving(cue, semantic, blend, tiles, asphalt, noise):
    p, light = cue[:,:,0], cue[:,:,1]
    # Keep the roughness and local material scale of the two PBR swatches.
    weight = np.maximum(p, semantic)
    texture = np.clip(asphalt-asphalt.mean(axis=(0,1),keepdims=True),-30.,32.)
    stone = 168.+.65*np.clip(tiles-172.,-44.,44.)+noise[:,:,None]*.30
    tarmac = 83.+texture+noise[:,:,None]*.45+np.float32([-2.,0.,3.])
    mix = np.clip((light-.18)*1.6,0.,1.)[:,:,None]*(1.-semantic[:,:,None]*.9)
    target = tarmac+(stone-tarmac)*mix
    blend += (target-blend)*weight[:,:,None]*.88
    return weight
