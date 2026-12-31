"""Use measured roof profiles nearby as a prior, without replacing a measured slope."""
from __future__ import annotations

def ridge_response(b, img, cam):
    """Look for a sustained light/dark division across a ridge, away from eaves and walls."""
    import numpy as np
    top = np.asarray(b["points_3d"], float)
    if len(top) != 4:
        return 0.
    if np.linalg.norm(top[1]-top[0]) < np.linalg.norm(top[2]-top[1]):
        top = np.roll(top, -1, axis=0)
    # Points at matching fractions of the ridge on each slope.
    a, b1, c, d = top
    along = np.linspace(.18,.82,13)[:,None,None]
    across = np.array([.26,.35,.42,.58,.65,.74])[None,:,None]
    pts = (1.-along)*((1.-across)*a+across*d) + along*((1.-across)*b1+across*c)
    pts[:,:,1] += float(b["ridge_rise"]) * (1. - abs(2.*across[0,:,0]-1))
    p = pts @ np.asarray(cam["r_cw"]).T + np.asarray(cam["t_cw"])
    uv = np.rint((p[:,:,:2] / np.maximum(p[:,:,2:3],.1)) * [cam["fx"],cam["fy"]] + [cam["cx"],cam["cy"]]).astype(int)
    x,y = uv.transpose(2,0,1)
    valid = ((x>=0)&(x<img.shape[1])&(y>=0)&(y<img.shape[0])&(p[:,:,2]>.1)).all(axis=1)
    if valid.sum() < 6:
        return 0.
    lum = img[y[valid],x[valid]].mean(axis=2)
    diffs = np.median(lum[:, :3], axis=1) - np.median(lum[:, 3:], axis=1)
    return float(abs(np.median(diffs)) / max(35, np.median(lum))) if max(np.mean(diffs>0),np.mean(diffs<0))>=.75 else 0.


def patch_support(building, image, camera):
    """Sample a grid on the estimated roof plane so a small bright object cannot set the material."""
    import numpy as np
    top = np.array(building["points_3d"], float)
    if len(top) != 4:
        return None, 0.
    # The initial classifier used the upper envelope when a slope was uncertain.
    if building.get("roof_profile_source") == "estimated":
        top[:, 1] += building["ridge_rise"]
    u, v = np.meshgrid(np.linspace(.17,.83,16), np.linspace(.17,.83,16))
    u, v = u.reshape(-1,1), v.reshape(-1,1)
    world = (1.-u)*((1.-v)*top[0]+v*top[3]) + u*((1.-v)*top[1]+v*top[2])
    p = world @ np.asarray(camera["r_cw"]).T + np.asarray(camera["t_cw"])
    uv = p[:,:2] / np.maximum(p[:,2:3],.1) * [camera["fx"],camera["fy"]] + [camera["cx"],camera["cy"]]
    x, y = np.rint(uv).astype(int).T
    good = (p[:,2] > .1) & (x>=0) & (x<image.shape[1]) & (y>=0) & (y<image.shape[0])
    if good.sum() < 128:
        return None, 0.
    px = np.unique(np.stack([x[good],y[good]], axis=1), axis=0)
    if len(px) < 60:
        return None, 0.
    r,g,b = image[px[:,1],px[:,0]].astype(float).T
    red = (r-g > 17) & (r-b > 25) & (r > 1.22*g)
    blue = (b-r > 25) & (b-g > 8) & (b > 1.30*r)
    if red.mean() >= .5:
        return "terracotta_tile", float(red.mean())
    if blue.mean() >= .5:
        return "corrugated_blue", float(blue.mean())
    return None, 0.


def refine_roofs(spec, image_path):
    import numpy as np
    from PIL import Image
    measured = [b for b in spec["buildings"] if b.get("roof_profile_source") == "depth"]
    flat = sum(b["ridge_rise"] <= .05 for b in measured)
    slate = sum(b["roof_swatch"] == "slate_roof" and b["ridge_rise"] > .05 for b in measured)
    changes = []
    result = dict(depth_profiles=len(measured), measured_flat=flat, measured_slate=slate,
                  adjusted=changes, local_priors={})
    if len(measured)<3:
        return result
    centers = np.array([np.mean(b['points_3d'],axis=0)[::2] for b in measured])
    flat_flags = np.array([b["ridge_rise"]<=.05 for b in measured])
    slate_flags = np.array([b["ridge_rise"]>.05 and b["roof_swatch"]=="slate_roof" for b in measured])
    with Image.open(image_path) as im:
        image = np.array(im.convert("RGB"))
    for b in spec["buildings"]:
        d = np.linalg.norm(centers-np.mean(b['points_3d'],axis=0)[::2],axis=1)
        # Decay individual observations by distance. A change on another street
        # must not determine the type of all weak roofs in a scene.
        weights = 1./(1.+(d/36.)**2)
        prior = (float(weights @ flat_flags)+.35)/(weights.sum()+1.4)
        slate_prior = float(weights @ slate_flags)/(weights.sum()+.4)
        mixed = weights.sum()>=.65 and (weights @ flat_flags)>=.30
        dominant_slate = weights.sum()>=3. and slate_prior>=.80
        max_response = float(np.clip(.34*(prior-.12),0.,.14))
        result["local_priors"][b["id"]] = dict(flat=round(float(prior),4),
            slate=round(float(slate_prior),4),ridge_limit=round(max_response,4))
        color = b["observed_roof_rgb"]
        swatch = b["roof_swatch"]
        strong_color = (max(color)-min(color))/max(1.,max(color)) >= .32
        inferred = b.get("roof_profile_source") == "estimated"
        old = dict(swatch=swatch, height=b["height_m"], rise=b["ridge_rise"])
        material, support = patch_support(b, image, spec["cameras"][0])
        if material and mixed:
            if material != swatch:
                b["roof_swatch"] = material
                if b["ridge_rise"] > .05:
                    b["archetype"] = "gable_red_tile" if material == "terracotta_tile" else "gable_blue_metal"
                changes.append(dict(building=b["id"], before=old, after=material, patch_support=round(support, 4)))
            continue
        if strong_color or (material and support >= .7):
            continue
        response = ridge_response(b, image, spec["cameras"][0])
        if dominant_slate and inferred and swatch in ("terracotta_tile", "corrugated_blue") and b["ridge_rise"] > .05:
            b.update(roof_swatch="slate_roof", archetype="gable_slate_tile")
        elif mixed and swatch != "corrugated_blue" and b["height_source"] == "depth":
            if inferred and b["ridge_rise"] > .05 and response < max_response:
                # The original fallback subtracted an unobserved ridge from the estimated top.
                height = round(b["height_m"] + b["ridge_rise"], 3)
                for point in b["points_3d"]:
                    point[1] = height
                b.update(height_m=height, height_prior_m=height, stories=2 if height >= 5.1 else 1,
                         ridge_rise=0., archetype="flat_parapet", roof_swatch="concrete_roof",
                         has_parapet=True, has_eave_overhang=False, roof_profile_source="context_estimate")
            elif b["ridge_rise"] <= .05 and swatch != "concrete_roof":
                b["roof_swatch"] = "concrete_roof"
            else:
                continue
        else:
            continue
        changes.append(dict(building=b["id"], before=old, after=b["roof_swatch"],
                            contrast=round(response, 4)))
    return result
