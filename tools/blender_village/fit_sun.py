"""Fit one global sun for every view using low-resolution geometry renders. Never project a source image."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import numpy as np


def direction(azimuth, elevation):
    a, b = math.radians(azimuth),math.radians(elevation)
    return math.cos(b)*math.cos(a),-math.cos(b)*math.sin(a),math.sin(b)


def read_luma(file, size):
    import bpy
    im=bpy.data.images.load(str(file),check_existing=False)
    try:
        # Decode both references as sRGB. Sources are never fed into the rendered scene.
        im.scale(*size)
        pixels=np.empty(np.prod(size)*4,dtype=np.float32)
        im.pixels.foreach_get(pixels)
        rgb=pixels.reshape(size[1],size[0],4)[:,:,:3]
        return np.clip(rgb,0.,1.)**(1./2.2) @ np.array([.299,.587,.114])
    finally:
        bpy.data.images.remove(im)


def scores(y,target):
    a=y-y.mean()
    b=target-target.mean()
    corr=float((a*b).mean()/max(.0001,a.std()*b.std()))
    mae=float(np.abs(y-target).mean())
    return dict(correlation=round(corr,6),mae=round(255.*mae,4),score=round(corr-1.25*mae,6))


def rgb_probe(path, size):
    """Read display RGB on the same small grid, independently of scene materials."""
    import bpy
    image=bpy.data.images.load(str(path),check_existing=False)
    try:
        image.colorspace_settings.name="Non-Color"
        if tuple(image.size)!=tuple(size):
            image.scale(*size)
        pixels=np.empty(size[0]*size[1]*4,np.float32)
        image.pixels.foreach_get(pixels)
        return np.clip(pixels.reshape(size[1],size[0],4)[:,:,:3],0.,1.)*255.
    finally:
        bpy.data.images.remove(image)


def sky_loss(rgb, target):
    """Low-frequency colour error with a penalty for flattening real shadows."""
    weights=np.array([.299,.587,.114],np.float32)
    y,reference=rgb@weights,target@weights
    normalized=scores(y/255.,reference/255.)
    diff=rgb-target
    chroma=float(np.mean(abs(diff-(y-reference)[:,:,None])))
    colour=float(np.mean(abs(diff)))
    total=.55*colour+.45*normalized["mae"]+.35*chroma-55.*normalized["correlation"]
    return dict(rgb_error=round(colour,4),chroma_error=round(chroma,4),
                loss=round(total,5),**normalized)


def preferred_sky(initial,finalists):
    """Only retain a full-resolution improvement with similar spatial contrast."""
    choices=[r for r in finalists if r["mae"]<=initial["mae"]-.50 and
             r["correlation"]>=initial["correlation"]-.021 and
             r["color"]["loss"]<=initial["color"]["loss"]-.35 and
             r["color"]["rgb_error"]<initial["color"]["rgb_error"]]
    return min(choices,key=lambda r:r["color"]["loss"]) if choices else initial


def side_loss(pixels, row):
    """Average medians per wall so a small return can influence the same sky as the front."""
    result=[]
    for item in row["regions"]:
        x,y=np.asarray(item["xy"],int).T
        # Blender exposes rows starting at the bottom, unlike camera observations.
        if (min(x.min(),y.min())<0 or x.max()>=pixels.shape[1] or y.max()>=pixels.shape[0]):
            raise ValueError("Lighting probe outside camera")
        rgb=np.median(pixels[-1-y,x],axis=0)
        delta=rgb-item["rgb"]
        result.append(dict(building=item["building"],edge=item["edge"],level=item["level"],
                           error=round(float(np.mean(abs(delta))),3),bias=round(float(np.mean(delta)),3)))
    return dict(camera=row["camera"],patches=result,error=round(float(np.mean([v["error"]for v in result])),3))


def supported_sky(initial, candidates):
    """Allow cross-view support to decide a close reference tie. One light for all cameras."""
    conventional=preferred_sky(initial,candidates)
    rows=[initial,*candidates]
    if not all(len(r.get("side_checks",[]))>=2 for r in rows):
        return conventional
    def loss(r):
        return float(np.mean([v["error"]for v in r["side_checks"]]))
    eligible=[]
    for item in rows:
        if (item["mae"]>initial["mae"]+.10 or item["correlation"]<initial["correlation"]-.021 or
                item["color"]["rgb_error"]>initial["color"]["rgb_error"]+.05 or
                item["color"]["loss"]>initial["color"]["loss"]+.30):
            continue
        paired=[(a["error"],b["error"])for a,b in zip(initial["side_checks"],item["side_checks"],strict=True)
                if a["camera"]==b["camera"]]
        if (len(paired)==len(initial["side_checks"]) and sum(b+.5<a for a,b in paired)>=2 and
                loss(item)<loss(initial)-1.5 and not any(b>a+5. for a,b in paired)):
            eligible.append(item)
    if not eligible:
        return conventional
    return min([conventional,*eligible],key=lambda r:r["color"]["loss"]+.36*loss(r))


def measure_sides(scene, spec, probes, choices, install):
    """Render just the calibrated fit cameras. Restore the original camera for every later stage."""
    import bpy
    from render_policy import configure_cpu, still
    render=scene.render
    cameras={c["cam_key"]:c for c in spec["cameras"] if c.get("survey_view") and
             c.get("provenance")=="photo" and not c.get("holdout")}
    previous=scene.camera,render.resolution_x,render.resolution_y,render.pixel_aspect_x,render.pixel_aspect_y
    try:
        configure_cpu(scene,4)
        for row in probes:
            key=row["camera"]
            cam=cameras.get(key)
            if not cam or row["image_size"]!=[cam["width"],cam["height"]]:
                raise ValueError("Invalid calibrated sky witness")
            scene.camera=bpy.data.objects["CAM_"+key]
            render.resolution_x,render.resolution_y=row["size"]
            ratio=cam["fy"]/cam["fx"]
            render.pixel_aspect_x,render.pixel_aspect_y=max(1.,ratio),max(1.,1./ratio)
            for candidate in choices:
                install(candidate["sky"])
                still(scene,"sky_side")
                candidate.setdefault("side_checks",[]).append(side_loss(rgb_probe(render.filepath,row["size"]),row))
    finally:
        scene.camera,render.resolution_x,render.resolution_y,render.pixel_aspect_x,render.pixel_aspect_y=previous
        configure_cpu(scene,6)


def sky_fit(scene,folder,reference,selected,size,finalists,spec=None):
    """Keep one light colour and strength for all calibrated photos and the free orbit."""
    from render_policy import configure_cpu,still
    light=scene.world.node_tree.nodes.get("Background")
    if not light:
        raise ValueError("Missing world background")
    render=scene.render
    def install(item):
        light.inputs["Color"].default_value=(*item["rgb"],1.)
        light.inputs["Strength"].default_value=item["strength"]
    base=dict(rgb=[round(float(v),4) for v in light.inputs["Color"].default_value[:3]],
              strength=round(float(light.inputs["Strength"].default_value),4))
    options=[base]
    for rgb in (base["rgb"],[.56,.68,1.],[.42,.63,1.]):
        for strength in (.20,.46,.62,.78,.94):
            options.append(dict(rgb=rgb,strength=strength))
    render.resolution_x,render.resolution_y=size
    configure_cpu(scene,2,denoise=False)
    goal=rgb_probe(folder/"ref_clean.png",size)
    previews=[]
    for item in options:
        install(item)
        still(scene,"sky_search")
        previews.append(dict(sky=item,**sky_loss(rgb_probe(render.filepath,size),goal)))
    ranked=sorted(previews[1:],key=lambda r:r["loss"])
    chosen=[base,ranked[0]["sky"]]
    # A coarse, noisy frame can score a dark sky well on contrast alone.
    # Keep a second hue represented at comparable luminance for the full
    # resolution comparison. Leave the final acceptance criteria unchanged.
    alt=next((r for r in ranked if r["sky"]["rgb"]!=chosen[1]["rgb"]
              and r["mae"]<=previews[0]["mae"] and r["rgb_error"]<=previews[0]["rgb_error"]),None)
    if alt is None:
        alt=next((r for r in ranked if r["sky"]["rgb"]!=chosen[1]["rgb"]),None)
    if alt:
        chosen.append(alt["sky"])
    probes=(spec or {}).get("detail_evidence",{}).get("ambient_probes",[])
    if len(probes)>=2:
        # Keep medium sky strengths represented even if the sunlit reference was decisive.
        for strength in (.46,.62):
            item=dict(rgb=[.56,.68,1.],strength=strength)
            if item not in chosen:
                chosen.append(item)
    # Confirm the lowest coarse photometric error as well as the best
    # contrast-weighted score at each available ambient colour.
    for tint in ([.56,.68,1.],[.42,.63,1.]):
        best=min((r for r in ranked if r["sky"]["rgb"]==tint),key=lambda q:q["mae"])
        if best["sky"] not in chosen:
            chosen.append(best["sky"])
    render.resolution_x,render.resolution_y=reference.shape[1],reference.shape[0]
    configure_cpu(scene,6)
    candidates=[]
    for item in chosen:
        install(item)
        still(scene,"sky_finalist")
        result=dict(azimuth=selected["azimuth"],elevation=selected["elevation"],energy=selected["energy"],
                    sky=item,color=sky_loss(rgb_probe(render.filepath,size),goal),
                    **scores(qc_luma(render.filepath),reference))
        candidates.append(result)
    if len(probes)>=2:
        measure_sides(scene,spec,probes,candidates,install)
    winner=supported_sky(candidates[0],candidates[1:])
    install(winner["sky"])
    finalists.extend(candidates)
    return winner,dict(search=previews,comparison=candidates)


def qc_luma(path):
    """Match the pixel-domain Gaussian luminance check on a full render inside Blender."""
    import bpy
    im = bpy.data.images.load(str(path), check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        data = np.empty(w*h*4, np.float32)
        im.pixels.foreach_get(data)
        rgb = (data.reshape(h, w, 4)[::-1, :, :3]*255.).round()
        lum = np.rint(rgb @ np.float32([.299, .587, .114]))/255.
        kernel = np.exp(-.5*np.arange(-2, 3, dtype=np.float32)**2)
        kernel /= kernel.sum()
        for _ in range(2):
            ext = np.pad(lum, ((0, 0), (2, 2)), mode="reflect")
            lum = sum(weight*ext[:, i:i+lum.shape[1]] for i, weight in enumerate(kernel)).T
        return lum
    finally:
        bpy.data.images.remove(im)


def shortlist(proposals, retry=False):
    """Re-test multiple directions, altitudes and powers; small previews can rank shadows incorrectly."""
    best = max(proposals, key=lambda p: p["score"])
    items = [proposals[0], best, min(proposals, key=lambda p: p["mae"])]
    power = proposals[0]["energy"]
    for altitude in (best["elevation"], min(72, best["elevation"]+5)):
        for gain in ((.75, .90, 1., 1.12) if retry else (.82, 1.)):
            items.append(dict(azimuth=best["azimuth"], elevation=altitude, energy=round(power*gain, 3)))
    if retry:
        items.extend(sorted(proposals, key=lambda p: -p["score"])[:5])
    order = {}
    for p in items:
        angles = {k:p[k] for k in ("azimuth", "elevation", "energy")}
        order.setdefault(tuple(angles.values()), angles)
    return list(order.values())


def fit(spec_file,blend):
    import bpy
    from mathutils import Vector
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from render_policy import cpu_only,configure_cpu,still
    folder=spec_file.parent
    spec=json.loads(spec_file.read_text("utf-8"))
    scene=bpy.context.scene
    sun=bpy.data.objects["Village_Sun"]
    cam=next(c for c in spec["cameras"] if c["source_clip"]=="ref")
    scene.camera=bpy.data.objects["CAM_ref"]
    # Render the same field of view at roughly one third QC resolution.
    res=(max(48,round(420*cam["width"]/max(cam["width"],cam["height"]))),
         max(48,round(420*cam["height"]/max(cam["width"],cam["height"]))))
    ref=read_luma(folder/"ref_clean.png",res)
    r=scene.render
    original=r.filepath,r.resolution_x,r.resolution_y,r.resolution_percentage,r.image_settings.file_format,scene.eevee.taa_render_samples
    ratio=cam["fy"]/cam["fx"]
    r.pixel_aspect_x=max(1.,ratio)
    r.pixel_aspect_y=max(1.,1./ratio)
    r.resolution_x,r.resolution_y=res
    r.resolution_percentage=100
    r.image_settings.file_format="PNG"
    if cpu_only():
        preview_device=configure_cpu(scene,2,denoise=False)
    else:
        scene.eevee.taa_render_samples=4
    proposals=[]
    def install(row):
        sun.data.energy=row["energy"]
        sun.rotation_euler=(-Vector(direction(row["azimuth"],row["elevation"]))).to_track_quat("-Z","Y").to_euler()
    def measure(a,b,energy):
        item=dict(azimuth=round(a%360.,2),elevation=round(b,2),energy=round(energy,3))
        if any(all(old[k]==v for k,v in item.items()) for old in proposals):
            return
        install(item)
        still(scene,"sun_search")
        light=read_luma(r.filepath,res)
        item.update(scores(light,ref))
        proposals.append(item)
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        r.filepath=str(Path(temporary)/"probe.png")
        energy=spec["sun_energy"]
        measure(spec["sun_azimuth_deg"],spec["sun_elevation_deg"],energy)
        for altitude in (23,46):
            for azimuth in range(0,360,45):
                measure(azimuth,altitude,energy)
        best=max(proposals,key=lambda x:x["score"])
        for shift in (-20,0,20):
            for delta in (-9,9):
                measure(best["azimuth"]+shift,best["elevation"]+delta,energy)
        best=max(proposals,key=lambda x:x["score"])
        for h in (best["elevation"], min(69,best["elevation"]+5)):
            for gain in (.75,1.12,1.24):
                measure(best["azimuth"],h,energy*gain)
        reference = np.load(folder/"light_reference.npy", allow_pickle=False)
        r.resolution_x, r.resolution_y = reference.shape[1], reference.shape[0]
        if cpu_only():
            final_device=configure_cpu(scene,6)
        else:
            scene.eevee.taa_render_samples = 24
        finalists = shortlist(proposals, spec["layout_fit"].get("finish_retry", False))
        for row in finalists:
            install(row)
            still(scene,"sun_finalist")
            row.update(scores(qc_luma(r.filepath), reference))
        selected=max((p for p in finalists if p["mae"]<=finalists[0]["mae"]+.05),
                     key=lambda x:x["score"])
        if selected["score"]<finalists[0]["score"]+.008:
            selected=finalists[0]
        install(selected)
        sky=None
        if cpu_only() and spec.get("photo3d_version",0)>=8:
            selected,sky=sky_fit(scene,folder,reference,selected,res,finalists,spec)
            spec["sky_fit"]=selected["sky"]
    r.filepath,r.resolution_x,r.resolution_y,r.resolution_percentage,r.image_settings.file_format,scene.eevee.taa_render_samples=original
    record=dict(resolution=res, initial=finalists[0],selected=selected,probes=proposals,
                qc_size=list(reference.shape[::-1]),full_resolution=finalists)
    if cpu_only():
        record["render_policy"]=dict(search=preview_device,finalists=final_device)
    if sky:
        record["sky_fit"]=sky
    (folder/"sun_fit.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
    spec.update(sun_azimuth_deg=selected["azimuth"],sun_elevation_deg=selected["elevation"],sun_energy=selected["energy"])
    spec_file.write_text(json.dumps(spec,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print("SUN_FIT",finalists[0],selected)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--blend",type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    fit(args.spec,args.blend)
