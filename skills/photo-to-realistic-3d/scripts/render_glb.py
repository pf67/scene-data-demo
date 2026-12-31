"""Run with background Blender. Only geometry from the delivered GLB enters these frames."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def blender_xyz(xyz):
    x, y, z = xyz
    return Vector((x, -z, y))


def additional_frames(args, scene, camera, digest, selected):
    """Re-use a fixed export under its original lights, changing only the survey camera."""
    from mathutils import Matrix
    from render_policy import still, require_cpu
    sys.path.insert(0,str(args.runtime/"tools/blender_bridge"))
    from blender_bridge_addon import colmap_pose_to_blender_matrix, colmap_intrinsics_to_blender_camera
    records=json.loads(args.camera_plan.read_text("utf8"))
    scene.render.image_settings.file_format="PNG"
    manifest=dict(plan_sha256=hashlib.sha256(args.camera_plan.read_bytes()).hexdigest(),
                  glb_sha256=digest,device=selected,frames=[],samples=args.samples,version=bpy.app.version_string)
    if selected=="CPU":
        manifest["render_policy"]=require_cpu(scene)
    for i,row in enumerate(records["views"]):
        p=row["calibration"]
        fx,fy,cx,cy=p["intrinsics"]
        w,h=row["size"]
        _,_,mat=colmap_pose_to_blender_matrix(p["rotation"],p["translation"])
        camera.matrix_world=Matrix(mat)
        lens=colmap_intrinsics_to_blender_camera(fx,fy,cx,cy,w,h)
        for key in ("sensor_fit","sensor_width","lens","shift_x","shift_y"):
            setattr(camera.data,key,lens[key])
        scene.render.pixel_aspect_x=max(1.,fy/fx)
        scene.render.pixel_aspect_y=max(1.,fx/fy)
        scene.render.resolution_x=args.width
        scene.render.resolution_y=round(h*args.width/w)
        bpy.context.view_layer.update()
        matrix=camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=w,y=h,
                scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y)
        actual=[matrix[0][0]*w/2,matrix[1][1]*h/2,(1.-matrix[0][2])*w/2,(1.+matrix[1][2])*h/2]
        error=max(abs(a-b) for a,b in zip(actual,p["intrinsics"]))
        if error>.25:
            raise ValueError("Independent render lens error exceeds .25 px")
        file=args.out/f"extra-{i:02d}.png"
        if file.exists():
            raise FileExistsError(file)
        scene.render.filepath=str(file)
        still(scene,"additional_view",strict=selected=="CPU")
        manifest["frames"].append(dict(filename=file.name,max_error_px=error,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        (args.out/"views.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


def render(args):
    sys.path.insert(0, str(args.runtime / "tools/blender_village"))
    from render_inspection import inspection_orbit
    from render_policy import cpu_only,configure_cpu,still,require_cpu
    from visual_qc import compute_adaptive_qc_views

    spec = json.loads(args.spec.read_text("utf-8"))
    digest = hashlib.sha256(args.glb.read_bytes()).hexdigest()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb))
    scene = bpy.context.scene
    for ob in list(scene.objects):
        if ob.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(ob, do_unlink=True)
    scene.use_nodes = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.world = bpy.data.worlds.new("Inspection sky")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (.64, .74, .88, 1.)
    fitted = spec.get("photo3d_version", 0) >= 7
    bg.inputs["Strength"].default_value = .30 if fitted else .54
    if fitted and spec.get("sky_fit"):
        sky=spec["sky_fit"]
        if (len(sky["rgb"])!=3 or not all(0.<=n<=1. for n in sky["rgb"]) or
                not .1<=sky["strength"]<=1.25):
            raise ValueError("Invalid fitted sky")
        bg.inputs["Color"].default_value=(*sky["rgb"],1.)
        bg.inputs["Strength"].default_value=sky["strength"]
    sun = bpy.data.lights.new("Inspection sun", type="SUN")
    sun.energy = float(spec["sun_energy"]) if fitted else 4.9
    sun.color = (1., .96, .90)
    sun.angle = math.radians(2.2)
    light = bpy.data.objects.new("Sun", sun)
    scene.collection.objects.link(light)
    az = math.radians(spec["sun_azimuth_deg"] if fitted else 38)
    el = math.radians(spec["sun_elevation_deg"] if fitted else 40)
    direction = blender_xyz([math.cos(el)*math.cos(az), math.sin(el), math.cos(el)*math.sin(az)])
    light.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.engine = "CYCLES"
    selected = "CPU"
    if args.device != "cpu" and not cpu_only():
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
            except (RuntimeError, TypeError):
                continue
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == backend
                selected = backend
                break
    scene.cycles.device = "CPU" if selected == "CPU" else "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.seed = 7
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.transparent_max_bounces = 12
    if selected=="CPU":
        configure_cpu(scene,args.samples)
    scene.render.use_persistent_data = True
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 95
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * .625)
    cam = bpy.data.cameras.new("Audit lens")
    camera = bpy.data.objects.new("Audit camera", cam)
    scene.collection.objects.link(camera)
    scene.camera = camera
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.
    cam.clip_end = 4000
    if args.camera_plan:
        return additional_frames(args,scene,camera,digest,selected)
    frames = list(inspection_orbit(spec, 24))
    for frame in frames:
        frame["lens_mm"] = 36.
    # A completely different camera is used for each close-up, never for a numbered frame.
    qc = dict(compute_adaptive_qc_views(spec))
    for name, key in [("street", "07_street_level.png"), ("top", "08_top_overview.png")]:
        view = qc[key]
        frames.append(dict(filename=name + ".jpg", eye=view["eye"], target=view["target"],
                           lens_mm=24. if name == "street" else 30.))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(glb_sha256=digest, renderer="CYCLES", from_export=True, device=selected,
                    version=bpy.app.version_string, samples=args.samples, width=args.width,
                    height=scene.render.resolution_y, frames=[],
                    sun=[round(math.degrees(az),3),round(math.degrees(el),3),round(sun.energy,3)])
    names = list(range(26))
    if spec.get("sky_fit"):
        manifest["sky_fit"]=spec["sky_fit"]
    if selected=="CPU":
        manifest["render_policy"]=require_cpu(scene)
    # Make the four principal directions available for review as early as possible.
    order = [0, 6, 12, 18, 24, 25]
    for i in order + [n for n in names if n not in order]:
        frame = frames[i]
        cam.lens = frame["lens_mm"]
        camera.location = blender_xyz(frame["eye"])
        camera.rotation_euler = (blender_xyz(frame["target"])-camera.location).to_track_quat("-Z", "Y").to_euler()
        dest = args.out / frame["filename"]
        scene.render.filepath = str(dest)
        still(scene,"glb_inspection",strict=selected=="CPU")
        frame["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        manifest["frames"] = [f for f in frames if f.get("sha256")]
        tmp = args.out / "views.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(args.out / "views.json")
        print("INSPECT", len(manifest["frames"]), frame["filename"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("glb", "spec", "runtime", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--camera-plan", type=Path)
    render(p.parse_args(sys.argv[sys.argv.index("--")+1:]))
