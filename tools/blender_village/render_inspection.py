"""Render an equally spaced inspection orbit of a built village in Blender."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def inspection_orbit(spec, count=24):
    if count < 4 or count > 120 or count % 4:
        raise ValueError("Choose a multiple of four from 4 to 120")
    camera = spec["camera"]
    front = np.subtract(camera["position"], camera["target"])
    azimuth = math.atan2(front[0], front[2])
    target = np.array(camera["target"], dtype=float)
    target[1] = 2.8
    # Inspect the main street at a more useful scale than fitting all of
    # the inferred outskirts. Hold field of view, pitch and distance fixed.
    radius = float(np.clip(np.linalg.norm(front) * .57, 62., 105.))
    for index in range(count):
        angle = index * 360 / count
        theta = azimuth + math.radians(angle)
        eye = target + radius * np.array([math.sin(theta), .53, math.cos(theta)])
        yield dict(degrees=angle, eye=eye.tolist(), target=target.tolist(),
                   filename=f"view_{index:03d}.jpg")


def render(directory, spec, count, samples):
    import bpy
    from mathutils import Vector
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from render_policy import cpu_only,configure_cpu,still

    scene = bpy.context.scene
    settings = bpy.context.preferences.addons["cycles"].preferences
    scene.render.engine = "CYCLES"
    if cpu_only():
        configure_cpu(scene,samples)
    for backend in (() if cpu_only() else ("OPTIX", "CUDA", "HIP", "METAL")):
        try:
            settings.compute_device_type = backend
            settings.refresh_devices()
        except (TypeError, RuntimeError):
            continue
        if any(device.type == backend for device in settings.devices):
            for device in settings.devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            break
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.transparent_max_bounces = 12
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = 1440, 900
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 95
    scene.render.film_transparent = False
    # Preserve the authored sun; diffuse light bounces in the same geometry
    # as the production model. No compositor, backdrop or source photograph.
    scene.use_nodes = False
    if scene.world and scene.world.use_nodes:
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Strength"].default_value = .54
    cam_data = bpy.data.cameras.new("Inspection")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.lens = 36
    camera = bpy.data.objects.new("Inspection", cam_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    directory.mkdir(exist_ok=True, parents=True)
    frames = list(inspection_orbit(spec, count))
    for frame in frames:
        x, y, z = frame["eye"]
        tx, ty, tz = frame["target"]
        camera.location = (x, -z, y)
        direction = Vector((tx, -tz, ty)) - camera.location
        camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(directory / frame["filename"])
        still(scene,"inspection")
    (directory / "views.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    render(args.output.resolve(), json.loads(args.spec.read_text("utf-8")), args.count, args.samples)
