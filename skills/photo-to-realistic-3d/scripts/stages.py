"""One stage per process for depth and inspection. Release the accelerator before Blender."""
from __future__ import annotations

import json
import math
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from preflight import engine, runtime, SKILL
from photo3d_geometry import sha


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows may briefly deny an atomic replacement while a progress reader
    # has the current file open. Preserve the complete previous JSON until a
    # rename succeeds. Never fall back to truncating a live status file.
    for attempt in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if attempt == 7 or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(min(.025 * 2 ** attempt, .4))


def event(root, phase, **fields):
    item = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), phase=phase, **fields)
    with (root / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(item, ensure_ascii=False), flush=True)


def execute(command, folder, name, env, timeout=2400):
    with (folder / (name + ".log")).open("w", encoding="utf-8") as log:
        result = subprocess.run([str(s) for s in command], cwd=folder, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    if result.returncode:
        tail = (folder / (name + ".log")).read_text("utf-8", errors="replace")[-1300:]
        raise RuntimeError(f"{name} exited {result.returncode}: {tail}")


def environment(device, threads):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    env.pop("SCENE_VEHICLE_MODEL", None)
    if device == "cpu" or env.get("PHOTO3D_CPU_ONLY")=="1":
        env.update(PHOTO3D_CPU_ONLY="1",PHOTO3D_CPU_THREADS=str(threads),
                   CUDA_VISIBLE_DEVICES="-1",HIP_VISIBLE_DEVICES="-1",ROCR_VISIBLE_DEVICES="-1",
                   OIDN_DEFAULT_DEVICE="CPU",OPENCV_OPENCL_RUNTIME="disabled")
    return env


def matched_observations(photo, given, folder):
    """Accept an offline detector handoff, never substitute annotations from another image."""
    from PIL import Image
    data = json.loads(given.read_text("utf-8-sig"))
    with Image.open(photo) as image:
        size = list(image.size)
        key = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
    if "images" in data:
        record = data["images"].get(key)
        if not record:
            raise ValueError("Vehicle annotations do not match the decoded pixels")
    else:
        if str(data.get("source_sha256", "")).lower() != sha(photo):
            raise ValueError("Detector response is for a different input file")
        record = data
    cars, trees = record.get("cars"), record.get("trees", [])
    if record.get("size") != size or not all(isinstance(rows,list) and len(rows)<=10000 for rows in (cars,trees)):
        raise ValueError("Invalid observation size or count")
    for row in cars + trees:
        if not isinstance(row, list) or len(row) != 5 or not all(
                type(x) in (float, int) and math.isfinite(x) for x in row):
            raise ValueError("Expected finite [left, top, right, bottom, score]")
        x0, y0, x1, y1, score = row
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1] and 0 <= score <= 1):
            raise ValueError("Detector box outside the source image")
    target = folder / "vehicle_observations.json"
    normalized = dict(size=size, cars=cars)
    if "trees" in record:
        normalized["trees"] = trees
    save(target, {"images": {key: normalized}})
    return target


def estimate(folder, args, device, use_detector):
    env = environment(device, args.threads)
    env["PHOTO3D_STEREO_DETAIL"] = getattr(args,"stereo_detail","auto")
    if use_detector:
        env["SCENE_VEHICLE_MODEL"] = str(args.detector)
    from survey import prepare
    prepare(getattr(args, "survey", None), args.photo, folder)
    source = SKILL / "scripts/estimate_scene.py"
    cmd = [sys.executable, "-B", "-u", source, getattr(args, "fit_profile", "balanced"),
           "--photo", args.photo, "--code", args.code,
           "--out-dir", folder, "--skip-blender", "--save-depth", "--all-eligible-cars",
           "--multiview-provider", "none",
           "--pbr-cache", args.pbr or (folder / "pbr_cache")]
    if args.storeys:
        cmd.extend(["--residential-storeys", args.storeys])
    if args.focus_observations:
        cmd.append("--focus-observations")
    if args.observations:
        cmd.extend(["--vehicle-observations", matched_observations(args.photo, args.observations, folder)])
    else:
        cmd.append("--ignore-vehicle-cache")
    execute(cmd, folder, "estimate", env)


def freeze_estimate(folder):
    """Pin only this run's inputs to a local door or eave repair. Never cache a mesh or a render."""
    if not (folder/"survey.json").is_file():
        return None
    data = {name: json.loads((folder/name).read_text("utf8")) for name in ("village_spec.json", "input_evidence.json")}
    files = [p for p in (folder/"swatches").glob("*") if p.is_file()]
    files.extend(p for p in folder.iterdir() if p.is_file() and (
        p.suffix in (".png", ".jpg", ".npz", ".npy") or p.name in ("survey.json","vehicle_observations.json")))
    data['assets'] = {p.relative_to(folder).as_posix():sha(p) for p in files}
    data["from"] = folder.name
    save(folder/"prepared.json",data)
    return folder,sha(folder/"prepared.json")


def reuse_estimate(snapshot,folder):
    origin,digest=snapshot
    if (origin.parent.resolve()!=folder.parent.resolve() or
            sha(origin/"prepared.json")!=digest):
        raise ValueError("Changed or external preparation snapshot")
    data=json.loads((origin/"prepared.json").read_text("utf8"))
    for rel,expected in data["assets"].items():
        path=(origin/rel).resolve()
        if not path.is_relative_to(origin.resolve()) or sha(path)!=expected:
            raise ValueError("Changed preparation asset: "+rel)
        target=folder/rel
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target)
        if sha(target)!=expected:
            raise ValueError("Asset changed during repair: "+rel)
    def rebase(x):
        if isinstance(x,dict):
            return {k:rebase(v) for k,v in x.items()}
        if isinstance(x,list):
            return [rebase(v) for v in x]
        if isinstance(x,str) and x.startswith(str(origin)+os.sep):
            return str(folder)+x[len(str(origin)):]
        return x
    for key in ("village_spec.json","input_evidence.json"):
        save(folder/key,rebase(data[key]))
    event(folder.parent,"reuse_estimate",from_attempt=origin.name,attempt=folder.name,
          prepared_sha256=digest,assets=len(data["assets"]))


def construct(folder, code, threads, device):
    args = [sys.executable, "-B", "-u", Path(__file__).resolve(), "--construct", folder, code, threads]
    execute(args, folder, "construct", environment(device, threads), timeout=10800 if device=="cpu" else 3600)


def build_from_spec(folder, code, threads):
    import numpy as np
    base = runtime() / "tools/blender_village"
    sys.path[:0] = [str(base), str(base.parent / "blender_bridge")]
    from bake_multiview import bake_atlases
    from visual_qc import run_visual_qc

    spec = folder / "village_spec.json"
    blend = folder / "village_master.blend"
    uv = folder / "uv_atlas_map.json"
    probes = folder / "bake_probes.npz"
    depth = np.load(folder / "reference_depth.npy", allow_pickle=False)
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("Invalid reference depth")

    def blender(name, args, load=False):
        cmd = [engine(), "--factory-startup", "--disable-autoexec", "--python-exit-code", 1, "-b", "-t", threads]
        if load:
            cmd.append(blend)
        cmd.extend(["--python", base / (name + ".py"), "--", "--spec", spec, *args])
        execute(cmd, folder, name, os.environ.copy())

    def progress(label):
        event(folder.parent, label, attempt=folder.name)

    progress("model")
    blender("build_village", ["--blend", blend])
    progress("visibility")
    blender("export_bake_buffers", ["--uv-map", uv, "--out", probes], load=True)
    progress("bake")
    stats = bake_atlases(spec_path=spec, uv_map_path=uv, probes_path=probes,
                         out_dir=folder, blend_path=blend, reference_depth_m=depth)
    save(folder / "bake.json", stats)
    if (folder / "survey.json").is_file():
        progress("fit_sun")
        import cv2
        from visual_qc import compute_adaptive_qc_views
        size = compute_adaptive_qc_views(json.loads(spec.read_text("utf8")))[0][1]["res"]
        source = cv2.imread(str(folder/"ref_clean.png"))
        rgb = cv2.resize(source, tuple(size), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        target = folder/"light_reference.npy"
        np.save(target, cv2.GaussianBlur(grey,(5,5),1.)/255., allow_pickle=False)
        try:
            blender("fit_sun", ["--blend", blend], load=True)
        finally:
            target.unlink(missing_ok=True)
    progress("audit_blend")
    run_visual_qc(spec, blend, folder / "qc")
    progress("export")
    blender("export_village", ["--blend", blend, "--output", folder / (code + ".glb"), "--label", code], load=True)


def render(glb, spec, out, settings, device):
    cmd = [engine(), "--factory-startup", "--disable-autoexec", "-b", "-t", settings["threads"],
           "--python-exit-code", "1", "--python", SKILL / "scripts/render_glb.py", "--",
           "--runtime", runtime(), "--glb", glb, "--spec", spec, "--out", out,
           "--device", device, "--width", settings["width"], "--samples", settings["samples"]]
    execute(cmd, out.parent, "inspection", environment(device, settings["threads"]), timeout=7200)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--construct":
        raise SystemExit("Use photo3d.py build")
    build_from_spec(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
