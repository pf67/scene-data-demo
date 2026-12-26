"""Add a calibrated, occlusion-tested source camera to an audited Blender export."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "builder"))
from geometry import Camera
from mesh import Glb
from photo_projectors import DEPTH_ERROR_RANGE, visibility_image
from video_surfaces import array


def _opaque_triangles(glb: Glb) -> np.ndarray:
    """build_village creates world-space geometry. Don't occlude streets with leaf cards."""
    doc = glb.doc
    chunks = []
    for node_id in doc["scenes"][doc["scene"]]["nodes"]:
        node = doc["nodes"][node_id]
        if any(field in node for field in ("matrix", "translation", "rotation", "scale", "children")):
            raise ValueError("Expected a flat, world-space Blender village export")
        if "mesh" not in node:
            continue
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            mat = doc["materials"][prim["material"]]
            if mat.get("alphaMode", "OPAQUE") != "OPAQUE" or prim.get("mode", 4) != 4:
                continue
            points = array(glb, prim["attributes"]["POSITION"])
            if "indices" in prim:
                points = points[array(glb, prim["indices"]).ravel()]
            chunks.append(points.reshape(-1, 3, 3))
    return np.concatenate(chunks)


def embed_reference(path: Path, spec: dict, depth_m: np.ndarray | None) -> dict:
    """Use the exported triangles for visibility and measured depth for off-axis confidence."""
    ref = next(c for c in spec["cameras"] if c["source_clip"] == "ref")
    w, h = ref["width"], ref["height"]
    fx, fy, cx, cy = (float(ref[key]) for key in ("fx", "fy", "cx", "cy"))
    camera = Camera("ref", np.array([w, h]), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
                    np.asarray(ref["r_cw"]), np.asarray(ref["t_cw"]))
    # The full village pipeline also has an inpainted working copy for
    # extracting swatches. Keep the intact original for the reference view.
    source = Path(spec["source_image"])
    if not source.is_absolute():
        source = Path(__file__).resolve().parents[2] / source
    with Image.open(source) as im:
        if im.size != (w, h):
            raise ValueError("Reference photograph and calibration sizes disagree")
        photo = im.convert("RGB")
    glb = Glb({})
    with path.open("rb") as fh:
        magic, version, size, meta_size, kind = struct.unpack("<4sIII4s", fh.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError("Expected a complete GLB 2.0")
        glb.doc = json.loads(fh.read(meta_size))
        binary_size, kind = struct.unpack("<I4s", fh.read(8))
        if kind != b"BIN\0" or binary_size + meta_size + 28 != size:
            raise ValueError("Expected a single embedded binary buffer")
        glb.blob = bytearray(fh.read(binary_size))
    extras = glb.doc["scenes"][glb.doc["scene"]].setdefault("extras", {})
    if "photo_projectors" in extras:
        raise ValueError("Run on a fresh Blender export to avoid embedding duplicate photographs")
    baked = visibility_image(camera, _opaque_triangles(glb), longest=2048, reference_depth=depth_m)
    if baked is None:
        raise ValueError("The reference camera does not see the exported mesh")
    depth, units = baked
    # Cap the source texture on very large inputs while retaining the original intrinsics.
    photo.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    record = {
        "source": camera.source, "texture": glb.texture(photo, lossless=True),
        "size": [w, h], "eye": camera.eye.tolist(), "rotation": camera.r.ravel().tolist(),
        "intrinsics": [fx, fy, cx, cy], "depthTexture": glb.texture(depth, lossless=True),
        "depthSize": list(depth.size), "depthScale": units,
        "depthErrorRange": DEPTH_ERROR_RANGE if depth_m is not None else 0.,
    }
    distance = max(1., np.linalg.norm(np.asarray(spec["camera"]["target"]) - camera.eye))
    extras.update(
        camera_position=record["eye"], camera_target=(camera.eye + camera.r[2] * distance).tolist(),
        camera_up=(-camera.r[1]).tolist(), camera_fov=math.degrees(2 * math.atan(h / (2 * fy))),
        reference_size=[w, h], principal=[cx / w, cy / h], focal_ratio=fx / fy,
        photo_projectors={"version": 1, "cameras": [record]},
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        glb.write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    valid = np.any(np.asarray(depth)[:, :, :2], axis=2)
    return {"depthSize": record["depthSize"], "photoSize": list(photo.size),
            "depthCoverage": round(float(valid.mean()), 5), "depthPrior": depth_m is not None}
