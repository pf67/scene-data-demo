"""Occlusion-aware dominant-view facade projection, CC0 PBR weathering baker & Blender material linker."""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
    from PIL import Image  # type: ignore
except ImportError:
    cv2 = None  # type: ignore
    Image = None  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/blender_bridge")]

from bridge_client import run_blender_script  # noqa: E402


TILE_WORLD_METERS: dict[str, float] = {
    "plaster_white": 4.4,
    "plaster_warm": 4.4,
    "plaster_grey": 4.4,
    "red_brick": 3.0,
    "concrete_roof": 4.8,
    "corrugated_silver": 1.15,
    "corrugated_blue": 1.15,
    # The scan contains 23 pans across. A 1.85 m repeat made them only
    # 8 cm wide and aliased to metre-wide bands on long terraces.
    "terracotta_tile": 4.1,
    "slate_roof": 4.1,
}

BUILDING_SWATCH_KEYS = tuple(TILE_WORLD_METERS.keys())


def sample_tiled_swatch(
    swatch_img: np.ndarray,
    u_meters: np.ndarray,
    v_meters: np.ndarray,
    tile_meters: float,
) -> np.ndarray:
    """Bilinearly sample a tileable swatch texture using exact metric coordinates."""
    sh, sw = swatch_img.shape[:2]
    px = np.mod(u_meters / tile_meters * sw, sw).astype(np.float32)
    py = np.mod(v_meters / tile_meters * sh, sh).astype(np.float32)
    return cv2.remap(swatch_img, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _filtered_maps(swatch: dict, width_px: float, height_px: float, cache: dict) -> dict:
    """Pre-filter all PBR channels for the actual, often anisotropic UV footprint."""
    # A narrow roof chart may have 30 px/m across, but only 10 px/m along
    # the ridge. Filter those axes independently before repeating the scan.
    w, h = (2 ** max(2, int(np.rint(np.log2(max(v, 1.))))) for v in (width_px, height_px))
    key = id(swatch), w, h
    if key not in cache:
        cache[key] = {
            channel: cv2.resize(src, (min(w, src.shape[1]), min(h, src.shape[0])), interpolation=cv2.INTER_AREA)
            if w < src.shape[1] or h < src.shape[0] else src
            for channel, src in swatch.items()
        }
    return cache[key]


def _variation(shape, width_m, height_m, spacing_x, spacing_y, rng):
    """Smooth variation at a metric scale, independent of atlas resolution."""
    h, w = shape
    cells = (max(2, round(height_m / spacing_y)), max(2, round(width_m / spacing_x)))
    samples = rng.uniform(-1., 1., cells).astype(np.float32)
    return cv2.resize(samples, (w, h), interpolation=cv2.INTER_CUBIC)


def surface_material(swatch: dict, name: str, u_m, v_m, width_m, height_m, seed: int, cache: dict):
    """Sample co-registered colour, tangent normal and roughness without tiling noise."""
    h, w = u_m.shape
    tile = TILE_WORLD_METERS.get(name, 4.4)
    maps = _filtered_maps(swatch, w * tile / width_m, h * tile / height_m, cache)
    rng = np.random.default_rng(seed)
    shift_u, shift_v = rng.uniform(0., tile, 2)
    u, v = u_m + float(shift_u), v_m + float(shift_v)
    patina = _variation((h, w), width_m, height_m, 2.3, 1.6, rng)
    grain = _variation((h, w), width_m, height_m, .34, .31, rng)
    masonry = name.startswith("plaster") or name == "concrete_roof"
    if masonry:
        # Warping only amorphous surfaces preserves straight brick courses,
        # metal seams and rows of tiles. Every map sees the same displacement.
        u += .22 * patina
        v += .16 * _variation((h, w), width_m, height_m, 1.9, 2.1, rng)
    alb, normal, roughness = (sample_tiled_swatch(maps[k], u, v, tile)
                              for k in ("albedo", "normal", "roughness"))
    if masonry:
        # Coarse clouding is the most visible repeat in a plaster scan.
        # Keep the real pores and irregularities and replace only that band.
        sigma_x = max(.7, .30 * w / width_m)
        sigma_y = max(.7, .30 * h / height_m)
        low = cv2.GaussianBlur(alb, (0, 0), sigma_x, sigmaY=sigma_y)
        alb = alb - .70 * (low - alb.mean(axis=(0, 1)))
    coat = (patina * .065 + grain * .038) * (1. if masonry else .75)
    alb *= 1. + coat[..., None]
    roughness += coat * 105.
    # Averaging an encoded normal shortens it. Renormalize before JPEG
    # encoding so highlights don't turn into dark stripes at oblique views.
    normal -= 127.5
    normal *= 127.5 / np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1.)
    return alb, normal + 127.5, roughness


def apply_uv_gutter_padding(atlas_img: np.ndarray, mask: np.ndarray, rect_px: list[int], pad_px: int = 5) -> None:
    """Copy the closest painted texel, including dark pixels and signed normals."""
    rx0, ry0, rx1, ry1 = rect_px
    ah, aw = atlas_img.shape[:2]
    px0 = max(0, rx0 - pad_px)
    py0 = max(0, ry0 - pad_px)
    px1 = min(aw, rx1 + pad_px)
    py1 = min(ah, ry1 + pad_px)
    sub = atlas_img[py0:py1, px0:px1]
    sub_mask = mask[py0:py1, px0:px1]
    inside = mask[ry0:ry1, rx0:rx1]
    if sub_mask.all() or not inside.any():
        return
    if inside.all():
        # Most charts are rectangles. Do not let a bright empty background
        # win a channel-wise dilation and produce light seams under mipmapping.
        padded = cv2.copyMakeBorder(
            atlas_img[ry0:ry1, rx0:rx1], ry0 - py0, py1 - ry1, rx0 - px0, px1 - rx1,
            cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED,
        )
        np.copyto(sub, padded, where=~sub_mask[..., None] if sub.ndim == 3 else ~sub_mask)
        return
    painted = np.zeros_like(sub_mask)
    painted[ry0 - py0:ry1 - py0, rx0 - px0:rx1 - px0] = inside
    dist, labels = cv2.distanceTransformWithLabels(
        (~painted).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    fill = (~sub_mask) & (dist <= pad_px)
    sub[fill] = sub[painted][labels[fill] - 1]


def composite_photo_roof(
    fallback: np.ndarray,
    photo: np.ndarray,
    confidence: np.ndarray,
    interior: np.ndarray,
    roof_color: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer only roof-colored evidence, retaining PBR microtexture for close views."""
    # A visibility ray can miss a tree or pole if it wasn't reconstructed.
    # Reject foliage and foreign materials before filtering to avoid a color halo.
    luma = photo.mean(axis=2)
    chroma = photo - luma[..., None]
    expected = np.asarray(roof_color, np.float32)
    delta = np.abs(chroma - (expected - expected.mean())).max(axis=2)
    green = photo[:, :, 1] - 0.5 * (photo[:, :, 0] + photo[:, :, 2])
    valid = (
        interior & (confidence > 0.0) & (green < 12.0) & (delta < 36.0)
        & (luma > 24.0) & (luma < 242.0) & (np.abs(luma - expected.mean()) < 82.0)
    )
    empty = np.zeros_like(confidence)
    if valid.sum() < max(12, interior.sum() * 0.08):
        return fallback, empty
    median = np.median(luma[valid])
    # Trim bright vehicles and dark openings even when neutral in colour.
    mad = float(np.median(np.abs(luma[valid] - median)))
    valid &= np.abs(luma - median) < np.clip(3.5 * mad, 32., 48.)
    # Distance is measured *inside* the visible region. No value from a
    # rejected texel or hidden slope contributes to any neighboring sample.
    distance = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    weight = confidence * np.clip((distance - 0.5) / 3.5, 0.0, 1.0)
    weight *= np.clip((36.0 - delta) / 14.0, 0.0, 1.0)
    if not weight.any():
        return fallback, empty
    blur_w = cv2.GaussianBlur(weight, (0, 0), 1.6)
    local = cv2.GaussianBlur(photo * weight[..., None], (0, 0), 1.6) / np.maximum(blur_w[..., None], 1e-5)
    # Preserve measured roof features at the camera's sampling bandwidth.
    # Attenuate broad exposure changes so sun/shadow are not applied twice.
    detail = np.clip(photo - local, -26.0, 26.0)
    grain = fallback - cv2.GaussianBlur(fallback, (0, 0), 1.3)
    measured = photo + 0.22 * detail + 0.42 * np.clip(grain, -28.0, 28.0)
    # Equalise broad luminance on both sides of the mask. Otherwise every
    # partially visible patch of sunlit slate looks like a pale rectangle.
    sigma = max(3., min(interior.shape) * .08)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma)
    difference = (luma - fallback.mean(axis=2)) * weight
    drift = cv2.GaussianBlur(difference, (0, 0), sigma) / np.maximum(mass, 1.e-5)
    measured -= (.93 * drift)[..., None]
    alpha = 0.86 * weight
    return fallback + (np.clip(measured, 12.0, 245.0) - fallback) * alpha[..., None], alpha


def _weathering_multiplier(u_m: np.ndarray, v_m: np.ndarray, v_len_m: float, seed: int) -> np.ndarray:
    """Compute subtle top-down rain-drip and bottom-up warm dust/damp RGB multiplier."""
    rh, rw = u_m.shape
    rng = np.random.default_rng(seed)
    width_m = float(u_m.max() + u_m.min())
    streaks = _variation((rh, rw), width_m, v_len_m, .18, 2., rng)
    top_drip = 1.0 - (.105 + .076 * streaks) * np.exp(-np.maximum(v_m, 0.0) / 0.75)
    # Bottom plinth splash: gentle 8% darkening + slightly warmer ochre hue bias near ground
    dist_ground = np.maximum(v_len_m - v_m, 0.0)
    splash = _variation((rh, rw), width_m, v_len_m, .68, .28, rng)
    bot_profile = (.81 + .39 * splash) * np.exp(-dist_ground / .58)
    bot_luma = 1.0 - 0.16 * bot_profile
    warm_bias = np.stack(
        [1.0 + 0.04 * bot_profile, 1.0 + 0.01 * bot_profile, 1.0 - 0.04 * bot_profile],
        axis=-1,
    )
    h_u = np.linspace(-1.0, 1.0, rw, dtype=np.float32)[None, :]
    corner_fade = 1.0 - 0.03 * (h_u ** 4)
    mul_rgb = (top_drip * bot_luma * corner_fade)[:, :, None] * warm_bias
    return np.clip(mul_rgb, 0.72, 1.04).astype(np.float32)


def _apply_wall_weathering(comp: np.ndarray, u_m: np.ndarray, v_m: np.ndarray, v_len_m: float, seed: int) -> np.ndarray:
    """Apply subtle RGB wall weathering plus warm earthy plinth dust splash without muddy charcoal darkening."""
    mul_rgb = _weathering_multiplier(u_m, v_m, v_len_m, seed=seed)
    dist_ground = np.maximum(v_len_m - v_m, 0.0)
    dust_w = (.10 * np.exp(-dist_ground / .42))[:, :, None]
    dust_rgb = np.array([178.0, 162.0, 138.0], dtype=np.float32)[None, None, :]
    out = comp * mul_rgb
    return out * (1.0 - dust_w) + dust_rgb * dust_w


def _wall_gain(fallback, photo, confidence, interior):
    """Extract a robust paint colour, never a silhouette of an opening or a vehicle."""
    if not interior.any():
        return None
    # Sample only the rectified chart interior. Photometric consistency alone
    # must not admit occluded pixels filled by the fallback PBR material.
    mask = cv2.erode(interior.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    luma = photo.mean(axis=2)
    green = 2 * photo[..., 1] - photo[..., 0] - photo[..., 2]
    slate = (photo[..., 2] - photo[..., 0] > 6) & (luma < 135.)
    good = mask & (confidence >= .28) & (luma >= 64) & (luma <= 238) & (green <= 12.) & ~slate
    good &= np.abs(photo - fallback).mean(axis=2) < 58.
    if good.sum() < max(12., .22 * interior.sum()):
        return None
    pixels = photo[good]
    median = np.median(pixels, axis=0)
    core = np.max(np.abs(pixels - median), axis=1) <= 24.
    if core.sum() < max(12., .52 * len(pixels)):
        return None
    paint = np.median(pixels[core], axis=0)
    reference = np.maximum(np.median(fallback[good][core], axis=0), 20.)
    # Attenuate lighting differences while retaining warmer or cooler paint.
    ratio = np.clip(paint / reference, .74, 1.26)
    return 1. + .48 * (ratio - 1.)


def composite_novel_facade(
    fallback_alb: np.ndarray,
    obs_rgb: np.ndarray,
    obs_alpha: np.ndarray,
    face_mask: np.ndarray,
    interior: np.ndarray,
    tg: np.ndarray,
    ao_up: np.ndarray,
    u_m: np.ndarray,
    v_m: np.ndarray,
    v_len_m: float,
    seed: int,
    *,
    palette: dict | None = None,
    material_key: tuple | None = None,
) -> tuple[np.ndarray, bool]:
    """Transfer only clean wall pigment. Three-dimensional openings supply the detail."""
    gain = None
    if obs_alpha.any():
        support = interior & (face_mask > 0) & (tg > .05) & (tg < .95)
        gain = _wall_gain(fallback_alb, obs_rgb, obs_alpha, support)
    measured = gain is not None
    if palette is not None and material_key is not None:
        # Trusted source faces are processed before registered synthetic views.
        if measured:
            palette.setdefault(material_key, gain)
        gain = palette.get(material_key)
    colour = fallback_alb if gain is None else fallback_alb * gain
    comp = _apply_wall_weathering(colour, u_m, v_m, v_len_m, seed=seed)
    return comp * (.60 + .40 * ao_up[..., None]), measured


def bake_atlases(
    *,
    spec_path: Path,
    uv_map_path: Path,
    probes_path: Path,
    out_dir: Path,
    blend_path: Path,
    reference_depth_m: np.ndarray | None = None,
) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    uv_map = json.loads(uv_map_path.read_text(encoding="utf-8"))
    probes = np.load(probes_path)
    vis_all = probes["vis"]
    ao_all = probes["ao"]

    atlas_size = int(uv_map["atlas_size"])
    num_atlases = int(uv_map["atlases"])
    faces = uv_map["faces"]
    cameras = spec["cameras"]

    cam_images: list[np.ndarray] = []
    cam_r: list[np.ndarray] = []
    cam_t: list[np.ndarray] = []
    cam_eye: list[np.ndarray] = []
    cam_k: list[tuple[float, float, float, float, int, int]] = []
    cam_pri: list[float] = []
    cam_wm: list[list[float]] = []
    cam_is_ref: list[bool] = []
    cam_allow_facade: list[bool] = []

    ref_cam_idx = 0
    # Keep the original probe indices when omitting unregistered video
    # frames. Loading every frame wastes several hundred MB per scene.
    camera_indices = [i for i, c in enumerate(cameras)
                      if c["source_clip"] == "ref" or c.get("allow_facade_bake", False)]
    for idx, probe_idx in enumerate(camera_indices):
        c = cameras[probe_idx]
        bgr = cv2.imread(c["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Camera image missing: {c['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * np.asarray(c["gain_rgb"], dtype=np.float32)
        np.clip(rgb, 0.0, 255.0, out=rgb)
        cam_images.append(rgb)
        r = np.asarray(c["r_cw"], dtype=np.float64)
        t = np.asarray(c["t_cw"], dtype=np.float64)
        cam_r.append(r)
        cam_t.append(t)
        cam_eye.append(-r.T @ t)
        cam_k.append((float(c["fx"]), float(c["fy"]), float(c["cx"]), float(c["cy"]), int(c["width"]), int(c["height"])))
        cam_pri.append(float(c["priority"]))
        cam_wm.append(c["watermark_box"])
        src = str(c["source_clip"])
        is_ref_src = src == "ref"
        cam_is_ref.append(is_ref_src)
        cam_allow_facade.append(bool(c.get("allow_facade_bake", False)))
        if is_ref_src:
            ref_cam_idx = idx
    has_allow_facade = any(cam_allow_facade)
    if reference_depth_m is not None and any(cam_is_ref):
        w, h = cam_k[ref_cam_idx][-2:]
        reference_depth_m = cv2.resize(reference_depth_m.astype(np.float32), (w, h),
                                       interpolation=cv2.INTER_NEAREST)

    swatches: dict[str, dict[str, np.ndarray]] = {}
    for sname in BUILDING_SWATCH_KEYS:
        spaths = spec["swatches"].get(sname)
        if not spaths:
            continue
        swatches[sname] = {
            "albedo": np.asarray(Image.open(spaths["albedo"]).convert("RGB"), dtype=np.float32),
            "normal": np.asarray(Image.open(spaths["normal"]).convert("RGB"), dtype=np.float32),
            "roughness": np.asarray(Image.open(spaths["roughness"]).convert("L"), dtype=np.float32),
        }

    albedos = [np.full((atlas_size, atlas_size, 3), 156, dtype=np.uint8) for _ in range(num_atlases)]
    normals = [np.full((atlas_size, atlas_size, 3), (128, 128, 255), dtype=np.uint8) for _ in range(num_atlases)]
    roughs = [np.full((atlas_size, atlas_size), 216, dtype=np.uint8) for _ in range(num_atlases)]
    masks = [np.zeros((atlas_size, atlas_size), dtype=bool) for _ in range(num_atlases)]

    total_obs_weight = 0.0
    total_faces = 0
    photo_facade_faces = 0
    photo_roof_faces = 0
    shared_wall_faces = 0
    palette = {}
    filtered = {}
    wall_min_cos = float(uv_map.get("photo_facade_min_cos", spec.get("photo_facade_min_cos", 0.40)))
    ref_dist_scale = float(uv_map.get("photo_facade_ref_dist", spec.get("photo_facade_ref_dist", 58.0)))
    max_dist_clip = max(220.0, ref_dist_scale * 4.0)

    # Prefer the best observed facade on each building, then carry its paint
    # colour around corners onto walls of the same material. Keep probe IDs.
    order = {"photo_facade": 0, "novel_facade": 1}
    for fi, face in sorted(enumerate(faces), key=lambda pair: (
        order.get(pair[1].get("bake_mode"), 2), -float(pair[1].get("photo_wall_score", 0.))
    )):
        aidx = int(face["atlas_idx"])
        rx0, ry0, rx1, ry1 = face["rect_px"]
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw <= 0 or rh <= 0:
            continue

        origin = np.asarray(face["origin_3d"], dtype=np.float64)
        u_span = np.asarray(face["u_span_3d"], dtype=np.float64)
        v_span = np.asarray(face["v_span_3d"], dtype=np.float64)
        nrm = np.asarray(face["normal_world"], dtype=np.float64)
        u_len_m = float(np.linalg.norm(u_span))
        v_len_m = float(np.linalg.norm(v_span))

        st_poly = np.asarray(face["st_poly"], dtype=np.float64)
        poly_px = np.round(st_poly * np.array([rw, rh])).astype(np.int32)
        face_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(face_mask, [poly_px], 255)
        if not face_mask.any():
            face_mask.fill(255)
        interior = face_mask > 0

        if face["role"] == "bottom":
            albedos[aidx][ry0:ry1, rx0:rx1] = (114, 110, 102)
            roughs[aidx][ry0:ry1, rx0:rx1] = 238
            masks[aidx][ry0:ry1, rx0:rx1] = True
            apply_uv_gutter_padding(albedos[aidx], masks[aidx], face["rect_px"], pad_px=4)
            continue

        xs = (np.arange(rw, dtype=np.float64) + 0.5) / rw
        ys = (np.arange(rh, dtype=np.float64) + 0.5) / rh
        sg, tg = np.meshgrid(xs, ys)
        world_xyz = origin + sg[:, :, None] * u_span + tg[:, :, None] * v_span

        sw_name = face["swatch"]
        sw_set = swatches.get(sw_name, swatches["plaster_white"])
        u_m = (sg * u_len_m).astype(np.float32)
        v_m = (tg * v_len_m).astype(np.float32)
        bid = str(face["building_id"])
        seed = zlib.crc32(f"{bid}:{face['role']}:{rx0}:{ry0}".encode())
        sw_alb, sw_nrm, sw_rgh = surface_material(sw_set, sw_name, u_m, v_m, u_len_m, v_len_m, seed, filtered)

        is_roof = face["role"] == "roof"
        is_core_face = bool(face.get("is_core", True))
        bake_mode = face.get("bake_mode", "pbr_procedural")

        obs_tint = np.asarray(face["observed_rgb"], dtype=np.float32)
        sw_mean = np.maximum(sw_alb.mean(axis=(0, 1)), 1.0)
        if is_core_face and is_roof:
            tint_ratio = np.clip(obs_tint / sw_mean, 0.70, 1.40)
            tint_gain = 0.68
        elif is_core_face and not is_roof:
            tint_ratio = np.clip(obs_tint / sw_mean, 0.76, 1.32)
            tint_gain = 0.52
        else:
            tint_ratio = np.clip(obs_tint / sw_mean, 0.82, 1.20)
            tint_gain = 0.24 if not sw_name.startswith("red_brick") else 0.12
        # Deterministic per-building brightness & warmth variation (+-5% / +-3%)
        b_seed = zlib.crc32(bid.encode())
        b_tone = 1.0 + (((b_seed * 29) % 11) - 5) * 0.010
        b_warm = (((b_seed * 43) % 7) - 3) * 0.010
        b_shift = np.array([b_tone * (1.0 + b_warm), b_tone, b_tone * (1.0 - b_warm)], dtype=np.float32)
        fallback_alb = np.clip(sw_alb * ((1.0 - tint_gain) + tint_gain * tint_ratio) * b_shift, 16.0, 244.0)

        ao_up = cv2.resize(ao_all[fi], (rw, rh), interpolation=cv2.INTER_LINEAR)

        should_sample_cams = bake_mode in ("photo_facade", "novel_facade", "photo_roof")
        min_cos = 0.26 if is_roof else wall_min_cos
        min_vis = 0.65 if is_roof else 0.75

        pts_flat = world_xyz.reshape(-1, 3)

        # Evaluate CAM_ref for photo_facade or novel synthetic cams for novel_facade
        best_score = np.zeros((rh, rw), dtype=np.float32)
        best_rgb = fallback_alb.copy()
        samples_cache: list[tuple[np.ndarray, np.ndarray]] = []

        if should_sample_cams:
            for ci, probe_idx in enumerate(camera_indices):
                if bake_mode in ("photo_facade", "photo_roof") and not cam_is_ref[ci]:
                    continue
                if bake_mode == "novel_facade" and not cam_allow_facade[ci]:
                    continue
                v_map = cv2.resize(vis_all[fi, :, :, probe_idx], (rw, rh), interpolation=cv2.INTER_LINEAR)
                if v_map.max() < min_vis:
                    continue
                fxi, fyi, cxi, cyi, wi, hi = cam_k[ci]
                xci = pts_flat @ cam_r[ci].T + cam_t[ci]
                zi = xci[:, 2].reshape(rh, rw)
                ui = (xci[:, 0] / np.maximum(xci[:, 2], 1e-4) * fxi + cxi).reshape(rh, rw).astype(np.float32)
                vi = (xci[:, 1] / np.maximum(xci[:, 2], 1e-4) * fyi + cyi).reshape(rh, rw).astype(np.float32)
                d_vec = cam_eye[ci] - pts_flat
                dist_i = np.linalg.norm(d_vec, axis=1).reshape(rh, rw)
                cos_i = ((d_vec @ nrm).reshape(rh, rw)) / np.maximum(dist_i, 1e-4)
                wmi = cam_wm[ci]
                bpad = 48.0 if bake_mode == "novel_facade" else 6.0
                in_i = (zi > 2.0) & (ui >= bpad) & (ui < wi - bpad) & (vi >= bpad) & (vi < hi - bpad) & (~((ui > wmi[0] * wi) & (vi > wmi[1] * hi)))
                valid_i = in_i & (cos_i > min_cos) & (v_map > min_vis)
                if not valid_i.any():
                    continue

                sample_i = cv2.remap(
                    cam_images[ci], ui, vi, cv2.INTER_CUBIC if is_roof else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                score_i = np.where(
                    valid_i,
                    v_map * (np.clip(cos_i, 0.0, 1.0) ** 2.2) * cam_pri[ci] * (ref_dist_scale / np.clip(dist_i, 10.0, max_dist_clip)) ** 1.18,
                    0.0,
                ).astype(np.float32)
                if ci == ref_cam_idx:
                    score_i *= 2.2 if has_allow_facade else 1.45
                if is_roof:
                    # Keep grazing or partially occluded views weak even if the
                    # reference camera has high priority. Avoid magnifying a tiny
                    # patch of distant photo into an entire chart.
                    footprint_px = min(u_len_m, v_len_m) * min(fxi, fyi) * cos_i / np.maximum(zi, 1.0)
                    score_i = np.minimum(score_i, 0.55 * (
                        np.clip((v_map - min_vis) / 0.31, 0.0, 1.0)
                        * np.clip((cos_i - min_cos) / 0.22, 0.0, 1.0)
                        * np.clip((footprint_px - 3.0) / 9.0, 0.0, 1.0)
                    )).astype(np.float32)
                if reference_depth_m is not None and cam_is_ref[ci]:
                    # Neutral vehicles can pass a grey roof or wall colour test.
                    actual = cv2.remap(reference_depth_m, ui, vi, cv2.INTER_LINEAR)
                    residual = np.abs(actual - zi)
                    confidence = np.clip((1.55 - residual) / 1.05, 0., 1.)
                    score_i *= np.where(np.isfinite(actual) & (actual > 0), confidence, 0.)

                better = score_i > best_score
                best_score[better] = score_i[better]
                best_rgb[better] = sample_i[better]
                samples_cache.append((sample_i, score_i))

        # Consensus-gated refinement over top view (eliminates ghosting while denoising multi-frame variance)
        if samples_cache:
            acc_rgb = best_rgb * (best_score * 1.4)[:, :, None]
            acc_w = best_score * 1.4
            for sample_i, score_i in samples_cache:
                agree = (score_i > 0.05) & (np.abs(sample_i - best_rgb).mean(axis=2) < 26.0)
                w_add = np.where(agree, score_i, 0.0).astype(np.float32)
                acc_rgb += sample_i * w_add[:, :, None]
                acc_w += w_add
            obs_rgb = np.where((acc_w > 1e-4)[:, :, None], acc_rgb / np.maximum(acc_w[:, :, None], 1e-5), fallback_alb)
        else:
            obs_rgb = fallback_alb

        obs_alpha = np.clip(best_score / 0.55, 0.0, 1.0)
        rgh_out = sw_rgh.copy()

        if is_roof:
            roof_albedo = fallback_alb
            if samples_cache:
                roof_albedo, obs_alpha = composite_photo_roof(
                    fallback_alb, obs_rgb, obs_alpha, interior, obs_tint,
                )
                if obs_alpha[interior].mean() > 0.05:
                    photo_roof_faces += 1
            if sw_name in ("terracotta_tile", "slate_roof", "corrugated_blue", "corrugated_silver"):
                d_eave = np.minimum(v_m, np.maximum(v_len_m - v_m, 0.0))
                eave_dust = 1.0 - 0.08 * np.exp(-np.maximum(d_eave, 0.0) / 0.55)
                sun_bleach = 1.0 + 0.04 * np.clip(1.0 - np.abs(v_m / max(v_len_m, 1e-4) * 2.0 - 1.0), 0.0, 1.0)
                comp = roof_albedo * (eave_dust * sun_bleach)[:, :, None] * (0.64 + 0.36 * ao_up[:, :, None])
            else:
                # Flat concrete roof: parapet perimeter damp/soot pooling.
                d_edge = np.minimum(
                    np.minimum(u_m, np.maximum(u_len_m - u_m, 0.0)),
                    np.minimum(v_m, np.maximum(v_len_m - v_m, 0.0)),
                )
                streak_n = .65 + .35 * _variation(u_m.shape, u_len_m, v_len_m, .7, .8, np.random.default_rng(seed))
                damp_band = np.exp(-np.maximum(d_edge, 0.0) / 0.65) * streak_n
                dry_center = np.clip((d_edge - 0.85) / 1.2, 0.0, 1.0)
                comp = roof_albedo * (1.0 - 0.16 * damp_band + 0.04 * dry_center)[:, :, None] * (0.62 + 0.38 * ao_up[:, :, None])
                rgh_out = np.clip(sw_rgh * (1.0 - 0.24 * damp_band) + 164.0 * (0.24 * damp_band) + 8.0 * dry_center, 138.0, 244.0)
        else:
            key = bid, sw_name
            comp, measured = composite_novel_facade(
                fallback_alb, obs_rgb, obs_alpha, face_mask, interior, tg, ao_up, u_m, v_m, v_len_m, seed,
                palette=palette, material_key=key,
            )
            if measured:
                photo_facade_faces += 1
            else:
                obs_alpha.fill(0.)
                shared_wall_faces += int(key in palette)

        comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)
        nrm_u8 = np.clip(sw_nrm, 0, 255).astype(np.uint8)
        rgh_u8 = np.clip(rgh_out, 42, 248).astype(np.uint8)

        albedos[aidx][ry0:ry1, rx0:rx1][interior] = comp_u8[interior]
        normals[aidx][ry0:ry1, rx0:rx1][interior] = nrm_u8[interior]
        roughs[aidx][ry0:ry1, rx0:rx1][interior] = rgh_u8[interior]
        masks[aidx][ry0:ry1, rx0:rx1] |= interior

        pad_px = 5 if face.get("is_core", True) else 4
        apply_uv_gutter_padding(albedos[aidx], masks[aidx], face["rect_px"], pad_px=pad_px)
        apply_uv_gutter_padding(normals[aidx], masks[aidx], face["rect_px"], pad_px=pad_px)
        apply_uv_gutter_padding(roughs[aidx], masks[aidx], face["rect_px"], pad_px=pad_px)

        total_obs_weight += float(obs_alpha[interior].mean())
        total_faces += 1

    atlases_dir = out_dir / "atlases"
    atlases_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale extra atlases from previous runs
    for old in atlases_dir.glob("atlas_*.*"):
        old.unlink(missing_ok=True)

    core_atlas_count = max((int(f["atlas_idx"]) for f in faces if f.get("is_core", True)), default=3) + 1
    atlas_paths = []
    for i in range(num_atlases):
        ap = atlases_dir / f"atlas_{i}_albedo.jpg"
        np_p = atlases_dir / f"atlas_{i}_normal.jpg"
        rp = atlases_dir / f"atlas_{i}_roughness.jpg"
        is_core_atlas = i < core_atlas_count
        alb_q = 88 if is_core_atlas else 85
        nrm_sz, nrm_q = (1536, 85) if is_core_atlas else (1024, 84)
        rgh_sz = 768 if is_core_atlas else 512

        Image.fromarray(albedos[i]).save(ap, format="JPEG", quality=alb_q)
        nrm_resized = cv2.resize(normals[i], (nrm_sz, nrm_sz), interpolation=cv2.INTER_AREA)
        Image.fromarray(nrm_resized).save(np_p, format="JPEG", quality=nrm_q)
        rgh_resized = cv2.resize(roughs[i], (rgh_sz, rgh_sz), interpolation=cv2.INTER_AREA)
        rgh_q = ((cv2.GaussianBlur(rgh_resized, (3, 3), 0.7) // 8) * 8).astype(np.uint8)
        Image.fromarray(rgh_q).save(rp, format="JPEG", quality=82)
        atlas_paths.append({"albedo": str(ap), "normal": str(np_p), "roughness": str(rp)})

    manifest_path = atlases_dir / "atlas_manifest.json"
    manifest_path.write_text(json.dumps(atlas_paths, indent=2), encoding="utf-8")

    run_blender_script(
        Path(__file__).resolve(),
        ["--apply-materials", "--manifest", str(manifest_path), "--blend", str(blend_path)],
        blend_path=blend_path,
    )

    summary = {
        "atlases": atlas_paths,
        "faces_baked": total_faces,
        "photo_facade_faces": photo_facade_faces,
        "photo_roof_faces": photo_roof_faces,
        "shared_wall_faces": shared_wall_faces,
        "mean_observed_coverage": round(total_obs_weight / max(1, total_faces), 4),
        "blend": str(blend_path),
    }
    print("BAKE_MULTIVIEW_OK", json.dumps(summary))
    return summary


def apply_materials_in_blender(manifest_path: Path, blend_path: Path) -> None:
    import bpy  # type: ignore

    atlas_paths = json.loads(manifest_path.read_text(encoding="utf-8"))
    for idx, paths in enumerate(atlas_paths):
        mat = bpy.data.materials.get(f"VillageAtlas_{idx}")
        if mat is None:
            continue
        nt = mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.38
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

        tex_a = nt.nodes.new("ShaderNodeTexImage")
        img_a = bpy.data.images.load(paths["albedo"], check_existing=False)
        img_a.colorspace_settings.name = "sRGB"
        tex_a.image = img_a
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

        tex_r = nt.nodes.new("ShaderNodeTexImage")
        img_r = bpy.data.images.load(paths["roughness"], check_existing=False)
        img_r.colorspace_settings.name = "Non-Color"
        tex_r.image = img_r
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

        tex_n = nt.nodes.new("ShaderNodeTexImage")
        img_n = bpy.data.images.load(paths["normal"], check_existing=False)
        img_n.colorspace_settings.name = "Non-Color"
        tex_n.image = img_n
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.inputs["Strength"].default_value = 0.78
        nt.links.new(tex_n.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    snap_dir = blend_path.parent / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(snap_dir / "002_multiview_baked.blend"), copy=True)
    print("APPLIED_ATLAS_MATERIALS_OK", len(atlas_paths))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply-materials", action="store_true")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--spec", type=Path, default=ROOT / "artifacts/blender_village/village_spec.json")
    p.add_argument("--uv-map", type=Path, default=ROOT / "artifacts/blender_village/uv_atlas_map.json")
    p.add_argument("--probes", type=Path, default=ROOT / "artifacts/blender_village/bake_probes.npz")
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/blender_village")
    p.add_argument("--blend", type=Path, default=ROOT / "artifacts/blender_village/village_master.blend")
    return p.parse_args(argv)


if __name__ == "__main__":
    if "--apply-materials" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
        args = parse_args(argv)
        apply_materials_in_blender(args.manifest.resolve(), args.blend.resolve())
    else:
        args = parse_args()
        bake_atlases(
            spec_path=args.spec.resolve(),
            uv_map_path=args.uv_map.resolve(),
            probes_path=args.probes.resolve(),
            out_dir=args.out_dir.resolve(),
            blend_path=args.blend.resolve(),
        )
