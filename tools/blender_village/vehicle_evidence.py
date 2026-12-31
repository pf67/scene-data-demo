"""Recover sedan footprints from source detections after camera calibration."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon


def cached_vehicle_boxes(rgb: np.ndarray, path: Path | None = None) -> list[dict] | None:
    """Sample detections are tied to decoded pixels, never to the filename."""
    path = path if path is not None else Path(__file__).with_name("vehicle_observations.json")
    if not path.is_file():
        return None
    key = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
    record = json.loads(path.read_text("utf-8"))["images"].get(key)
    if not record or record["size"] != list(rgb.shape[1::-1]):
        return None
    return [{"box": row[:4], "score": row[4]} for row in record["cars"]]


# Local geometry of add_bm_sedan: longitudinal, lateral, height above the wheels.
_HULL = np.array([(x, z, y) for x in (-2.2, 2.2) for z in (-.84, .84) for y in (.15, .78)] +
                 [(x, z, 1.38) for x in (-.62, .68) for z in (-.68, .68)])
_ANGLES = np.deg2rad(np.arange(0., 180., 3.))
_FORWARD = np.stack([np.cos(_ANGLES), -np.sin(_ANGLES)], axis=1)
_SIDE = np.stack([np.sin(_ANGLES), np.cos(_ANGLES)], axis=1)
_OFFSETS = _FORWARD[:, None] * _HULL[None, :, :1] + _SIDE[:, None] * _HULL[None, :, 1:2]


def _footprint(xz, yaw, margin=0.):
    direction = np.array([math.cos(yaw), -math.sin(yaw)])
    long = direction * (2.22 + margin)
    side = np.array([-direction[1], direction[0]]) * (.90 + margin)
    return np.array([xz-long-side, xz+long-side, xz+long+side, xz-long+side])


def vehicle_ground_mask(cars: list[dict], bounds_xz, shape) -> np.ndarray:
    """Mask both the vehicle contact area and its image projected onto the floor."""
    h, w = shape
    x0, x1, z0, z1 = bounds_xz
    origin = np.array([x0, z0])
    scale = np.array([w / (x1 - x0), h / (z1 - z0)])
    mask = np.zeros((h, w), np.uint8)
    for car in cars:
        points = _footprint(np.array(car["xz"]), car["yaw_rad"], .25)
        if car.get("ground_mask_xz"):
            points = np.vstack([points, car["ground_mask_xz"]])
        pixels = np.rint((points - origin) * scale - .5).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
    return mask.astype(bool)


def _paint(patch):
    h, w = patch.shape[:2]
    pixels = patch[h//5:h-h//5, w//5:w-w//5].reshape(-1, 3).astype(float)
    red, green, blue = pixels.T
    if np.mean((red > green + 45) & (red > blue + 34)) > .18:
        return "red"
    # Windshields and sky reflections are slightly blue even on black cars.
    if np.mean((blue > red + 65) & (blue > green + 34)) > .18:
        return "blue"
    level = np.percentile(pixels.mean(1), 70)
    return "white" if level > 178 else "silver" if level > 112 else "charcoal" if level > 72 else "black"


def _fit_sedan(box, patch, eye, rotation, k, road_axis):
    """Test projected hulls in 3D. Image edges disambiguate opposite diagonal headings."""
    x0, y0, x1, y1 = box
    # Ray through the detection centre hits the middle of the cabin, not the road.
    pixels = np.array([[(x0+x1)/2, (y0+y1)/2, 1], [x0, y0, 1], [x1, y0, 1],
                       [x1, y1, 1], [x0, y1, 1]])
    rays = pixels @ np.linalg.inv(k).T @ rotation
    if np.any(rays[:, 1] >= -.025) or eye[1] < 1.8:
        return None
    distance = (np.array([.72, 0., 0., 0., 0.]) - eye[1]) / rays[:, 1]
    hit = eye[[0, 2]] + rays[:, [0, 2]] * distance[:, None]
    xz = hit[0]
    points = np.empty((*_OFFSETS.shape[:2], 3))
    points[:, :, 0] = xz[0] + _OFFSETS[:, :, 0]
    points[:, :, 2] = xz[1] + _OFFSETS[:, :, 1]
    points[:, :, 1] = _HULL[:, 2]
    screen = (points - eye) @ rotation.T @ k.T
    if screen[:, :, 2].min() <= .1:
        return None
    uv = screen[:, :, :2] / screen[:, :, 2:]
    predicted = np.ptp(uv, axis=1)
    error = np.abs(np.log(np.maximum(predicted, 1.e-3) / [x1-x0, y1-y0]))
    if error.sum(axis=1).min() > .95:
        return None
    # Long sides in the photograph produce gradients across the car.
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    grad = np.stack([cv2.Sobel(gray, cv2.CV_32F, dx, dy) for dx, dy in [(1, 0), (0, 1)]], axis=2)
    grad = grad.reshape(-1, 2)
    covariance = grad.T @ grad
    axis = uv[:, 4:8].mean(1) - uv[:, :4].mean(1)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.e-6)
    penalty = ((axis @ covariance) * axis).sum(1) / max(1., np.trace(covariance))
    if road_axis is not None:
        penalty += .33 * (1 - np.abs(_FORWARD @ road_axis))
    best = int(np.argmin((error ** 2).sum(1) + .29 * penalty))
    return {
        "xz": xz.round(3).tolist(), "yaw_rad": round(float(_ANGLES[best]), 4),
        "paint": _paint(patch), "source_box": list(box), "ground_mask_xz": hit[1:].round(3).tolist(),
    }


def vehicles_from_boxes(rgb, detections, camera, intrinsics, buildings, road, max_cars, *, audit=None):
    """Return nonoverlapping solid cars plus all reliable image footprints for ground cleanup."""
    obstacles = [Polygon(b["footprint_xz"]).buffer(.06) for b in buildings]
    counts = dict(candidates=len(detections), weak_or_invalid=0, clipped_or_small=0,
                  scale_mismatch=0, building_conflict=0, car_conflict=0, limited=0)
    cars, masked = [], []
    h, w = rgb.shape[:2]
    eye = np.asarray(camera["eye_w"])
    rotation = np.asarray(camera["r_cw"])
    cl = np.asarray(road.get("centerline_xz", []))
    projected_road = None
    if len(cl) > 1 and road.get("detected"):
        world = np.column_stack([cl[:, 0], np.zeros(len(cl)), cl[:, 1]])
        projected = (world - eye) @ rotation.T @ intrinsics.T
        projected_road = projected[:, :2] / np.maximum(projected[:, 2:], .001)
    for det in sorted(detections, key=lambda item: item.get("score", 1.), reverse=True):
        box = np.asarray(det["box"], dtype=float)
        if det.get("score", 1.) < .30 or not np.isfinite(box).all():
            counts["weak_or_invalid"] += 1
            continue
        x0, y0, x1, y1 = np.rint(box).astype(int)
        if min(x0, y0, w - x1, h - y1) < 0 or min(x1-x0, y1-y0) < 6:
            counts["clipped_or_small"] += 1
            continue
        road_axis = None
        if projected_road is not None:
            # Only roads in the same neighbourhood provide a weak orientation prior.
            delta = np.linalg.norm(projected_road - box.reshape(2, 2).mean(axis=0), axis=1)
            j = delta.argmin()
            if delta[j] <= 3. * max(x1-x0, y1-y0):
                tangent = cl[min(j+1, len(cl)-1)] - cl[max(j-1, 0)]
                road_axis = tangent / max(np.linalg.norm(tangent), 1.e-6)
        car = _fit_sedan(box.tolist(), rgb[y0:y1, x0:x1], eye, rotation, intrinsics, road_axis)
        if car is None:
            counts["scale_mismatch"] += 1
            continue
        masked.append(car)
        poly = Polygon(_footprint(np.array(car["xz"]), car["yaw_rad"], .05))
        hit = next((i for i, other in enumerate(obstacles) if other.intersects(poly)), None)
        if hit is not None:
            counts["building_conflict" if hit < len(buildings) else "car_conflict"] += 1
            continue
        if len(cars) >= max_cars:
            counts["limited"] += 1
            continue
        obstacles.append(poly)
        car["id"] = f"car_{len(cars):02d}"
        car["confidence"] = round(det.get("score", 1.), 4)
        cars.append(car)
    if audit is not None:
        audit.update(counts, placed=len(cars), masked=len(masked))
    return cars, masked
