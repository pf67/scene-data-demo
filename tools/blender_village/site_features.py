"""Extract low structures and ground support in the calibrated X/Z grid."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon


def _grid(bev):
    x0, _, z0, _ = bev["bounds_xz"]
    res = float(bev["res_m"])

    def pixels(points):
        return np.rint((np.asarray(points) - [x0, z0]) / res - .5).astype(np.int32)

    def world(points):
        return (np.asarray(points) + .5) * res + [x0, z0]

    return pixels, world, res


def _disk(radius):
    diameter = max(1, round(radius) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def footprint_mask(bev, buildings):
    pixels, _, _ = _grid(bev)
    mask = np.zeros_like(bev["ndsm"], dtype=np.uint8)
    for building in buildings:
        cv2.fillConvexPoly(mask, pixels(building["footprint_xz"]), 1)
    return mask


def extract_outbuildings(bev, buildings, road_info):
    """Look for unassigned, compact raised roof patches beside houses.

    Work before foliage extraction so a single observation cannot become
    both a garage and a tree. Dimensions and orientation come from the patch.
    """
    _, world, res = _grid(bev)
    height = bev["ndsm"]
    homes = footprint_mask(bev, buildings)
    distance = cv2.distanceTransform(1 - homes, cv2.DIST_L2, 5) * res
    rgb = bev["ortho"].astype(np.float32)
    vehicle = bev.get("vehicle_mask", np.zeros_like(homes, bool))
    no_build = (distance < .65) | vehicle | bev["road_prior"] | bev["veg_mask"]
    support = ((height > 1.25) & (height < 4.8) & (distance < 17.)
               & (bev["obs_count"] > 0) & ~no_build & (np.ptp(rgb, axis=2) < 60)
               & (rgb.mean(axis=2) > 40))
    mask = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_OPEN, _disk(.55 / res))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blocked = [Polygon(b["footprint_xz"]) for b in buildings]
    blocked.append(Polygon(road_info["road_apron_polygon_xz"]).buffer(0))
    sheds = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] * res**2
        if not 8.5 <= area <= 74:
            continue
        y, x = np.where(labels == i)
        heights = height[y, x]
        low, top = np.percentile(heights, [25, 82])
        if top < 1.75 or top - low > 1.2:
            continue
        rect = cv2.minAreaRect(np.column_stack([x, y]).astype(np.float32))
        dims = np.asarray(rect[1]) * res + res
        if dims.min() < 2.25 or dims.max() > 10.5 or area / np.prod(dims) < .66:
            continue
        fp = world(cv2.boxPoints(rect))
        polygon = Polygon(fp)
        if any(polygon.distance(b) < .42 for b in blocked):
            continue
        # Do not bridge a driveway or build through a parked vehicle.
        test = np.zeros_like(homes)
        cv2.fillConvexPoly(test, np.rint(cv2.boxPoints(rect)).astype(np.int32), 1)
        if vehicle[test > 0].any() or no_build[test > 0].mean() > .10:
            continue
        blocked.append(polygon)
        if np.linalg.norm(fp[0]-fp[1]) < np.linalg.norm(fp[1]-fp[2]):
            fp = np.roll(fp, 1, axis=0)
        color = np.median(rgb[y, x], axis=0)
        sheds.append(dict(footprint_xz=fp.round(3).tolist(), height_m=round(float(np.clip(top, 2., 3.35)), 3),
                          roof="metal" if color[2] > color[0]+12 else "slate",
                          source="elevated_patch"))
    return sheds


def trace_boundaries(bev, buildings, walls):
    """Recover raised yard boundaries and road verges along observed lines."""
    pixels, world, res = _grid(bev)
    occupied = footprint_mask(bev, buildings)
    clear = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5) * res
    vehicle = bev.get("vehicle_mask", np.zeros_like(occupied, bool))
    height = bev["ndsm"]
    road = bev["road_prior"].astype(np.uint8)
    # A kerb needs a broad paved strip with ground on the opposite side,
    # rather than a narrow grey object or an isolated paving slab.
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, _disk(.8 / res))
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, _disk(1.85 / res))
    pavement = cv2.GaussianBlur(road.astype(np.float32), (0, 0), .65 / res)
    edges = cv2.Canny((pavement * 255).astype(np.uint8), 60, 140)
    used = np.zeros_like(occupied)
    for wall in walls:
        a, b = pixels([wall["a_xz"], wall["b_xz"]])
        cv2.line(used, a, b, 1, max(1, round(1.25 / res)))
    raised = (height >= .35) & (height < 1.8) & ~bev["veg_mask"] & (clear < 13.)
    grey = cv2.cvtColor(bev["ortho"], cv2.COLOR_RGB2GRAY)
    yard = cv2.Canny(grey, 70, 140) * (raised & (pavement < .20))
    features = []
    for kind, lines, minimum in (("kerb", edges, 4.), ("fence", yard, 4.5)):
        allowed = (clear > .8) & ~vehicle & (bev["obs_count"] > 0) & (used == 0)
        if kind == "kerb":
            allowed &= height < .55
        found = cv2.HoughLinesP(lines * allowed, 1., np.pi/180., round(minimum/res),
                                minLineLength=minimum/res, maxLineGap=.85/res)
        if found is None:
            continue
        for x0, y0, x1, y1 in sorted(found[:, 0], key=lambda q: -np.hypot(q[2]-q[0], q[3]-q[1])):
            path = np.linspace([x0, y0], [x1, y1], int(np.hypot(x1-x0, y1-y0)*2)+1)
            x, y = np.rint(path).astype(int).T
            if not allowed[y, x].all() or used[y, x].mean() > .12:
                continue
            if kind == "fence" and (raised[y, x].mean() < .78 or clear[y, x].min() > 3.0
                                    or pavement[y, x].max() > .32):
                continue
            a, b = world(path[[0, -1]]).round(3).tolist()
            features.append(dict(kind=kind, a_xz=a, b_xz=b,
                                 height_m=.12 if kind == "kerb" else round(float(np.clip(np.median(height[y, x]), .65, 1.45)), 2)))
            cv2.line(used, (x0, y0), (x1, y1), 1, max(1, round(1.4 / res)))
    return features


def object_mask(bev, buildings, trees, shrubs, walls):
    """Exclude projected objects, including sub-metre edges missed by depth."""
    pixels, _, res = _grid(bev)
    mask = footprint_mask(bev, buildings)
    for item in (*trees, *shrubs):
        radius = item.get("radius_m", .65 * item["height_m"])
        cv2.circle(mask, pixels(item["xz"]), max(1, round(radius / res)), 1, -1)
    for wall in walls:
        a, b = pixels([wall["a_xz"], wall["b_xz"]])
        cv2.line(mask, a, b, 1, max(1, round(.4 / res)))
    mask |= np.asarray(bev.get("vehicle_mask", False), dtype=np.uint8)
    return cv2.dilate(mask, _disk(.32/res)) > 0


def ground_classes(bev, support):
    """Estimate the surface beneath an occluder from nearby clear pavement and grass."""
    step = float(bev["res_m"])
    paved = bev["road_prior"] & ~bev["grass_mask"]
    clear = (support > .65).astype(np.float32)
    blur = lambda field, radius: cv2.GaussianBlur(field, (0, 0), radius / step)
    local = blur(clear, 1.7)
    fraction = blur(clear * paved, 1.7) / np.maximum(local, .001)
    far = blur(clear, 4.8)
    fraction = np.where(local > .08, fraction, blur(clear * paved, 4.8) / np.maximum(far, .001))
    # Keep a road continuous underneath a row of cars without paving all
    # adjacent lawns when there is very little ground evidence.
    runs = cv2.morphologyEx(paved.astype(np.uint8), cv2.MORPH_CLOSE, _disk(.9 / step))
    runs = cv2.morphologyEx(runs, cv2.MORPH_OPEN, _disk(1.45 / step))
    road_core = blur(runs.astype(np.float32), .50)
    fraction = .60 * road_core + .40 * fraction
    return np.clip((fraction - .25) * 2.3, 0., 1.).astype(np.float32)


def ground_confidence(bev, blocked):
    """Discard high-contrast clutter where monocular height alone is ambiguous."""
    rgb = bev["ortho"].astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Broad grass and paved runs carry real ground detail. An isolated
    # colourful or dark patch amid a garden is poor evidence of flat ground.
    sigma = max(1., .85 / float(bev["res_m"]))
    def smooth(field):
        return cv2.GaussianBlur(field, (0, 0), sigma)
    deviation = np.sqrt(np.maximum(0., smooth(gray**2) - smooth(gray)**2))
    roads = smooth(bev["road_prior"].astype(np.float32))
    grass = smooth(bev["grass_mask"].astype(np.float32))
    coherent = np.maximum(np.clip((roads - .36) * 3., 0., 1.),
                          np.clip((grass - .38) * 3., 0., 1.))
    support = np.clip((.65 - bev["ndsm"]) / .44, 0., 1.).astype(np.float32)
    support *= coherent * np.clip((48. - deviation) / 24., 0., 1.)
    support *= np.clip((gray - 32.) / 33., 0., 1.)
    support *= np.clip((71. + 24.*grass - np.ptp(rgb, axis=2)) / 25., 0., 1.)
    support[(bev["obs_count"] == 0) | bev["veg_mask"] | blocked] = 0.
    return support
