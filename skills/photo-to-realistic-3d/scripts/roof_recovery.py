"""Recover overlooked houses and remeasure roof colours using image evidence only."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

from projection import iou, silhouette, unproject_to_height
from layout_fit import GAP, plan_params, rectangle


def sample_region(poly, rgb, exclude):
    """Return uncluttered inner pixels; a narrow border must never set a roof material."""
    x0, y0, x1, y1 = map(int, poly.bounds)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(x1+1, rgb.shape[1]), min(y1+1, rgb.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    for part in getattr(poly, "geoms", [poly]):
        if part.geom_type != "Polygon":
            continue
        ring = np.rint(np.asarray(part.exterior.coords)-[x0, y0]).astype(np.int32)
        cv2.fillPoly(mask, [ring], 1)
    n = int(np.clip(min(mask.shape)*.065, 1, 9))
    mask = cv2.erode(mask, np.ones((2*n+1, 2*n+1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    y, x = np.where(mask)
    x, y = x+x0, y+y0
    px = rgb[y, x].astype(float)
    green = 2*px[:, 1] - px[:, 0] - px[:, 2]
    good = (exclude[y, x] == 0) & (px.mean(axis=1) > 35) & (px.mean(axis=1) < 242) & (green < 15)
    if good.sum() < max(55, .42*len(x)):
        return None
    return px[good], x[good], y[good]


def roof_finish(pixels, pitched, old):
    r, g, b = pixels.T
    red = (r-g > 19) & (r-b > 29) & (r > 1.24*g)
    blue = (b-r > 22) & (b-g > 7) & (b > 1.25*r)
    if blue.mean() > .58:
        return "corrugated_blue"
    if red.mean() > .58:
        return "terracotta_tile"
    if not pitched:
        return "concrete_roof"
    if np.median(pixels.mean(axis=1)) > 162 and np.median(np.ptp(pixels, axis=1)) < 30:
        return "corrugated_silver"
    if old in ("terracotta_tile", "corrugated_blue") and max(red.mean(), blue.mean()) < .18:
        return "slate_roof"
    return old


def retint_roofs(buildings, links, camera, rgb, masks, retry):
    """Re-sample the intersection after moving a roof. Unmatched pixels cannot leak across houses."""
    changes = []
    for building in buildings:
        mark = links.get(building["id"])
        if not mark or "roof_swatch" in mark or mark.get("score", 1.) < .28:
            continue
        projected = silhouette(building, camera)
        target = Polygon(mark["polygon"])
        if iou(projected, target) < (.34 if retry else .45):
            continue
        sampled = sample_region(projected.intersection(target), rgb, masks["exclude"])
        if sampled is None:
            continue
        px = sampled[0]
        med = np.median(px, axis=0)
        spread = float(np.median(np.abs(px-med)))
        if spread > 27:
            continue
        pitched = building["ridge_rise"] > .05
        old = building["roof_swatch"]
        finish = roof_finish(px, pitched, old)
        if finish != old and pitched:
            building["archetype"] = {"terracotta_tile": "gable_red_tile",
                                     "corrugated_blue": "gable_blue_metal",
                                     "corrugated_silver": "gable_metal",
                                     "slate_roof": "gable_slate_tile"}.get(finish, building["archetype"])
        building.update(roof_swatch=finish, observed_roof_rgb=med.round(2).tolist(),
                        roof_color_source="masked_overlap")
        changes.append(dict(building=building["id"], mark=mark["id"], before=old, after=finish,
                            distinct_pixels=len(px), spread=round(spread, 2)))
    return changes


def inferred_height(x, y, depth, camera, neighbors):
    """Single-view height is uncertain. Use measured height only on a stable patch."""
    r = np.asarray(camera["r_cw"])
    t = np.asarray(camera["t_cw"])
    u = (x-camera["cx"])/camera["fx"]
    v = (y-camera["cy"])/camera["fy"]
    values = (r[0, 1]*u+r[1, 1]*v+r[2, 1])*depth[y, x] - (r.T@t)[1]
    values = values[np.isfinite(values)]
    if len(values) >= 40:
        h = float(np.median(values))
        if 2.6 <= h <= 12 and np.median(np.abs(values-h)) < 1.05:
            return round(h, 3), "outline_depth"
    return round(float(np.clip(np.median([b["height_m"] for b in neighbors]), 2.75, 8.5)), 3), "neighbor_estimate"


def split_support(buildings, record, row, cam):
    """Check for a second mask on the portion of a depth component lost when fitting its first roof."""
    cue = record.get("outline_support", {}).get(row["id"], {})
    if row.get("score", 0.) < .20 or cue.get("edge", 0.) < .36 or cue.get("fill", 0.) < .70:
        return None
    mark = Polygon(row["polygon"])
    matches = []
    for b in buildings:
        change = record.get("changed", {}).get(b["id"], {})
        if change.get("method") != "outline":
            continue
        old = silhouette(b, cam, np.asarray(change["old"]))
        projected = silhouette(b, cam)
        if old.area < mark.area*1.15 or projected.area > .84*old.area:
            continue
        initial = mark.intersection(old).area / mark.area
        remaining = mark.intersection(projected).area / mark.area
        if initial >= .60 and remaining < .12 and projected.distance(mark) < .45*np.sqrt(mark.area):
            matches.append((initial-remaining, b))
    return max(matches, key=lambda pair: pair[0])[1] if matches else None


def recover(buildings, links, record, survey, cam, rgb, depth, masks, bev, road, cars, sheds, trees, on_match,
            *, measured=None):
    """Back-project unused polygons onto plausible eaves. Never expand beyond the existing terrain."""
    from vehicle_evidence import _footprint
    if not buildings or not record["unmatched"] or record["strategy"] == "conservative":
        return []
    x0, x1, z0, z1 = bev["bounds_xz"]
    # Existing ground padding is 65 m horizontally and 75 m longitudinally.
    # Keep a 3 m margin at its edge. Do not enlarge the measured depth region.
    ground = box(x0-62, z0-72, x1+62, z1+72)
    blocked = [Polygon(b["footprint_xz"]) for b in buildings + sheds]
    blocked.extend(Polygon(road[k]).buffer(0) for k in ("road_polygon_xz", "road_apron_polygon_xz") if road.get(k))
    blocked.extend(Polygon(_footprint(np.asarray(c["xz"]), c["yaw_rad"], .08)) for c in cars)
    blocked.extend(Point(t["xz"]).buffer(.30) for t in trees)
    occupied = unary_union(blocked)
    originals = list(buildings)
    centers = np.array([np.mean(b["footprint_xz"], axis=0) for b in originals])
    footprints = [silhouette(b, cam) for b in originals]
    recovered = []
    for row in sorted(survey["roofs"], key=lambda r: -r.get("score", 1.)):
        if row["id"] not in record["unmatched"] or row.get("building") or len(recovered)>=160:
            continue
        verified = record.get("outline_support", {}).get(row["id"], {}).get("strong", False)
        patch = (measured or {}).get(row["id"])
        profile = None
        if patch and patch["score"]>=.30 and patch["area"]>=25.:
            from stereo_roofs import shape_profile
            profile = shape_profile(patch["points"],patch["rect"])
            if profile and (profile["cells"]<30 or profile["median_error_m"]>.52):
                profile = None
        split = None
        if survey["source"] == "machine" and not (verified or profile):
            split = split_support(originals, record, row, cam)
        if survey["source"] == "machine" and not (verified or profile or split):
            continue
        outline = Polygon(row["polygon"])
        if outline.area < 150 or any(iou(outline, p) > .28 for p in footprints):
            continue
        region_samples = sample_region(outline, rgb, masks["exclude"])
        approx = unproject_to_height(row["polygon"], cam, 4.)
        if region_samples is None or approx is None:
            continue
        px, x, y = region_samples
        distances = np.linalg.norm(centers - approx.mean(axis=0), axis=1)
        neighbors = [originals[i] for i in np.argsort(distances)[:7]]
        height, source = inferred_height(x, y, depth, cam, neighbors)
        if profile:
            height,source = profile["height_m"],"stereo"
        elif split:
            height, source = split["height_m"], "split_estimate"
        height = row.get("height_m", height)
        xz = unproject_to_height(row["polygon"], cam, height)
        if xz is None:
            continue
        rect = patch["rect"] if profile else cv2.boxPoints(cv2.minAreaRect(xz.astype(np.float32))).astype(float)
        c, d, theta = plan_params(rect)
        if (min(d) < 3.6 or max(d) > 48. or max(d)/min(d) > 6.5 or
                (not profile and Polygon(xz).area < .47 * np.prod(d))):
            continue
        # A roof alone does not specify the storey count or rear finish.
        # Carry only the local roof profile prior, not nearby apertures.
        slope = sum(b["ridge_rise"] > .05 for b in neighbors) / len(neighbors)
        rise = round(min(2.2, .15*float(min(d))), 3) if slope >= .70 else 0.
        if profile:
            rise = profile["ridge_rise"]
        elif split:
            rise = min(split["ridge_rise"], .32*float(min(d)))
        rise = row.get("ridge_rise", rise)
        pitch = rise > .05
        swatch = roof_finish(px, pitch, "slate_roof" if pitch else "concrete_roof")
        k = len(buildings)
        item = dict(id=f"house_{k+1:02d}", index=k, is_core=True, source="survey_outline",
                    height_m=height, height_source=source, height_prior_m=height,
                    stories=min(3, max(1, int(height/2.55))), ridge_rise=rise, roof_profile_source="neighbor_estimate",
                    archetype="gable_slate_tile" if pitch else "flat_parapet", roof_swatch=swatch,
                    wall_swatch="plaster_grey", side_wall_swatch="plaster_grey", front_cornice_brick=False,
                    observed_wall_rgb=[172., 171., 163.], observed_roof_rgb=np.median(px, axis=0).round(2).tolist(),
                    has_parapet=not pitch, has_eave_overhang=pitch, solar_heater=False, road_distance_m=0.,
                    courtyard_segments_xz=[], roof_observation=row["id"],
                    walls=[dict(edge_index=i, role="facade", swatch="plaster_grey") for i in range(4)])
        if any(b["id"] == item["id"] for b in buildings):
            raise ValueError("Duplicate reconstructed building ID")
        if profile:
            axis = profile["ridge_axis"]
            ridge = rect[axis+1]-rect[axis]
            unit = np.array([np.cos(theta),np.sin(theta)])
            item.update(ridge_axis=int(abs(ridge@unit)<.70*np.linalg.norm(ridge)),roof_profile_source="stereo")
        elif split:
            item["split_from"] = split["id"]
            item["stories"] = min(split["stories"], max(1, int(height/2.3)))
            item["roof_profile_source"] = "split_estimate"
        best = None
        factors_list = [(1., 1.), (.94, .94), (.80, 1.), (1., .80), (.78, .78), (.68, .9), (.9, .68)]
        if profile or split:
            factors_list.extend([(a,b) for a in (1.,.9,.8,.70) for b in (1.,.9,.8,.70)
                                 if (a,b) not in factors_list and a*b>=.55])
        for factors in factors_list:
            dims = d*factors
            if min(dims) < 3.1 or np.prod(dims) < 18.:
                continue
            offsets = [np.zeros(2), *((rect-c)*.14)]
            if profile or split:
                # Preserve the observed outer eave while trimming against
                # an attached wing. Do not move either of the existing houses.
                shifts = []
                for axis in (0,1):
                    direction = theta+axis*np.pi/2
                    delta = .5*(d[axis]-dims[axis])*np.array([np.cos(direction),np.sin(direction)])
                    shifts.append([np.zeros(2),delta,-delta] if np.linalg.norm(delta)>.01 else [np.zeros(2)])
                offsets.extend(a+b for a in shifts[0] for b in shifts[1] if np.linalg.norm(a+b)>.01)
            for off in offsets:
                p = rectangle(c+off, dims, theta)[::-1].round(6)
                area = Polygon(p)
                if not ground.contains(area) or area.distance(occupied) < GAP:
                    continue
                overlap = iou(outline, silhouette({**item, "points_3d": [[0., height, 0.]]}, cam, p))
                if overlap >= .50 and (best is None or overlap > best[0]):
                    best = overlap, p, area
        if best is None:
            continue
        quality, p, area = best
        item["points_3d"] = [[float(a), height, float(b)] for a, b in p]
        item["footprint_xz"] = p.tolist()
        on_match(item, row)
        buildings.append(item)
        links[item["id"]] = row
        footprints.append(silhouette(item, cam))
        occupied = occupied.union(area)
        record["assignment"][item["id"]] = row["id"]
        record["unmatched"].remove(row["id"])
        recovered.append(dict(building=item["id"], mark=row["id"], iou=round(quality, 5),split_from=item.get("split_from"),
                               height_source=item["height_source"], inside_depth_grid=bool(box(x0, z0, x1, z1).contains(area))))
    return recovered
