"""Rectify the measured street to metres; follow pavement without extending across lawns or houses."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from projection import project, region_mask


def trace_road(road, buildings, sheds, camera, rgb, depth, survey, cars):
    """Find a smooth path through local asphalt observations. Gaps are bounded by measured stations."""
    if not road.get("detected"):
        return {}
    path = np.asarray(road["centerline_xz"], float)
    left = np.asarray(road.get("road_left_edge_xz", []), float)
    right = np.asarray(road.get("road_right_edge_xz", []), float)
    if len(path) < 5 or len(left) != len(path) or len(right) != len(path):
        return {}
    half = float(np.median(np.linalg.norm(left-right, axis=1)) * .5)
    length = np.linalg.norm(path[-1]-path[0])
    if not 1.7 < half < 10. or length < 12.:
        return {}
    tangent = (path[-1]-path[0])/length
    normal = np.array([-tangent[1], tangent[0]])
    along, across = (path-path[0])@tangent, (path-path[0])@normal
    if np.min(np.diff(along)) < -.3:
        return {}
    # Follow a straight through-road farther than a bend. The upper limits
    # constrain the search only. Every extension still needs image support.
    straight = np.percentile(np.abs(across), 90) < half*.87
    padding = min(155., 1.85*length) if straight else min(18., .32*length)
    stations = np.arange(-round(padding), round(length+padding)+1, dtype=float)
    prior = np.interp(stations, along, across)
    if not straight:
        prior = gaussian_filter1d(prior, 4.)
    step = .25
    offsets = np.arange(-round(3.2*half/step), round(3.2*half/step)+1)*step
    pts = path[0] + tangent*stations[:, None, None] + normal*offsets[None, :, None]
    uv, z = project(np.insert(pts, 1, 0., axis=2), camera)
    u, v = uv.transpose(2, 0, 1).astype(np.float32)
    visible = (z > 2.) & (u >= 1.) & (v >= 1.) & (u < rgb.shape[1]-1) & (v < rgb.shape[0]-1)
    sample = cv2.remap(rgb, u, v, cv2.INTER_LINEAR).astype(np.float32)
    street_mask = region_mask(survey["regions"], survey["size"], {"road"})
    marked = cv2.remap(street_mask, u, v, cv2.INTER_NEAREST) > 0
    foreground = region_mask(survey["regions"], survey["size"], {"tree", "wall", "exclude"})
    for car in cars:
        if car.get("source_box"):
            a, b, c, d = np.rint(car["source_box"]).astype(int)
            cv2.rectangle(foreground, (a, b), (c, d), 1, -1)
    occupied = cv2.remap(foreground, u, v, cv2.INTER_NEAREST) > 0
    measured = cv2.remap(depth, u, v, cv2.INTER_LINEAR)
    ground = visible & ~occupied & (np.abs(measured-z) < 2.25)
    y = sample.mean(axis=2)
    green = 2*sample[:, :, 1] - sample[:, :, 0] - sample[:, :, 2]
    neutral = (np.ptp(sample, axis=2) < np.maximum(25., .235*y)) & (green < 10)
    asphalt = ground & neutral & (y >= 46) & (y < 163)
    middle = (stations >= 0) & (stations <= length)
    observed = asphalt & middle[:, None] & (np.abs(offsets-prior[:, None]) < .72*half)
    if observed.sum() < 45:
        return {}
    tone = np.median(y[observed])
    ramp = np.clip(1.-abs(y-tone)/70., 0., 1.)
    evidence = asphalt*(.40+.60*ramp) + .80*(ground & marked) - (ground & ~neutral)*.45
    # Rasterize real solids into the same metric strip. Penalties prevent a
    # narrow observed courtyard from becoming a road through its front wall.
    buildings_mask = np.zeros(y.shape, np.uint8)
    for b in buildings + sheds:
        poly = np.asarray(b["footprint_xz"]) - path[0]
        coords = np.column_stack([((poly@normal)-offsets[0])/step, poly@tangent-stations[0]])
        cv2.fillPoly(buildings_mask, [np.rint(coords).astype(np.int32)], 1)
    inside = 2*round(.84*half/step)+1
    body = uniform_filter1d(evidence, inside, axis=1, mode="constant")
    blocked = uniform_filter1d(buildings_mask.astype(float), inside, axis=1, mode="constant")
    radius = round(half/step)
    flank = .5*(np.roll(body, radius, axis=1)+np.roll(body, -radius, axis=1))
    score = body + .36*(body-flank) - 1.9*blocked
    distance = np.abs(offsets-prior[:, None])/half
    score -= np.where(middle[:, None], .31, .09)*distance**2
    score[distance > 1.65] = -100.
    # Dynamic programming, with a maximum lateral speed of 0.5 m per metre.
    previous = np.empty(score.shape, dtype=np.int32)
    result = score[0].copy()
    idx = np.arange(len(offsets))
    for t in range(1, len(stations)):
        choices = np.array([np.roll(result, j) - .09*j*j for j in (-2, -1, 0, 1, 2)])
        previous[t] = (idx - choices.argmax(0) + 2) % len(idx)
        result = choices.max(0) + score[t]
    best = np.zeros(len(stations), np.int32)
    best[-1] = result.argmax()
    for t in range(len(stations)-1, 0, -1):
        best[t-1] = previous[t, best[t]]
    track = gaussian_filter1d(offsets[best], 3.5)
    pick = np.clip(np.rint((track-offsets[0])/step).astype(int), 0, len(offsets)-1)
    sel = np.arange(len(stations)), pick
    support = uniform_filter1d(body[sel], 6)
    valid = (support > .36) & (blocked[sel] < .06) & visible[sel]
    if valid[middle].mean() < .35:
        return {}
    stop = np.flatnonzero(middle)
    lo, hi = stop[0], stop[-1]
    # Allow an occluding tree or van to interrupt a road for a few metres.
    for s in (-1, 1):
        j = lo if s < 0 else hi
        good = j
        while 0 <= j+s < len(stations):
            j += s
            if blocked[sel][j] > .22 or abs(j-good) > 8:
                break
            if valid[j]:
                good = j
        if s < 0:
            lo = good
        else:
            hi = good
    p = path[0] + stations[:, None]*tangent + track[:, None]*normal
    core = np.arange(lo, hi+1)
    # Mark long white edge lines only when there is repeated local contrast
    # against asphalt on both sides. There is no default traffic marking.
    response = y - .5*(np.roll(y, 2, axis=1) + np.roll(y, -2, axis=1))
    white = (response > 14) & (y > tone+8) & ground & neutral
    paint = []
    for side in (-1, 1):
        local = (offsets[None, :]-track[:, None])*side/half
        painted = np.any(white & (local > .75) & (local < 1.15), axis=1)
        paint.append(bool(np.mean(painted[core]) >= .36 and straight))
    return dict(centers=p[core].round(4).tolist(), half_width_m=round(half, 3),
                length_m=round(float(np.linalg.norm(np.diff(p[core], axis=0), axis=1).sum()), 2),
                observed_m=int(valid[core].sum()), initial_length_m=round(float(length), 2),
                asphalt_level=round(float(tone), 2), mask_support=int((ground & marked)[core].sum()),
                edge_paint=paint, method="rectified_road")


def street_fields(bev, record):
    """Interpolate signed cross-road distance for paving, worn edges and shoulders."""
    if not record:
        return
    path = np.asarray(record["centers"], np.float32)
    x0, _, z0, _ = bev["bounds_xz"]
    res = bev["res_m"]
    half = record["half_width_m"]
    strip = np.zeros((*bev["ndsm"].shape, 3), np.float32)
    best = np.full(strip.shape[:2], np.inf, np.float32)
    h, w = best.shape
    n = int(np.ceil((half+5.)/res))
    for j, (a, b) in enumerate(zip(path[:-1], path[1:])):
        x, z = np.rint(((a+b)*.5-[x0, z0])/res).astype(int)
        if x < -n or z < -n or x > w+n or z > h+n:
            continue
        sl = np.s_[max(0,z-n):min(h,z+n+1), max(0,x-n):min(w,x+n+1)]
        dx, dz = bev["xx"][sl]-a[0], bev["zz"][sl]-a[1]
        v = (b-a)/max(.01, np.linalg.norm(b-a))
        along = dx*v[0]+dz*v[1]
        sideways = dz*v[0]-dx*v[1]
        dist = np.hypot(sideways, along-np.clip(along, 0., np.linalg.norm(b-a)))
        ok = dist < best[sl]
        best[sl][ok] = dist[ok]
        strip[sl][ok, 0] = sideways[ok]
        strip[sl][ok, 1] = np.clip(np.minimum(j+along[ok], len(path)-1-j-along[ok])*.38, 0., 1.)
        strip[sl][ok, 2] = j+along[ok]
    strip[best > half+4., 1] = 0.
    bev["street_field"] = strip
    bev["street_record"] = record


def paved_appearance(field, record, terrain, asphalt, grain, grass):
    """Re-surface confirmed road sections with metric edges and subtle dual wheel wear."""
    side, weight, along = field.transpose(2, 0, 1)
    radius = record["half_width_m"]
    d = np.abs(side)
    inside = np.clip((radius+.12-d)/.24, 0., 1.) * weight
    verge = np.clip((radius+2.5-d)/1.9, 0., 1.) * weight * (1.-.90*grass)
    # Reconstruct the colour from robust measurements, never an image strip.
    luma = terrain.mean(axis=2)
    target = np.clip(record["asphalt_level"]*.87, 75., 136.)
    hue = asphalt - asphalt.mean(axis=(0, 1), keepdims=True)
    wear = np.exp(-((np.abs(d-.5*radius)-.78)/.28)**2)
    detail = np.clip(luma-target, -24., 28.)*.24 + grain*.22 + 4.5*wear
    intensity = target + detail + 5.*np.clip(d/radius, 0., 1.)**6
    for sign, enabled in zip((-1., 1.), record["edge_paint"]):
        if enabled:
            line = np.clip(1.1-np.abs(side*sign-(radius-.23))/.13, 0., 1.)
            intensity += line*np.clip(63.+grain*2., 14., 88.)
    concrete = np.clip(target+47.+grain*.40, 95., 188.)
    shoulder = .64*concrete[:, :, None] + .36*terrain + np.float32([3., 1., -3.])
    terrain += (shoulder-terrain) * verge[:, :, None]
    pavement = intensity[:, :, None] + .83*hue + np.float32([-1., 0., 1.5])
    terrain += (pavement-terrain) * inside[:, :, None]
    return inside
