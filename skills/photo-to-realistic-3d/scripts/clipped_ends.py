"""Recheck a clipped end of a previously verified row using uncropped stereo pairs.

Only the local end is eligible. Preserve camera roles, site bounds and the
original count of independent pairs, even when a pair is rectified twice.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from stereo_capture import prepare, stereo_map
from stereo_envelope import frame
from stereo_roofs import shape_profile
from stereo_structures import gables, support


def contacts(quad, bounds, tol=.25):
    """Identify one and only one terminal edge at the raster boundary."""
    lo, hi, near, far = bounds
    dx, dz = quad.T
    margins = np.minimum.reduce((dx-lo, hi-dx, dz-near, far-dz))
    ends = [k for k in (0, 1) if min(margins[[k, 3-k]]) <= tol]
    return ends[0] if len(ends) == 1 else None


def camera_sees(cam, origin, normal, target):
    if cam is None:
        return False
    direction = cam["eye"] - target
    if (cam["eye"][::2] - origin) @ normal <= 0. or direction[::2] @ normal < .32 * np.linalg.norm(direction):
        return False
    X, Y, z = cam["k_full"] @ (cam["r"] @ target + cam["t"])
    if z <= 1. or min(cam["k_full"][0, 0], cam["k_full"][1, 1]) / z < 6.:
        return False
    return 2. < X/z < cam["size"][0]-2. and 2. < Y/z < cam["size"][1]-2.


def margin_samples(records, pairs, start, forward, outward, level, length):
    tip = start + forward * (length - .5)
    target = np.array([tip[0], level, tip[1]])
    eligible = [camera_sees(record, start, outward, target) for record in records]
    ids = [k for k, pair in enumerate(pairs) if all(eligible[i] for i in pair["pair"])]
    # Limit this second pass to views of this wall, never the whole survey.
    if len(ids) < 2 or len(ids) > 6:
        return
    values, sources, notes = [], [], []
    for k in ids:
        i, j = pairs[k]["pair"]
        result = stereo_map(records[i], records[j], alpha=1.)
        if result is None:
            continue
        xyz, _ = result
        X, Z = ((xyz[:, ::2]-start) @ np.array([forward, outward]).T).T
        keep = ((X > length-9.) & (X < length+10.) & (Z < 1.1) & (Z > -9.) &
                (xyz[:, 1] > -.65) & (xyz[:, 1] < level + 6.5))
        if keep.sum() < 160:
            continue
        values.append(xyz[keep])
        sources.append(np.full(keep.sum(), k, np.int16))
        notes.append(dict(pair_index=k, pair=[i, j], samples=int(keep.sum())))
    if len(values) >= 2:
        return np.concatenate(values), np.concatenate(sources), notes


def supported_bins(distance, source, mask, edges, minimum):
    """Require at least two distinct stereo pairs in each successive strip."""
    hits = np.zeros(len(edges)-1, dtype=int)
    for k in np.unique(source[mask]):
        count = np.histogram(distance[mask & (source == k)], edges)[0]
        hits += (count >= minimum)
    return hits


def continuous(sides, ridge):
    if min(len(sides), len(ridge)) < 6:
        return 0
    n = 0
    for a, b in zip(sides, ridge):
        if min(a, b) < 2:
            break
        n += 1
    return n


def proposal(b, row, bounds, base, samples, terminal, obstacles):
    quad = np.asarray(b["footprint_xz"])
    a, u, n, length = frame(b, 0)
    width = np.linalg.norm(quad[0]-quad[3])
    out = u if terminal else -u
    end = quad[terminal]
    top = b["height_m"] + b["ridge_rise"]
    grade = row["wall"]["grade"]
    raw, tags, log = samples
    dist, inward = ((raw[:, ::2]-end) @ np.array([out, -n]).T).T
    high = raw[:, 1]
    wall = ((abs(inward + row["wall"]["offset"]) < .33) & (high > grade+.55) &
            (high < b["height_m"]-.25))
    step = .4
    edges = np.arange(-.8, min(9., length*.34), step)
    counts = supported_bins(dist, tags, wall, edges, 32)
    xyz, sources = base
    along, depth = ((xyz[:, ::2]-end) @ np.array([out, -n]).T).T
    crown = (abs(depth-.5*width) < width*.125) & (abs(xyz[:, 1]-top) < .65)
    ridges = supported_bins(along, sources, crown, edges, 4)
    count = continuous(counts, ridges)
    if count < 7:
        return
    # Allow a short terminal overhang only when an additional ridge strip and
    # measured roof surface both continue past the last dual-view wall strip.
    ext = float(edges[count])
    cap = (dist >= ext) & (dist <= ext+step) & (inward > .2) & (inward < 4.) & (high > b["height_m"])
    extra = step if count < len(ridges) and ridges[count] >= 2 and cap.sum() >= 50 else 0.
    extent = round(ext + extra, 3)
    if not 1.8 <= extent <= min(8., .28*length):
        return
    active = wall & (dist >= 0.) & (dist < ext)
    if np.ptp(np.percentile(high[active], [10, 90])) < 1.6:
        return
    proposed = quad.copy()
    proposed[[terminal, 3-terminal]] += extent * out
    overlap = Polygon(proposed).difference(Polygon(quad))
    if (overlap.area < 6. or any(overlap.distance(p) < .15 for p in obstacles) or
            contacts(quad, bounds) != terminal):
        return
    near = ((along > -length) & (along < extent) & (depth > 0.) & (depth < width) &
            (xyz[:, 1] > grade+2.9) & (xyz[:, 1] < top+1.35))
    fit = shape_profile(xyz[near], proposed)
    if (not fit or fit["ridge_axis"] != 0 or fit["cells"] < 35 or fit["median_error_m"] > .32 or
            abs(fit["height_m"]-b["height_m"]) > .45 or
            abs(fit["height_m"] + fit["ridge_rise"] - top) > .22):
        return
    trial = dict(b, footprint_xz=proposed.round(6).tolist(), height_m=fit["height_m"],
                 ridge_rise=fit["ridge_rise"], ridge_axis=0)
    trial.pop("roof_xz", None)
    # A partial plane alone is insufficient. A new, spatially tested cross
    # slope must stand beyond the old edge and fit inside the extended one.
    peaks = [ob for ob in gables(trial, raw, tags) if ob["edge"] == 0 and not ob["small"] and
             (ob["x"] > length if terminal else ob["x"] < extent)]
    if len(peaks) != 1:
        return
    addition = peaks[0]
    from gable_plane import locate
    front = locate(trial, addition, raw, tags)
    if front:
        addition["face_plane"] = front
    span = crown & (along >= 0.) & (along < extent)
    info = dict(terminal=terminal, extension_m=extent, overhang_m=extra, initial=quad.tolist(),
                initial_height=b["height_m"], initial_rise=b["ridge_rise"], roof=trial["footprint_xz"],
                retained_sides=counts[:count].tolist(), ridge_cells=ridges[:count].tolist(),
                rectified=log, wall=support(tags, active, 32), ridge=support(sources, span, 12),
                profile=fit, gable=addition)
    if min(len(info["wall"]), len(info["ridge"])) < 2:
        return
    return trial, info


def carry_plane(previous, extended, edge, measured):
    """Re-express a plane at the extended wall's midpoint without moving it."""
    original, u, n, length = frame(previous, edge)
    revised, v, normal, after = frame(extended, edge)
    if not np.allclose(u, v, atol=1.e-5) or not np.allclose(n, normal, atol=1.e-5):
        raise ValueError("A clipped endpoint cannot rotate an observed wall")
    shift = revised + v * after * .5 - original - u * length * .5
    coordinate = float(measured["offset"] + shift @ (u * measured["slope"] - n))
    return dict(measured, offset=round(coordinate, 4))


def recover(buildings, aligned, bounds, cloud, obstacles, folder, data, pairs):
    """A refinement, never a proposal for an unobserved or neighbouring house."""
    lookup = {r["building"]: r for r in aligned}
    extra = cloud.get("perimeter")
    if not extra or not len(extra["xyz"]):
        return
    records, base = None, None
    for b in buildings:
        row = lookup.get(b["id"])
        if (not row or row["axis"] != 0 or not b.get("aligned_group") or b.get("stories", 0) < 2 or
                b.get("protected") or b.get("measured") or b.get("height_source") != "stereo" or
                any(w.get("opening_evidence") or w.get("apertures") for w in b["walls"])):
            continue
        quad = np.array(b["footprint_xz"])
        terminal = contacts(quad, bounds)
        if terminal is None or row["wall"].get("grade") is None:
            continue
        a, u, n, length = frame(b, 0)
        if not terminal:
            a, u = quad[1], -u
        if records is None:
            records = prepare(folder, data, max_side=1536.)
            base = (np.vstack([cloud["xyz"], extra["xyz"]]), np.r_[cloud["pairs"], extra["pairs"]])
        sample = margin_samples(records, pairs, a, u, n, b["height_m"], length)
        if sample is None:
            continue
        others = [Polygon(v["footprint_xz"]) for v in buildings if v is not b]
        answer = proposal(b, row, bounds, base, sample, terminal, [*obstacles, *others])
        if answer is None:
            continue
        trial, info = answer
        trial["points_3d"] = [[x, trial["height_m"], z] for x, z in trial["footprint_xz"]]
        trial["terminal_cap"] = dict(edge=1 if terminal else 3, length=info["overhang_m"])
        trial["terminal_gable"] = info["gable"]
        cloud.setdefault("initial_rows", {})[b["id"]] = dict(b)
        b.update(trial)
        row.update(end_recovery=info, corners=info["roof"])


def verify(b, row, pairs, bounds):
    info = row.get("end_recovery")
    if not info:
        if b.get("terminal_cap") or b.get("terminal_gable"):
            raise ValueError("Missing cropped end measurements")
        return
    quad = np.array(info["initial"])
    end = info["terminal"]
    tip = info["extension_m"]
    cap = info["overhang_m"]
    counts = info["retained_sides"]
    ridge = info["ridge_cells"]
    if (contacts(quad, bounds) != end or end not in (0, 1) or not 1.8 <= tip <= 8. or
            cap not in (0., .4) or len(counts) < 7 or len(counts) != len(ridge) or
            min(counts + ridge) < 2 or abs(.4 * (len(counts) - 2) + cap - tip) > .002):
        raise ValueError("Invalid span or discontinuous stereo support at a clipped end")
    axis = quad[end] - quad[1-end]
    if tip > np.linalg.norm(axis) * .28:
        raise ValueError("Clipped end is longer than allowed by the measured row")
    expected = quad.copy()
    expected[[end, 3-end]] += tip * axis / np.linalg.norm(axis)
    new_peak = info["gable"]
    if (not np.allclose(info["roof"], expected, atol=.002) or
            not np.allclose(row["corners"], expected, atol=.002) or
            b.get("terminal_cap") != dict(edge=1 if end else 3, length=cap) or
            b.get("terminal_gable") != new_peak or new_peak not in b.get("stereo_structures", []) or
            new_peak["edge"] != 0 or new_peak["validation_cells"] < 8 or
            new_peak["after_m"] > .35 or new_peak["before_m"] - new_peak["after_m"] < .1899 or
            info["profile"]["cells"] < 35 or info["profile"]["median_error_m"] > .32):
        raise ValueError("Unsupported terminal geometry or missing cross slope")
    counts_by_pair = {}
    for source in info["rectified"]:
        idx = source["pair_index"]
        if (idx in counts_by_pair or not 0 <= idx < len(pairs) or
                pairs[idx]["pair"] != source["pair"] or source["samples"] < 160):
            raise ValueError("Inconsistent stereo source at a cropped end")
        counts_by_pair[idx] = source["samples"]
    for values, lower, initial in ((info["wall"], 32, False), (info["ridge"], 12, True),
                                    (new_peak["evidence"], 18, False)):
        ids = {v["pair_index"] for v in values}
        if len(values) < 2 or len(ids) != len(values) or min(ids) < 0 or max(ids) >= len(pairs):
            raise ValueError("Duplicate or invalid terminal pair")
        for q in values:
            idx = q["pair_index"]
            maximum = pairs[idx]["kept"] if initial else counts_by_pair.get(idx, 0)
            if not lower <= q["samples"] <= maximum:
                raise ValueError("Inconsistent terminal sample count")
