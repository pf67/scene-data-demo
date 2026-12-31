"""Measure the front plane of a cross gable independently of the slope apex."""
from __future__ import annotations

import numpy as np
from stereo_envelope import frame


def locate(building, feature, xyz, pairs):
    """Find consistent returns in the vertical face between two measured slopes."""
    if (feature["kind"] != "cross_gable" or feature.get("small") or
            feature["rise"] < 1.45 or feature["width"] < 3. or not len(xyz)):
        return
    a, u, n, _ = frame(dict(footprint_xz=building.get("roof_xz", building["footprint_xz"])), feature["edge"])
    rise, width, reach = feature["rise"], feature["width"], feature["depth"]
    elevation = xyz[:, 1] - building["height_m"]
    band = (elevation > -.05) & (elevation < rise)
    x, d = ((xyz[band, ::2] - a) @ np.stack([u,-n]).T).T
    x -= feature["x"]
    z, source = elevation[band], pairs[band]
    # Discard the part shared with the main roof, the apex and the fascia.
    mask = ((d > -.65) & (d < 1.45) & (z > d * rise / reach + .12) &
            (z < rise - abs(x)*2.*rise/width - .23))
    if mask.sum() < 120:
        return
    votes = []
    for idx in np.unique(source[mask]):
        selection = mask & (source == idx)
        if selection.sum() < 35:
            continue
        low, median, high = np.percentile(d[selection], [25,50,75])
        lateral = np.ptp(np.percentile(x[selection], [10,90]))
        vertical = np.ptp(np.percentile(z[selection], [10,90]))
        if lateral < width*.23 or vertical < .32 * rise:
            continue
        votes.append(dict(pair_index=int(idx), samples=int(selection.sum()), offset=round(float(median),4),
                          lower=round(float(low),4), upper=round(float(high),4),
                          lateral_m=round(float(lateral),3), vertical_m=round(float(vertical),3)))
    if (len(votes) < 2 or sum(q['samples'] for q in votes) < 120 or min(q["lower"] for q in votes) < .10 or
            any(q["upper"] - q["lower"] > .44 for q in votes) or
            np.ptp([q["offset"] for q in votes]) > .17):
        return
    offset = round(float(np.median([q["offset"] for q in votes])), 4)
    if not .20 <= offset <= min(.92, .30*reach):
        return
    return dict(inward_m=offset, rise_at_base_m=round(offset * rise / reach,4), sources=votes)


def add_faces(b, features, xyz, pairs, extra):
    """Use peripheral samples only for measured buildings at the boundary."""
    if (not b.get("aligned_group") or b.get("protected") or b.get("measured") or
            b.get("height_source") != "stereo"):
        return
    if extra and len(extra["xyz"]):
        quad = np.asarray(b.get("roof_xz", b["footprint_xz"]))
        centre = quad.mean(0)
        m = np.linalg.norm(extra["xyz"][:,::2] - centre, axis=1) < np.linalg.norm(quad-centre, axis=1).max()+2.
        if m.any():
            xyz = np.vstack([xyz, extra["xyz"][m]])
            pairs = np.r_[pairs, extra["pairs"][m]]
    for feature in features:
        result = locate(b, feature, xyz, pairs)
        if result:
            feature["face_plane"] = result


def verify(b, feature, pairs):
    fit = feature["face_plane"]
    votes = fit["sources"]
    indices = {q["pair_index"] for q in votes}
    if (not b.get("aligned_group") or feature.get("small") or
            feature["kind"] != "cross_gable" or len(indices) != len(votes) or
            len(indices) < 2 or min(indices) < 0 or max(indices) >= len(pairs)):
        raise ValueError("A recessed gable lacks independent support")
    offsets = [q["offset"] for q in votes]
    depth = round(float(np.median(offsets)), 4)
    rise = round(depth * feature["rise"] / feature["depth"], 4)
    if (not .20 <= depth <= min(.92, .30 * feature["depth"]) or
            not np.isclose(fit["inward_m"], depth, atol=.00001) or
            not np.isclose(fit["rise_at_base_m"], rise, atol=.00001) or
            np.ptp(offsets) > .17 or sum(q["samples"] for q in votes) < 120):
        raise ValueError("Inconsistent gable plane or fascia height")
    for v in votes:
        if (not 35 <= v["samples"] <= pairs[v["pair_index"]]["kept"] or
                not .10 <= v["lower"] <= v["offset"] <= v["upper"] or v["upper"] - v["lower"] > .44 or
                v["vertical_m"] + .001 < .32 * feature["rise"] or
                v["lateral_m"] + .001 < .23 * feature["width"]):
            raise ValueError("Incomplete vertical-face measurements")
