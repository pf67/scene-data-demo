"""Find elevated decks from a continuous slab, rail band and vertical supports."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from stereo_structures import support, runs


def modes(data, low, high, sigma, minimum):
    edges = np.arange(low, high + .07, .07)
    density = gaussian_filter1d(np.histogram(data, edges)[0].astype(float), sigma)
    indices = find_peaks(density, height=minimum, distance=6)[0]
    return [float(edges[i] + .035) for i in sorted(indices, key=lambda i: -density[i])]


def candidates(x, d, y, rgb, pairs, border, length, grade, eave):
    if grade is None or eave - grade < 3.75 or length < 7.:
        return []
    near = (x > 0.) & (x < length) & (d > 1.25) & (d < 3.65)
    usable = near & (y > grade + 1.65) & (y < min(eave - .18, grade + 3.87))
    if usable.sum() < 230:
        return []
    edges = np.arange(0., length + .25, .25)
    def histogram(m):
        return np.histogram(x[m], edges)[0]
    out = []
    for depth in modes(d[usable], 1.15, 3.95, 2., 36.):
        partial = usable & (abs(d - depth) < .42)
        levels = modes(y[partial], grade + 1.35, grade + 3.82, 1.25, 11.)
        for level in levels:
            if not 1.78 < level - grade < 3.05 or level + 1.22 >= eave:
                continue
            if not any(.61 < h - level < 1.25 for h in levels):
                continue
            front = near & (abs(d - depth) < .37)
            liner = front & (abs(y - level) < .29)
            rail = front & (y > level + .50) & (y < level + 1.23)
            low = front & (y < level - .41) & (y > grade + .41)
            lower, upper, posts = [histogram(m) for m in (liner, rail, low)]
            active = ((gaussian_filter1d(lower.astype(float), 1.) >= 3.) &
                      (gaussian_filter1d(upper.astype(float), 1.) >= 1.6))
            for start, stop in runs(active):
                x0, x1 = max(.10, edges[start]), min(length - .10, edges[stop])
                if not 2.25 < x1 - x0 < 10.6:
                    continue
                area = (x > x0) & (x < x1)
                base, lip = area & liner, area & rail
                solid = (base | lip)
                strip = slice(start, stop)
                if (base.sum() < 120 or lip.sum() < 85 or (upper[strip] >= 2).mean() < .60 or
                        (lower[strip] >= 2).mean() < .65 or (posts[strip] >= 8).mean() > .65):
                    continue
                # A pair of independent stereo matches must see the slab and rail.
                slab_votes = support(pairs, base, 22)
                rail_votes = support(pairs, lip, 20)
                witnesses = [q["pair_index"] for q in slab_votes]
                if sum(q["pair_index"] in witnesses for q in rail_votes) < 2:
                    continue
                horizontal = area & (d > .41) & (d < depth - .36) & (abs(y - level) < .27)
                if horizontal.sum() < 32:
                    continue
                # Look for support down to the local ground at both ends. Reject
                # spans that resemble continuous shed walls or a band of foliage.
                wall_mask = area & (abs(d) < .32) & (y > grade + .4) & (y < eave - .45)
                wall_votes = support(pairs, wall_mask, 35)
                if len(wall_votes) < 2:
                    continue
                anchors = []
                for left, right in runs(posts[strip] >= 8):
                    begin, end = edges[start + left], edges[start + right]
                    if end - begin > 1.66:
                        continue
                    pole = low & (x >= begin) & (x < end)
                    votes = support(pairs, pole, 9)
                    if len(votes) < 2 or np.ptp(np.percentile(y[pole], [6, 94])) < .76:
                        continue
                    anchors.append(dict(x=round(float(np.median(x[pole])), 3), sources=votes))
                if (len(anchors) < 2 or anchors[0]["x"] - x0 > .96 or x1 - anchors[-1]["x"] > .96 or
                        np.max(np.diff([p["x"] for p in anchors])) > 5.2):
                    continue
                green = rgb[solid, 1].astype(float) - rgb[solid][:, [0, 2]].mean(axis=1)
                if (green > 16.).mean() > .32:
                    continue
                x0 = max(.10, anchors[0]["x"] - .13)
                x1 = min(length - .10, anchors[-1]["x"] + .13)
                finish = float(np.median(d[base])) + .085
                if not 2.1 < x1 - x0 < 10.45 or not 1.3 < finish < 3.60:
                    continue
                if any(abs((x0 + x1) * .5 - ob["x"]) < (x1 - x0 + ob["width"]) * .5 + .10 for ob in out):
                    continue
                fit = dict(wall=wall_votes, posts=anchors, slab=slab_votes, rail=rail_votes,
                           shelf_points=int(horizontal.sum()), exterior_points=int(border[solid].sum()),
                           samples=int(solid.sum()))
                out.append(dict(kind="balcony", x=round(float((x0 + x1) * .5), 3),
                                width=round(float(x1 - x0), 3), depth=round(finish, 3),
                                top=round(level + .085, 3), rail_fit=fit, evidence=support(pairs, solid)))
    return out


def screens(x, d, y, pairs, feature, eave):
    """Narrow upright sheets above the rail, spanning most of the deck depth."""
    top, depth = feature["top"], feature["depth"]
    x0, x1 = feature["x"] - .5 * feature["width"], feature["x"] + .5 * feature["width"]
    visible = ((x > x0 - .10) & (x < x1 + .10) & (d > .64) & (d < depth + .29) &
               (y > top + 1.14) & (y < eave - .06))
    if visible.sum() < 26 or eave - top < 1.60:
        return []
    ticks = np.arange(x0 - .54, x1 + .58, .12)
    strength = gaussian_filter1d(np.histogram(x[visible], ticks)[0].astype(float), 1.)
    output = []
    for k in find_peaks(strength, height=6., distance=12)[0]:
        center = ticks[k] + .06
        sl = visible & (abs(x - center) < .18)
        votes = support(pairs, sl, 8)
        if len(votes) < 2 or sl.sum() < 26:
            continue
        low, high = np.percentile(d[sl], [7, 93])
        vertical = np.ptp(np.percentile(y[sl], [7, 93]))
        if high - low < .50 * depth or high < .83 * depth or vertical < .33:
            continue
        pos = float(np.clip(np.median(x[sl]), x0 + .08, x1 - .08))
        output.append(dict(x=round(pos, 3), top=round(min(eave - .02, float(np.percentile(y[sl], 93)) + .04), 3),
                           span_m=round(float(high - low), 3), evidence=votes))
    return output


def measure(b, i, origin, axis, normal, length, grade, local, extra, existing):
    """Supplement a fitted wall with its nearby exterior points, not a new neighbourhood."""
    wall = b["walls"][i]
    if (b.get("height_source") != "stereo" or b.get("stories", 1) < 2 or
            wall.get("opening_evidence") == "reviewed" or wall.get("role") == "party_wall" or
            b.get("protected") or b.get("measured") or not wall.get("stereo_openings")):
        return []
    x, d, y, rgb, tags = local
    border = np.zeros(len(x), bool)
    if extra and len(extra["xyz"]):
        p = extra["xyz"]
        xx, dd = ((p[:, ::2] - origin) @ np.stack([axis, normal]).T).T
        mask = (xx > .02) & (xx < length - .02) & (dd > -.32) & (dd < 3.65)
        x = np.r_[x, xx[mask]]
        d = np.r_[d, dd[mask]]
        y = np.r_[y, p[mask, 1]]
        tags = np.r_[tags, extra["pairs"][mask]]
        rgb = np.vstack([rgb, extra["rgb"][mask]])
        border = np.r_[border, np.ones(mask.sum(), bool)]
    ledges = [q for q in existing if q["kind"] == "balcony"]
    add = []
    for trial in candidates(x, d, y, rgb, tags, border, length, grade, b["height_m"]):
        # Never replace a confirmed balcony or combine two overlapping estimates.
        if any(abs(trial["x"] - old["x"]) < (trial["width"] + old["width"]) * .5 + .10 for old in ledges):
            continue
        if not any(abs(group["opening"]["x"] - trial["x"]) < trial["width"] * .5 and
                   abs(group["opening"]["bottom"] - trial["top"]) < .78
                   for group in wall["stereo_openings"]):
            continue
        add.append(trial)
    for ledge in ledges + add:
        candidates_up = screens(x, d, y, tags, ledge, b["height_m"])
        if candidates_up:
            ledge["partitions"] = candidates_up
    return add


def intersects(opening, divider, level):
    return (opening["bottom"] + opening["height"] > level and opening["bottom"] < divider["top"] and
            abs(opening["x"] - divider["x"]) < opening["width"] * .5 + .15)


def place_partitions(wall, feature):
    """If a measured or registered opening conflicts, the opening wins."""
    if not feature.get("partitions"):
        return
    level = feature["top"]
    preserved = list(wall.get("registered_openings", []))
    for key in ("stereo_openings", "partial_openings", "repeated_openings"):
        preserved.extend(g["opening"] for g in wall.get(key, []))
    apertures = wall.get("apertures", [])
    preserved.extend(g for g in apertures if g["kind"] != "window")
    accepted = []
    for item in feature.pop("partitions"):
        if any(intersects(op, item, level) for op in preserved):
            continue
        hidden = [op for op in apertures if intersects(op, item, level)]
        if hidden:
            item["replaced_templates"] = hidden
            apertures = [op for op in apertures if op not in hidden]
            wall["apertures"] = apertures
        accepted.append(item)
    if accepted:
        feature["partitions"] = accepted


def check(feature, wall, height, pairs, perimeter):
    """Require independent support and geometry for every newly attached element."""
    def support_ids(values, minimum):
        ids = {v["pair_index"] for v in values}
        if (len(ids) < 2 or len(ids) != len(values) or min(ids) < 0 or max(ids) >= len(pairs) or
                any(not minimum <= v["samples"] <= pairs[v["pair_index"]]["kept"] for v in values)):
            raise ValueError("Incomplete stereo evidence for a balcony")
        return ids

    x0 = feature["x"] - feature["width"] * .5
    x1 = feature["x"] + feature["width"] * .5
    if "rail_fit" in feature:
        fit = feature["rail_fit"]
        slab = support_ids(fit["slab"], 22)
        rail = support_ids(fit["rail"], 20)
        support_ids(fit["wall"], 35)
        positions = [p["x"] for p in fit["posts"]]
        for pole in fit["posts"]:
            support_ids(pole["sources"], 9)
        if (len(slab & rail) < 2 or fit["shelf_points"] < 32 or fit["samples"] < 205 or
                not 0 <= fit["exterior_points"] <= min(fit["samples"], perimeter) or
                len(positions) < 2 or min(np.diff(positions)) <= 0 or max(np.diff(positions)) > 5.2 or
                not 0. <= positions[0] - x0 <= .14 or not 0. <= x1 - positions[-1] <= .14 or
                not any(abs(g["opening"]["x"] - feature["x"]) < feature["width"] * .5 and
                        abs(g["opening"]["bottom"] - feature["top"]) < .78
                        for g in wall.get("stereo_openings", []))):
            raise ValueError("Inconsistent wall, rail or support post")
    for item in feature.get("partitions", []):
        support_ids(item["evidence"], 8)
        if (not x0 < item["x"] < x1 or not feature["top"] + 1.14 < item["top"] < height or
                item["span_m"] + .001 < .50 * feature["depth"] or
                any(intersects(op, item, feature["top"]) for op in wall.get("apertures", []))):
            raise ValueError("Balcony partition is unsupported or cuts through an opening")
