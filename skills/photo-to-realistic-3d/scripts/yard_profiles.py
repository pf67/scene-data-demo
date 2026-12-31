"""Measure the ground independently of changes in paving colour and of the wall template."""
from __future__ import annotations

from itertools import combinations
import numpy as np


def yard_profile(records, border, length):
    """A strip outside the rail detects a continuing grade even behind a tree shadow."""
    from scipy.ndimage import gaussian_filter1d
    step = .85
    cells = {}
    eyes = {r["cam"]: r["eye"] for r in records}
    for r in records:
        x, y, d = r["x"], r["y"], r["d"]
        dt = y - (border["base"] + x * border["slope"])
        mask = ((x >= -.24) & (x <= length + .24) & (d > 3.52) & (d < 5.72)
                & (abs(dt) < .62))
        xx, yy, dd = x[mask], y[mask], d[mask]
        cols = np.floor(xx / step).astype(int)
        for c in np.unique(cols):
            k = cols == c
            if c < 0 or k.sum() < 18 or np.ptp(np.percentile(dd[k], [9, 91])) < .66:
                continue
            lo, level, hi = np.percentile(yy[k], [15, 50, 85])
            if hi - lo > .29:
                continue
            cells.setdefault(int(c), []).append(dict(camera=r["cam"], level=round(float(level), 3),
                                                       samples=int(k.sum())))
    accepted = []
    for c, samples in sorted(cells.items()):
        ref = np.median([s["level"] for s in samples])
        ok = [s for s in samples if abs(s["level"] - ref) < .155]
        if len(ok) < 2 or max(np.linalg.norm(eyes[a["camera"]] - eyes[b["camera"]])
                              for a, b in combinations(ok, 2)) < .8:
            continue
        accepted.append(dict(column=c, views=ok))
    if (len(accepted) < 11 or len({s["camera"] for v in accepted for s in v["views"]}) < 3 or
            max(np.diff([s["column"] for s in accepted])) > 4):
        return None
    pos = np.array([s["column"] for s in accepted])
    if (pos[-1] - pos[0] + 1) * step < .61 * length:
        return None
    levels = np.array([np.median([v["level"] for v in s["views"]]) for s in accepted])
    # The ground beside the wall is sampled independently by the gravel/grass boundary.
    # Use these observations to retain the short ramp to the bottom of each staircase.
    border_cells = [(s["column"]+.5)*border["step"] for s in border["samples"]]
    strip = [np.median([q["grade"] for q in s["witnesses"]]) for s in border["samples"]]
    common = ((pos+.5)*step >= border_cells[0]) & ((pos+.5)*step <= border_cells[-1])
    if common.sum() < 5 or np.median(abs(levels[common] - np.interp(
            (pos[common]+.5)*step, border_cells, strip))) > .22:
        return None
    all_x = (np.arange(pos[0], pos[-1]+1)+.5)*step
    outer = gaussian_filter1d(np.interp(all_x, (pos+.5)*step, levels), 1.24, mode="nearest")
    inner = np.interp(all_x, border_cells, strip)
    support = np.minimum(all_x-border_cells[0], border_cells[-1]-all_x)
    inner = outer + np.clip(inner-outer, -.29, .29)*np.clip(1.+support/2.3, 0., 1.)
    inner = gaussian_filter1d(inner, .96, mode="nearest")
    if (min(inner) < .05 or max(inner) > 1.72 or np.max(abs(np.diff(inner))) > .19 or
            np.max(abs(np.diff(outer))) > .19):
        return None
    return dict(first=round(float(all_x[0]), 3), step=step, near=inner.round(4).tolist(),
                far=outer.round(4).tolist(), observations=accepted,
                inferred=["small_intervals","boundary_transition","soil_under_structures"])


def fixed_openings(wall):
    seen = list(wall.get("registered_openings", ()))
    for field in ("stereo_openings", "partial_openings", "repeated_openings", "revisit_openings"):
        seen.extend(r["opening"] for r in wall.get(field, ()))
    seen.extend(wall.get("service_layout", {}).get("landing_access", ()))
    if wall.get("porch"):
        seen.append(wall["porch"]["access"]["opening"])
    return seen


def above_ground(wall, original, border, wing=None):
    """Move only a default sill. Never shift a photographed jamb to improve an estimate."""
    from facade_scan import conflicts
    fixed = fixed_openings(wall)
    band = border["profile"]
    x = band["first"] + band["step"] * np.arange(len(band["near"]))
    output = []
    for o in original:
        if o in fixed:
            output.append(o)
            continue
        level = float(np.interp(o["x"], x, band["near"]))
        if wing and wing["start"] <= o["x"] <= wing["end"]:
            # The normal storey template is invalid in the low half of a split volume.
            continue
        if o["kind"] not in ("window", "door") or not x[0]-.5 <= o["x"] <= x[-1]+.5:
            output.append(o)
            continue
        bottom = round(level + (.33 if o["kind"] == "window" else .065), 3)
        if bottom <= o["bottom"]:
            output.append(o)
            continue
        new = dict(o, bottom=bottom)
        if any(conflicts(new, p) for p in original if p != o):
            new["height"] = round(o["height"] + o["bottom"] - bottom, 3)
            minimum = 1.77 if o["kind"] == "door" else .74
            if new["height"] < minimum:
                continue
        output.append(new)
    if wing and wing.get("low_window"):
        output.append(wing["low_window"]["opening"])
    return output


def align_templates(buildings, *, verify=False):
    """Bind final inferred window heights to the ground without changing stereo openings."""
    from facade_geometry import wall_openings
    from stereo_envelope import frame
    from stepped_shell import geometry, keep_opening
    outcome=[]
    for b in buildings:
        rows = b.get("revisit_structures", ())
        wing = next((r for r in rows if r["kind"]=="lower_landing"), None)
        for row in rows:
            if row["kind"]!="ground_border" or not row.get("profile"):
                continue
            i=row["edge"]
            wall=b["walls"][i]
            if wall.get("opening_evidence")=="reviewed" or "apertures" not in wall:
                raise ValueError("A measured threshold cannot replace a reviewed wall")
            if not verify:
                wall["pre_grade"]=list(wall["apertures"])
            local=wing if wing and wing["edge"]==i else None
            original=wall["pre_grade"]
            adjusted=above_ground(wall,original,row,local)
            if verify and adjusted!=wall["apertures"]:
                raise ValueError("Templated openings disagree with the local ground")
            if not verify:
                wall["apertures"]=adjusted
            ops=wall_openings(b,i,frame(b,i)[-1],b["height_m"])
            if local:
                geo=geometry(b)
                if any(not keep_opening(b,i,op,geo) for op in ops):
                    raise ValueError("A window intersects the low roof")
            outcome.append(dict(building=b["id"],edge=i,cells=len(row["profile"]["observations"]),
                                retired_templates=[o for o in original if o not in adjusted],
                                adjusted_templates=[o for o in adjusted if o not in original
                                    and not (local and local["low_window"] and o==local["low_window"]["opening"])]))
    return outcome
