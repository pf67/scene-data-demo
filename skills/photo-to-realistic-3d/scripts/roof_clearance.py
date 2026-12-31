"""Measure inter-building roof rim intersections on the delivered triangle meshes."""
from __future__ import annotations


def fit_overhangs(spec, *, conservative=False):
    """Keep an air gap between adjacent houses without changing their footprint or roof pitch."""
    from shapely.geometry import LineString, Polygon
    buildings = spec["buildings"]
    polygons = [Polygon(b.get("roof_xz") or [p[::2] for p in b["points_3d"]]) for b in buildings]
    adjusted = []
    for i, (b, poly) in enumerate(zip(buildings, polygons)):
        if b.get("ridge_rise", 0) <= .05 and b.get("archetype") not in ("blue_shed", "metal_shed"):
            continue
        near = [o for j, o in enumerate(polygons) if i != j and poly.distance(o) < 1.5]
        if not near:
            continue
        factors = []
        points = list(poly.exterior.coords)
        for a, end in zip(points, points[1:]):
            edge = LineString([a, end])
            gap = min(edge.distance(o) for o in near)
            # Default diagonal extension is hypot(.42, .34). Reserve space for edge trims.
            budget = .44 * gap - .055
            if conservative:
                budget = .32 * min(poly.distance(o) for o in near) - .055
            factors.append(round(min(1., max(.025, budget / .55)), 5))
        if min(factors) < 1.:
            b["eave_factors"] = factors
            adjusted.append(b["id"])
    return adjusted


def overlaps(a, b, tol=1e-5):
    """Triangle separating-axis test, including in-plane edge normals for coplanar pairs."""
    import numpy as np
    amin, amax = a.min(axis=1), a.max(axis=1)
    bmin, bmax = b.min(axis=1), b.max(axis=1)
    for row in range(0, len(a), 16):
        x = slice(row, row+16)
        ia, ib = np.nonzero(((amax[x, None, :] >= bmin - tol) &
                             (amin[x, None, :] <= bmax + tol)).all(axis=2))
        if not len(ia):
            continue
        left = a[ia+row].astype(float)
        right = b[ib].astype(float)
        le = np.roll(left, -1, axis=1) - left
        re = np.roll(right, -1, axis=1) - right
        ln = np.cross(le[:, 0], le[:, 1])[:, None, :]
        rn = np.cross(re[:, 0], re[:, 1])[:, None, :]
        cross = np.cross(le[:, :, None, :], re[:, None, :, :]).reshape(-1, 9, 3)
        axes = np.concatenate([ln, rn, cross, np.cross(ln, le), np.cross(rn, re)], axis=1)
        axis_len = np.linalg.norm(axes, axis=2)
        l = axes @ left.transpose(0, 2, 1)
        r = axes @ right.transpose(0, 2, 1)
        gap = np.maximum(l.min(axis=2)-r.max(axis=2), r.min(axis=2)-l.max(axis=2))
        if np.any(np.all((gap <= tol * axis_len) | (axis_len < 1.e-9), axis=1)):
            return True
    return False


def roof_contacts(shells, rim_parts):
    """Associate joined overhangs to their owners via the shared interior eave vertices."""
    from collections import Counter
    from itertools import combinations
    import numpy as np

    def key(v):
        return tuple(np.rint(v * 1000).astype(int))

    owners = {}
    for name, tri in shells.items():
        # Only the upper region can be in contact with an eave.
        pts = tri[tri[:, :, 1].max(axis=1) > 1.9]
        for v in np.unique(pts.reshape(-1, 3), axis=0):
            owners[key(v)] = name
    rims = {}
    unmatched = 0
    for part in rim_parts:
        votes = Counter(owners.get(key(v)) for v in np.unique(part.reshape(-1, 3), axis=0))
        votes.pop(None, None)
        if not votes or max(votes.values()) < 2:
            unmatched += 1
            continue
        name = votes.most_common(1)[0][0]
        rims.setdefault(name, []).append(part)
    rims = {name:np.concatenate(parts) for name, parts in rims.items()}
    bounds = {}
    for name, tri in shells.items():
        full = np.concatenate([tri, rims[name]]) if name in rims else tri
        bounds[name] = (full.min(axis=(0,1)), full.max(axis=(0,1)))
    contacts = []
    for x,y in combinations(shells, 2):
        l0,l1 = bounds[x]
        r0,r1 = bounds[y]
        if np.any(l0 > r1 + 1.e-5) or np.any(r0 > l1 + 1.e-5):
            continue
        hits = []
        if x in rims and y in rims and overlaps(rims[x], rims[y]):
            hits.append("rim_rim")
        if x in rims and overlaps(rims[x], shells[y]):
            hits.append("first_rim_shell")
        if y in rims and overlaps(rims[y], shells[x]):
            hits.append("second_rim_shell")
        if hits:
            contacts.append(dict(first=x, second=y, types=hits))
    return dict(checked_rims=len(rims), unmatched_parts=unmatched, pairs=contacts)
