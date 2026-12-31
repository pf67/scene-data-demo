"""Find conflicts between generated door clearances and low vegetation."""
from __future__ import annotations

import sys
from preflight import runtime


def entrances(spec):
    import numpy as np
    sys.path.insert(0, str(runtime() / "tools/blender_village"))
    try:
        from facade_geometry import wall_openings
    finally:
        sys.path.pop(0)
    for b in spec["buildings"]:
        top = np.asarray(b["points_3d"], float)
        boundary = top[:, [0, 2]]
        for i, a in enumerate(boundary):
            side = boundary[(i + 1) % len(top)] - a
            length = float(np.linalg.norm(side))
            if length < 3:
                continue
            u = side / length
            n = np.array([-u[1], u[0]])
            if n @ (a - boundary.mean(axis=0)) < 0:
                n *= -1
            for opening in wall_openings(b, i, length, float(top[i, 1])):
                if opening.kind in ("door", "shutter"):
                    yield b["id"], i, a + u * opening.x, u, n, opening.width


def access_report(spec):
    """Test a circular shrub footprint against the first 1.2 m in front of each doorway."""
    import numpy as np
    plants = spec.get("shrubs", [])
    centers = np.array([p["xz"] for p in plants], float).reshape(-1, 2)
    radius = np.array([p["radius_m"] for p in plants], float)
    conflicts = []
    blocked = set()
    total = 0
    for house, edge, center, along, outward, width in entrances(spec):
        total += 1
        offset = centers - center
        side = np.maximum(0., np.abs(offset @ along) - width / 2)
        depth = offset @ outward
        forward = np.maximum(-depth, depth - 1.2).clip(min=0.)
        indices = np.flatnonzero(np.hypot(side, forward) < radius).tolist()
        if indices:
            blocked.update(indices)
            conflicts.append(dict(house=house, edge=edge, door_xz=center.round(3).tolist(), shrubs=indices))
    return dict(entrances=total, blocked=len(conflicts), shrubs=sorted(blocked), conflicts=conflicts)


def clear_access(spec, report):
    """Exclude conflicting procedural guesses, retaining the exact original rows for review."""
    blocked = set(report["shrubs"])
    plants = spec["shrubs"]
    removed = [p for i, p in enumerate(plants) if i in blocked]
    if any(p.get("protected") or p.get("measured") for p in removed):
        raise ValueError("A measured plant overlaps an inferred door. Check the facade manually.")
    spec["shrubs"] = [p for i, p in enumerate(plants) if i not in blocked]
    return removed
