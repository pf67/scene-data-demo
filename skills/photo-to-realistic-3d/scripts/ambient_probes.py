"""Fit-view shadow and sun readings for a single, scene-wide skylight search."""
from __future__ import annotations

import numpy as np
from wall_fusion import adequate_resolution, clean, support_area


def select(rows, limit=3):
    """Prefer distinct walls. A burst from one camera direction must not dominate."""
    chosen, seen = [], set()
    while rows and len(chosen) < limit:
        def merit(row):
            return sum((.13 if (r["building"], r["edge"]) in seen else 1.)
                       * min(1., r["support"] / 200.) for r in row["regions"])
        best = max(rows, key=merit)
        if not any((r["building"], r["edge"]) not in seen for r in best["regions"]):
            break
        chosen.append(best)
        seen.update((r["building"], r["edge"]) for r in best["regions"])
        rows = [r for r in rows if r["camera"] != best["camera"]]
    return chosen if len(chosen) >= 2 else []


def probes(buildings, layout, cameras, survey, patches):
    """No lighting or camera decisions from holdouts, missing range or interpolated wall pixels."""
    items = {}
    for c, photo in zip(cameras[1:], survey["views"], strict=True):
        if (c.get("holdout") or photo["role"] != "fit" or photo["provenance"] != "photo" or
                not c.get("survey_view") or c.get("provenance") != "photo"):
            continue
        w, h = c["width"], c["height"]
        factor = min(1., 600. / max(w, h))
        items[c["cam_key"]] = dict(camera=c["cam_key"], size=[round(w*factor), round(h*factor)],
                                   image_size=[w, h], regions=[])
    for b in buildings:
        for i, wall in enumerate(b["walls"]):
            plane = layout.get(b["id"], {}).get("planes", {}).get(str(i))
            if (plane is None or wall.get("role") == "party_wall" or
                    not wall.get("swatch", "").startswith("plaster_")):
                continue
            for patch in patches.get((b["id"], i), []):
                row = items.get(patch.camera)
                if not row or patch.facing < .36:
                    continue
                field, gross = support_area(b, i, plane, patch.gray.shape)
                use = clean(patch, field) & adequate_resolution(patch)
                scale = np.array(row["size"]) / row["image_size"]
                for level, mask in (("shade", patch.gray < 144), ("sun", patch.gray > 168)):
                    ok = use & mask
                    if ok.sum() < max(50, .025 * gross.sum()):
                        continue
                    xy = np.floor((patch.uv[ok] + .5) * scale).astype(int)
                    coords, idx = np.unique(xy, axis=0, return_index=True)
                    valid = ((coords >= 0) & (coords < row["size"])).all(axis=1)
                    n = int(valid.sum())
                    if n < 65:
                        continue
                    target = np.median(patch.color[ok][idx[valid]], axis=0)
                    keep = np.linspace(0, n-1, min(n, 112), dtype=int)
                    row["regions"].append(dict(building=b["id"], edge=i, level=level, support=n,
                                               xy=coords[valid][keep].tolist(), rgb=target.tolist()))
    return select([r for r in items.values() if any(q["level"] == "shade" for q in r["regions"])])
