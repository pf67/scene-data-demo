"""Recover reflected or shaded bright windows from independent, depth-checked views."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from facade_scan import PAD, PPM


def _rects(patch, threshold, neutral):
    # A horizontal sill can connect the panes. Keep tall, narrow components.
    mask = (patch.gray >= threshold) & neutral & ~patch.blocked
    core = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(core, connectivity=8)[2][1:]
    return sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats
                  if .30*PPM <= w <= 1.18*PPM and .76*PPM <= h <= 2.20*PPM and
                  h > 1.24*w and area >= .76*w*h)


def _witness(p, panes, grade, length, height):
    x, y, w, h = np.array(panes).T
    centers = x + .5 * (w - 1)
    spacing = np.diff(centers)
    pitch = spacing.mean()
    if (np.ptp(y) > .17*PPM or np.ptp(y+h) > .21*PPM or
            not .49*PPM <= pitch <= 1.20*PPM or np.ptp(spacing) > .19*pitch or
            w.min() < .6*w.max() or (x[1:]-x[:-1]-w[:-1] < 1).any()):
        return None
    c = float(centers.mean())
    lo, hi = round(c-1.5*pitch), round(c+1.5*pitch)
    bot, top = int(np.median(y)), int(np.median(y+h))
    if (lo < PAD+.14*PPM or hi > PAD+(length-.14)*PPM or
            bot < PAD+(grade+.45)*PPM or bot > PAD+(grade+1.98)*PPM or
            top > PAD+(height-.08)*PPM or top-bot < .79*PPM):
        return None
    sl = np.s_[bot:top, lo:hi]
    good = p.valid[sl] & ~p.blocked[sl]
    cover = float(good.mean())
    block = float(p.blocked[sl].mean())
    if (cover < .66 or block > .10 or any(p.valid[b:b+d, a:a+c].mean() < .52
                                               for a,b,c,d in panes)):
        return None
    count = len(np.unique(np.rint(p.uv[sl][good]), axis=0))
    if count < 100:
        return None
    # Both mullions must be substantially darker than the neighbouring cores,
    # with a brighter blue channel than the wall around the frame.
    band = slice(bot+3, top-3)
    panel = np.array([p.gray[band, a+2:a+b-2].mean(axis=1) for a,b in zip(x,w)])
    contrast = []
    for j in range(2):
        divider = p.gray[band, x[j]+w[j]-1:x[j+1]+1].min(axis=1)
        gap = np.minimum(panel[j], panel[j+1])-divider
        if np.mean(gap > 22.) < .68:
            return None
        contrast.append(float(np.median(gap)))
    rgb = p.color
    core = np.median([np.median(rgb[band, a+2:a+b-2], axis=(0,1)) for a,b in zip(x,w)], axis=0)
    margins = [rgb[band, lo-6:lo-1], rgb[band, hi+1:hi+6], rgb[bot-7:bot-2, lo:hi]]
    blues = np.asarray([core[2]-np.median(q[:,:,2]) for q in margins])
    if np.median(blues) < 10 or blues[-1] < 7:
        return None
    # Confirm a real top edge. A white run extending into a soffit is ambiguous.
    lintel = np.percentile(p.gray[top-1:top+5, lo:hi].min(axis=0), 65)
    if np.min(np.median(panel,axis=1)) - lintel < 12:
        return None
    return dict(camera=p.camera, x=round((c-PAD)/PPM, 3), width=round(float(3*pitch/PPM), 3),
                bottom=round((bot-PAD-1)/PPM, 3), height=round((top-bot+2)/PPM, 3),
                panes=[list(q) for q in panes], pixels=count, coverage=round(cover, 3),
                occlusion=round(block, 3), contrast=[round(z, 2) for z in contrast],
                color=np.rint(core).astype(int).tolist(),
                polygon=np.round(p.uv[[bot, bot, top, top], [lo, hi, hi, lo]].astype(float), 2).tolist())


def bright_triples(patches, grade, length, height):
    """Keep one vote per camera. Require three consistent outlines, not a bright blob."""
    choices = []
    for p in patches:
        if p.quality < 7. or p.facing < .42:
            continue
        rgb = p.color.astype(np.int16)
        neutral = (rgb[:,:,2] >= rgb[:,:,0]-3) & (2*rgb[:,:,1]-rgb[:,:,0]-rgb[:,:,2] <= 22)
        voted = []
        for threshold in (230, 212, 194, 176):
            panes = _rects(p, threshold, neutral)
            for first, a in enumerate(panes):
                near = [b for b in panes[first+1:] if b[0] <= a[0]+2.6*PPM and abs(b[1]-a[1]) <= .17*PPM]
                for b, c in combinations(near, 2):
                    q = _witness(p, (a, b, c), grade, length, height)
                    if not q or any(abs(cand['x']-q['x']) < .5*q['width'] for cand in voted):
                        continue
                    # Never select three panes from a longer, equally spaced railing.
                    spacing = q["width"]*PPM/3.
                    if any(min(abs((r[0]-a[0])+spacing), abs((r[0]-c[0])-spacing)) < .2*spacing
                           and abs(r[1]-a[1]) < .18*PPM and abs(r[3]-a[3]) < .21*PPM
                           for r in panes):
                        continue
                    voted.append(q)
        choices.extend(voted)
    result = []
    eyes = {p.camera:p.eye for p in patches}
    fields = ('x','bottom','width','height')
    def box(q):
        return np.array([q[f] for f in fields])
    for q in choices:
        votes = {}
        for other in choices:
            if (np.abs(box(q)-box(other)) <= [.16,.16,.25,.22]).all():
                votes.setdefault(other['camera'], other)
        if len(votes)<3:
            continue
        rows = list(votes.values())
        data = np.asarray([box(row) for row in rows])
        gap = max(np.linalg.norm(eyes[a]-eyes[b]) for a,b in combinations(votes, 2))
        if not np.isfinite(gap) or gap < 1.25 or (np.ptp(data,axis=0) > [.25,.23,.32,.27]).any():
            continue
        outer = np.round(np.median(data, axis=0), 3).tolist()
        if any(abs(outer[0]-r['box'][0]) < .5*outer[2] for r in result):
            continue
        result.append(dict(kind="window", box=outer, witnesses=rows, gap_m=round(float(gap), 3),
                           divisions=3, bright_panes=True, confidence=round(float(np.median([r["coverage"]*(1-r["occlusion"]) for r in rows])), 3)))
    return result


def verify_pane_boxes(buildings, meshes):
    """Require three closed inset solids per approved bright frame, not just one flat quad."""
    from stereo_envelope import frame
    from itertools import product
    from collections import Counter

    tri = np.asarray(meshes.get("Detail_Window_LightPanes", np.empty((0, 3, 3))), float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
        raise ValueError("Invalid bright pane mesh")
    used = np.zeros(len(tri), bool)
    signs = np.array(list(product((-1, 1), repeat=3)))
    panes = 0
    for b in buildings:
        for i, w in enumerate(b["walls"]):
            for group in w.get("stereo_openings", []):
                if not group.get("bright_panes"):
                    continue
                op = group["opening"]
                start, u, n, _ = frame(b, i)
                dims = np.array([op["width"]/3-.018, op["height"]-.02, .055])
                mid = np.mean(tri, axis=1)
                for delta in (-1, 0, 1):
                    x = op["x"]+delta*op["width"]/3
                    origin = start+x*u-(op["depth"]-.027)*n
                    centre = np.array([origin[0], op["bottom"]+op["height"]/2, origin[1]])
                    axes = np.array([[u[0], 0., u[1]], [0., 1., 0.], [n[0], 0., n[1]]])
                    near = np.all(abs((mid-centre)@axes.T) < dims/2+.003, axis=1)
                    if near.sum() != 12 or used[near].any():
                        raise ValueError("Bright pane must be a separate closed box")
                    points = (tri[near]-centre)@axes.T
                    distance = np.linalg.norm(points[:, :, None]-signs*dims/2, axis=3)
                    idx = distance.argmin(axis=2)
                    if distance.min(axis=2).max() > .003 or len(np.unique(idx)) != 8:
                        raise ValueError("Bright pane offset, thickness or dimensions changed")
                    # A valid box has two triangles on each side and two uses of each edge.
                    sides, edges = Counter(), Counter()
                    for row in idx:
                        const, = np.where(np.ptp(signs[row], axis=0) == 0)
                        if len(const) != 1 or len(set(row)) != 3:
                            raise ValueError("Bright pane triangle cuts across the solid")
                        axis = const[0]
                        sides[axis, signs[row[0], axis]] += 1
                        edges.update(tuple(sorted(pair)) for pair in combinations(row, 2))
                    if (len(sides) != 6 or set(sides.values()) != {2}
                            or len(edges) != 18 or set(edges.values()) != {2}):
                        raise ValueError("Open or duplicate bright pane faces")
                    used[near] = True
                    panes += 1
    if not used.all():
        raise ValueError("Unbound bright pane in exported mesh")
    return panes
