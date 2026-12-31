"""Smooth yard grades from separately triangulated near-wall and grass measurements.

No photo, depth or scene-specific name is used at runtime. Both the exporter and
the independent CPU check reconstruct these same terrain points.
"""
from __future__ import annotations

import numpy as np


def smooth(t):
    x = np.clip(t, 0., 1.)
    return x * x * (3. - 2.*x)


def end_points(b):
    """Follow the measured near and far ground profiles around a hipped end."""
    from structure_solids import basis
    row=b["end_apron"]
    i=row["edge"]
    origin,axes=basis(b,dict(kind="ground",edge=i))
    width=b["walls"][i]["length_m"]
    neighbour=row.get("adjacent")
    last=neighbour["x"]+neighbour["width"] if neighbour else width
    def elevation(track,d):
        distances=[.55]+[q["distance_m"]for q in track["profiles"]]
        h=[track["grade"]]+[q["height_m"] for q in track["profiles"]]
        return np.interp(d,distances,h)
    x,d=np.meshgrid(np.linspace(-3.3,last+3.85,round((last+7.15)/.43)+1),np.linspace(-4.62,8.72,36))
    y=elevation(row,d)
    if neighbour:
        local=elevation(neighbour,d-neighbour["d"])
        # Taper to the observed garage drive without burying the threshold.
        local=np.minimum(local,neighbour["grade"]-.15)
        mix=smooth((x-width+.18)/(neighbour["x"]-width+.36))
        y=y+(local-y)*mix
        back=((d+4.62)/(4.21+neighbour["d"]*mix))
    else:
        back=(d+4.62)/4.21
    fade=smooth(np.minimum(np.minimum((x+3.3)/3.38,(last+3.85-x)/4.32),
                           np.minimum(back,(8.72-d)/3.38)))
    h=-.02+fade*np.maximum(.0,y+.02)
    points=np.stack([x,h,d],axis=2).reshape(-1,3)
    return (points@axes+origin).round(5).tolist()


def extent(f):
    q = f["profile"]
    return q["first"]-4.4, q["first"]+q["step"]*(len(q["near"])-1)+4.4


def profile_values(b, f, x, d):
    q = f["profile"]
    start, end = extent(f)
    xx = q["first"] + q["step"] * np.arange(len(q["near"]))
    near = np.interp(x, xx, q["near"])
    far = np.interp(x, xx, q["far"])
    for o in b["walls"][f["edge"]].get("apertures", []):
        # Small local changes near a real threshold must not cut gullies
        # across the whole lawn. Unmeasured sills have already been raised.
        dx = np.maximum(0., abs(x-o["x"]) - .5*o["width"] - .18)
        near = np.minimum(near, o["bottom"] - .055 + dx*.29)
    for obj in b.get("revisit_structures", ()):
        if obj["edge"] != f["edge"] or obj["kind"] not in ("lower_landing", "plant_box"):
            continue
        toe = obj["x"]+obj.get("stair_side", 0)*(.5*obj["width"]+obj.get("run", 0.))
        emphasis = smooth((1.18-abs(x-toe))/.54)
        near = near + emphasis*(obj["grade"]-near)
    grade = near + (far-near)*smooth((d-1.25)/3.17)
    weight = smooth(np.minimum(np.minimum((x-start)/4.25, (end-x)/4.25),
                               np.minimum((d+2.65)/2.62, (9.85-d)/5.48)))
    return -.02 + weight*np.maximum(0., grade+.02)


def yard_points(b, f):
    from structure_solids import basis
    lo, hi = extent(f)
    org, axes = basis(b, f)
    x, d = np.meshgrid(np.linspace(lo, hi, round((hi-lo)/.406)+1), np.linspace(-2.65, 9.85, 33))
    points = np.stack([x, profile_values(b, f, x, d), d], axis=2).reshape(-1,3)
    return (points@axes+org).round(5).tolist()


def joined_yard(row, buildings):
    """At a junction both triangulations must use the same continuous physical surface."""
    from structure_solids import basis
    result = np.array(row["points"], dtype=float)
    for b in buildings:
        for f in b.get("revisit_structures", ()):
            if f["kind"] != "ground_border" or not f.get("profile"):
                continue
            origin, axes = basis(b, f)
            x, _, d = ((result-origin)@axes.T).T
            a, z = extent(f)
            if x.max() < a or x.min() > z or d.max() < -2.65 or d.min() > 9.85:
                continue
            result[:,1] = np.maximum(result[:,1], profile_values(b, f, x, d))
    return dict(row, points=result.round(5).tolist())


def blend_point_sets(patches, row):
    """Interpolate the adjacent apron on the few shared terrain grid cells."""
    from itertools import product
    points = np.array(row["points"])
    for old in patches:
        a,b = old["shape"]
        v = np.array(old["points"],dtype=float).reshape(a,b,3)
        base = v[0,0,::2]
        axes = np.array([v[-1,0,::2], v[0,-1,::2]])-base
        uv = (points[:,::2]-base)@np.linalg.inv(axes)
        inside = np.all((uv>=0)&(uv<=1),axis=1)
        if not np.any(inside):
            continue
        p = uv[inside]*[a-1,b-1]
        indices = np.minimum(p.astype(int), [a-2,b-2])
        weights = p-indices
        h = sum(v[indices[:,0]+i, indices[:,1]+j, 1] *
                np.prod(1.-abs(weights-[i,j]), axis=1) for i,j in product(range(2),repeat=2))
        points[inside,1] = np.maximum(points[inside,1], h)
    return dict(row, points=points.round(5).tolist())
