"""Measured wall coordinates and parametric openings for completed buildings.

The placement rules infer details, not observations. Local X runs along the
actual eave and local Y points up. The underlying building stays watertight.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# Callers intentionally release their temporary runtime path after import.
if __package__:
    from .stepped_shell import geometry as step_geometry, default_row
else:
    from stepped_shell import geometry as step_geometry, default_row


@dataclass(frozen=True)
class Opening:
    kind: str
    x: float
    bottom: float
    width: float
    height: float
    depth: float

    def corners(self):
        left, right = self.x - self.width / 2, self.x + self.width / 2
        top = self.bottom + self.height
        return [(left, self.bottom), (right, self.bottom), (right, top), (left, top)]


def entrance_edge(building):
    """Prefer the long, accessible wall. Never open a door onto a party wall."""
    candidates = [
        (wall["role"] == "shopfront", min(2.4, wall["neighbor_gap_m"]) * wall["length_m"], i)
        for i, wall in enumerate(building["walls"])
        if wall["role"] != "party_wall" and wall["length_m"] >= 3 and wall["neighbor_gap_m"] >= .9
        and i!=building.get("return_edge")
    ]
    return max(candidates)[-1] if candidates else None


def wall_openings(building, edge, length, height):
    """Keep sill, lintel and corner clearances even on short, low outbuildings."""
    wall = building["walls"][edge]
    if "apertures" in wall:
        if wall["role"] == "party_wall" and wall["apertures"]:
            raise ValueError("Cannot place observed openings on a shared wall")
        holes = sorted((Opening(**row) for row in wall["apertures"]), key=lambda h: (h.bottom,h.x))
        for i, h in enumerate(holes):
            if (h.kind not in ("window","door","shutter") or
                    not all(math.isfinite(n) for n in (h.x,h.bottom,h.width,h.height,h.depth)) or
                    not .25 <= h.width <= length-.4 or h.height < .35 or h.bottom < .04 or
                    h.bottom+h.height > height-.15 or h.x-h.width/2 < .20 or
                    h.x+h.width/2 > length-.20 or
                    not (.1<=h.depth<=.23 or (h.kind=="shutter" and h.x in wall.get("dark_bays",())
                                              and .43<=h.depth<=1.50) or
                         (h.kind=="shutter" and building.get("garage_return") and
                          h.x in wall.get("sectional_centers",()) and .23<h.depth<=1.20 and
                          any(Opening(**r["opening"])==h for r in wall.get("stepped_panels",()))))):
                raise ValueError("Observed opening outside the safe wall boundary")
            if any(abs(a.x-h.x)<(a.width+h.width)/2+.14 and
                   min(a.bottom+a.height,h.bottom+h.height)>max(a.bottom,h.bottom)-.12 for a in holes[:i]):
                raise ValueError("Observed openings overlap or leave insufficient frame clearance")
        return holes
    if wall["role"] == "party_wall" or edge==building.get("return_edge") or length < 3. or height < 2.25:
        return []
    end=building.get("end_transition")
    # At this measured end the former floor count and default entrance
    # depended on an incorrect absolute elevation. Keep explicit frames only.
    if end and edge==end["edge"]:
        return []
    seed = int(building["index"]) * 13 + edge * 7
    primary = entrance_edge(building)
    entrance = edge == primary
    shop = wall["role"] == "shopfront"
    shed = building["archetype"] in ("blue_shed", "metal_shed")
    if shed and entrance:
        return [Opening("shutter", length / 2, .08, min(3.2, length - 1.25), min(height - .54, 2.6), .18)]
    if shed:
        if length < 5 or seed % 3 == 1:
            return []
        return [Opening("vent", length * .5, height - 1.04, min(2.0, length * .28), .54, .105)]

    # Some terraced houses under low pitched eaves still have two full rows
    # of windows. The roof rise is excluded from the measured wall height.
    capacity = max(1, int(height / 2.30))
    # Do not assign another storey to a tall ground floor or a high eave.
    floors = min(3, capacity, max(1, int(building.get("stories", capacity))))
    pitch = height / floors
    usable = length - .86
    bays = max(1, min(14, round(usable / (2.55 + .15 * (seed % 4)))))
    spacing = usable / bays
    terraces = max(1, int(round(length / 8.1))) if building.get("roof_swatch") == "slate_roof" else 1
    doors = set()
    back_access = (terraces >= 2 and len(building["walls"]) == 4 and primary is not None
                   and edge == (primary + 2) % 4 and wall["neighbor_gap_m"] >= 1.25)
    if entrance or back_access:
        for i in range(terraces):
            # Alternate paired entries rather than repeating a centred door.
            fraction = .32 if (seed + i) % 2 else .68
            doors.add(int((i + fraction) * bays / terraces))
    openings = []
    for level in range(floors):
        if shop and level == 0:
            count = max(1, min(4, int(usable / 2.55)))
            for bay in range(count):
                x = .43 + (bay + .5) * usable / count
                openings.append(Opening("shutter", x, .07, min(2.55, usable / count - .25),
                                        min(2.24, pitch - .42), .15))
            continue
        for bay in range(bays):
            x = .43 + (bay + .5) * spacing
            if level == 0 and bay in doors:
                openings.append(Opening("door", x, .13, min(1.09, spacing - .4), min(2.13, pitch - .36), .19))
                continue
            # Stagger smaller side windows on the ground floor, with aligned heads.
            size = (1.22, 1.55, 1.72, 1.4)[(seed + bay // 2) % 4]
            if not entrance and level == 0 and (seed + bay) % 5 == 0:
                size = .94
            width = min(size, spacing - .42)
            sill = min(1.06, pitch * .315)
            win_h = min(1.57, pitch - sill - .44)
            if end and floors==1:
                sill=min(sill+max(0.,end["grade"]),height-win_h-.32)
            openings.append(Opening("window", x, level * pitch + sill, width, win_h, .145))
    if any(f["kind"]=="lower_landing" for f in building.get("revisit_structures",())):
        geo=step_geometry(building)
        openings=default_row(building,edge,openings,geo)
    return openings


def plinth_spans(length, openings):
    """Split the plinth either side of entries, keeping the threshold clear."""
    cursor = 0.
    for opening in openings:
        if opening.kind not in ("door", "shutter"):
            continue
        left = opening.x - opening.width / 2 - .1
        if left - cursor > .05:
            yield cursor, left
        cursor = opening.x + opening.width / 2 + .1
    if length - cursor > .05:
        yield cursor, length


def chimney_positions(top, rise, ridge_axis=None):
    """Positions lie on the same long-axis ridge as the two sloping roof faces."""
    first = np.asarray(top)
    if len(first) != 4 or rise <= .05:
        return
    lengths = np.linalg.norm(first - np.roll(first, -1, axis=0), axis=1)
    if (ridge_axis == 1 if ridge_axis is not None else lengths[0] + lengths[2] < lengths[1] + lengths[3]):
        first = np.roll(first, -1, axis=0)
    a, b, c, d = first
    start, end = (a + d) * .5, (b + c) * .5
    direction = end - start
    length = np.linalg.norm(direction)
    if length < 5:
        return
    count = max(1, int(round(length / 9.)))
    yaw = math.atan2(-direction[2], direction[0])
    for i in range(count):
        x = min(.82, (i + .74) / count)
        yield start + direction * x + np.array([0., rise, 0.]), yaw


def recess_wall(bm, origin, along, length, height, normal, openings):
    """Carve closed pockets without adding T-junctions at the shell corners.

    Constrained Delaunay triangles retain all four original boundary edges.
    Preserve the existing atlas mapping by interpolating the wall's corner UVs.
    """
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt

    if not openings:
        return
    u = Vector((along[0], -along[2], 0))
    up = Vector((0., 0., 1.))
    n = Vector((normal[0], -normal[2], 0))
    base = Vector((origin[0], -origin[2], 0))
    center = base + u * (length / 2) + up * (height / 2)
    wall = min(bm.faces, key=lambda face: (face.calc_center_median() - center).length_squared)
    # A mono-pitch shed raises the two rear eave vertices by 18 cm.
    if len(wall.verts) != 4 or (wall.calc_center_median() - center).length > .2:
        raise ValueError("Missing wall for recessed openings")
    tex = bm.loops.layers.uv.active
    coords = [(0., 0.), (length, 0.), (length, height), (0., height)]
    corners = [
        min(wall.loops, key=lambda loop: (loop.vert.co - base - u*x - up*y).length_squared)
        for x, y in coords
    ]
    verts = [loop.vert for loop in corners]
    coords[2] = (length, verts[2].co.z)
    coords[3] = (0., verts[3].co.z)
    a, b, _, d = [loop[tex].uv.copy() for loop in corners]
    for opening in openings:
        coords.extend(opening.corners())
    edges = [(i, i - 3 if i % 4 == 3 else i + 1) for i in range(len(coords))]
    _, _, tris, vertex_ids, _, _ = delaunay_2d_cdt([Vector(pt) for pt in coords], edges, [], 1, 1.e-6)
    if len(vertex_ids) != len(coords) or any(len(ids) != 1 for ids in vertex_ids):
        raise ValueError("Overlapping facade apertures")
    bm.faces.remove(wall)
    uv = [a + (b - a) * (x / length) + (d - a) * (y / verts[3].co.z) for x, y in coords]
    verts.extend(bm.verts.new(base + u*x + up*y) for x, y in coords[4:])

    def add(indices):
        face = bm.faces.new([verts[i] for i in indices])
        for loop, i in zip(face.loops, indices):
            loop[tex].uv = uv[i]

    for tri in tris:
        ids = [vertex_ids[i][0] for i in tri]
        if min(ids) < 4 or len({i // 4 for i in ids}) > 1:
            add(ids)
    for k, opening in enumerate(openings):
        rim = (k + 1) * 4
        back = len(verts)
        verts.extend(bm.verts.new(verts[rim + i].co - n * opening.depth) for i in range(4))
        uv.extend(uv[rim:rim+4])
        for i in range(4):
            j = (i + 1) % 4
            add([rim+i, rim+j, back+j, back+i])
        add([back, back+1, back+2, back+3])


def stepped_recess(bm, origin, along, normal, openings, profile):
    """Preserve both top corners of a roof break and carve the same closed recesses."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    if not openings:
        return
    u, n = [Vector((v[0],-v[2],0.)) for v in (along,normal)]
    base = Vector((origin[0],-origin[2],0.))
    up = Vector((0.,0.,1.))
    expected = [base+u*x+up*y for x,y in profile]
    eligible = [face for face in bm.faces if len(face.verts)==len(expected)
                and all(min((p-v.co).length for v in face.verts)<.002 for p in expected)]
    if len(eligible)!=1:
        raise ValueError("Ambiguous stepped facade boundary")
    wall, = eligible
    loops = [min(wall.loops,key=lambda loop:(loop.vert.co-p).length_squared) for p in expected]
    tex = bm.loops.layers.uv.active
    verts = [loop.vert for loop in loops]
    uv = [loop[tex].uv.copy() for loop in loops]
    bm.faces.remove(wall)
    m = len(profile)
    edges = [(j,(j+1)%m)for j in range(m)]
    coords = list(profile)
    for op in openings:
        offset=len(coords)
        edges.extend((offset+j,offset+(j+1)%4) for j in range(4))
        for x,y in op.corners():
            coords.append((x,y))
            verts.append(bm.verts.new(base+u*x+up*y))
            uv.append(uv[0]+(uv[1]-uv[0])*(x/profile[1][0])+(uv[m-1]-uv[0])*(y/profile[-1][1]))
    _,_,triangles,indices,_,_=delaunay_2d_cdt([Vector(p)for p in coords],edges,[],1,1.e-6)
    if len(indices)!=len(coords) or any(len(group)!=1 for group in indices):
        raise ValueError("An opening touches the roof transition")
    def emit(ids):
        face=bm.faces.new([verts[j] for j in ids])
        for loop,j in zip(face.loops,ids):
            loop[tex].uv=uv[j]
    for tri in triangles:
        ids=[indices[j][0] for j in tri]
        if min(ids)>=m and len({(j-m)//4 for j in ids})==1:
            continue
        x,y=np.mean([coords[j]for j in ids],axis=0)
        if y < np.interp(x,*np.asarray(profile[2:][::-1]).T):
            emit(ids)
    for k,op in enumerate(openings):
        front=m+4*k
        rear=len(verts)
        for j in range(4):
            verts.append(bm.verts.new(verts[front+j].co-n*op.depth))
            uv.append(uv[front+j])
        for j in range(4):
            a=(j+1)%4
            emit([front+j,front+a,rear+a,rear+j])
        emit([rear+j for j in range(4)])


def add_casing(bm, center, along, normal, opening):
    """A thin cap and a deep inner lining wrap the stone reveal and touch the pane."""
    rings = []
    for extra, depth in ((.032, -.008), (.032, .025), (-.052, .025), (-.052, -.10)):
        hw = opening.width / 2 + extra
        hh = opening.height / 2 + extra
        ring = []
        for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
            p = center + along*x + normal*depth
            ring.append(bm.verts.new((p[0], -p[2], p[1]+y)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:] + rings[:1]):
        for i in range(4):
            j = (i + 1) % 4
            bm.faces.new([a[i], a[j], b[j], b[i]])
