"""Choose a compatible set of image-supported roof footprints without deleting buildings or known objects."""
from __future__ import annotations
from collections import defaultdict
import math

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely import STRtree

from projection import edge_fields, edge_support, iou, silhouette, unproject_to_height, project

GAP = .32


def match_roofs(buildings, marks, camera, minimum=.05):
    from scipy.optimize import linear_sum_assignment
    projected = {b['id']: silhouette(b, camera) for b in buildings}
    free, links = [], {}
    for row in marks:
        if "building" not in row:
            free.append(row)
            continue
        key = row["building"]
        if key not in projected:
            raise ValueError("Unknown building " + key)
        if iou(Polygon(row["polygon"]), projected[key]) < .01:
            raise ValueError(f"Override {row['id']} does not overlap {key} in this reconstruction")
        links[key] = row
    names = [k for k in projected if k not in links]
    if free and names:
        polys = [Polygon(m["polygon"]) for m in free]
        lookup = STRtree([projected[k] for k in names])
        scores = np.zeros((len(free), len(names)))
        for i,q in enumerate(polys):
            for j in lookup.query(q):
                scores[i,j] = iou(q,projected[names[j]])
        ii,jj = linear_sum_assignment(-scores)
        for i,j in zip(ii,jj):
            if scores[i,j] >= minimum:
                links[names[j]] = free[i]
    return links


def plan_params(points):
    sides = np.roll(points,-1,axis=0)-points
    if np.linalg.norm(sides[1]) > np.linalg.norm(sides[0]):
        sides = np.roll(sides,-1,axis=0)
    return points.mean(axis=0), np.linalg.norm(sides[:2],axis=1), math.atan2(sides[0,1],sides[0,0])


def rectangle(c, lengths, theta):
    a = np.array([math.cos(theta),math.sin(theta)])*lengths[0]*.5
    b = np.array([-math.sin(theta),math.cos(theta)])*lengths[1]*.5
    return np.array([c-a-b,c+a-b,c+a+b,c-a+b])


def aligned(p, old):
    # Preserve winding and choose the least displaced starting vertex so wall IDs remain stable.
    if Polygon(p).exterior.is_ccw != Polygon(old).exterior.is_ccw:
        p = p[::-1]
    return min((np.roll(p,i,axis=0) for i in range(4)),key=lambda q:np.linalg.norm(q-old))


def anchored_shapes(src, target):
    c0, d0, t0 = plan_params(src)
    c1, d1, t1 = plan_params(target)
    dt = (t1-t0+math.pi/2) % math.pi - math.pi/2
    for w in (1.,.8,.55,.30):
        center = c0*(1-w)+c1*w
        d = d0*(1-w)+d1*w
        theta = t0+w*dt
        for a,b in ((1,1),(.85,1),(1,.85),(.85,.85),(.70,1),(1,.70),(.73,.73),(.62,.88),(.88,.62)):
            dims = d*[a,b]
            if min(dims)<3.1:
                continue
            yield rectangle(center,dims,theta)
            for ax in (0,1):
                delta = d[ax]-dims[ax]
                if delta < .05:
                    continue
                angle = theta+ax*math.pi*.5
                for sign in (-1,1):
                    shift = sign*.5*delta*np.array([math.cos(angle),math.sin(angle)])
                    yield rectangle(center+shift,dims,theta)
        for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
            yield rectangle(center+np.array([dx,dz])*.9,d,theta)


def neighbor_shapes(src):
    c,d,theta = plan_params(src)
    for factors in ((1,1),(.8,1),(1,.8)):
        dims = d*factors
        if min(dims)<3.1:
            continue
        for a in range(8):
            t = theta + a*math.pi/4
            for dist in (1.,2.):
                yield rectangle(c+dist*np.array([math.cos(t),math.sin(t)]),dims,theta)


def alternative_ground(bev):
    """A wider estimate only supplies candidates. Existing roads, pose and point depths remain fixed."""
    import cv2
    if bev.get("terrain_low") is None:
        return None
    n = max(21, round(30./bev["res_m"])|1)
    low = cv2.morphologyEx(bev["terrain_low"], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))
    m = max(15, (n//2)|1)
    dtm = cv2.GaussianBlur(low,(m,m),m*.30)
    return np.where(bev["obs_count"]>0, np.clip(bev["dsm"]-dtm,0,22),0.)


def image_shapes(src, bev, wide):
    """Try small shifts and refit the local envelope with two independent ground windows."""
    c,d,theta = plan_params(src)
    axes = np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
    for axis in (0,1):
        for v in (-1.,-.5,.5,1.):
            yield rectangle(c+axes[axis]*v,d,theta), "edge"
        for s in (.82,.9,1.12):
            dims = d.copy()
            dims[axis] *= s
            yield rectangle(c,dims,theta), "edge"
    if wide is None:
        return
    lo, hi = src.min(axis=0)-3.,src.max(axis=0)+3.
    iz,ix = np.searchsorted(bev['zz'][:,0], [lo[1],hi[1]]),np.searchsorted(bev['xx'][0], [lo[0],hi[0]])
    sl = np.s_[iz[0]:iz[1],ix[0]:ix[1]]
    points = np.column_stack([bev["xx"][sl].ravel(),bev["zz"][sl].ravel()])
    local = (points-c)@axes.T
    window = (np.abs(local)<=.5*d+2.7).all(axis=1) & ~bev['veg_mask'][sl].ravel()
    for name, field in (("ground18",bev['ndsm']),("ground30",wide)):
        above = field[sl].ravel()
        keep = window&(above>=2.35)&(above<=15.)
        if keep.sum()<30:
            continue
        l, h = np.percentile(local[keep],[4.,96.],axis=0)
        if np.min((h-l)/d)<.72 or np.max((h-l)/d)>1.45:
            continue
        yield rectangle(c+.5*(l+h)@axes,h-l+bev["res_m"],theta),name


def choose_disjoint(shapes, owners, scores, base_indices):
    """Multiple-choice integer program. If a time-limited solve has no feasible incumbent, retain the starting layout."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    groups, conflicts = defaultdict(list),defaultdict(list)
    for i,k in enumerate(owners):
        groups[k].append(i)
    if len(groups)==len(shapes):
        return base_indices, "unchanged"
    tree = STRtree(shapes)
    # Query in small batches to bound peak memory when many alternatives overlap.
    for pos in range(0,len(shapes),128):
        for a,b in tree.query(shapes[pos:pos+128], predicate='dwithin', distance=GAP-1.e-6).T:
            i = pos+int(a)
            if b>i and owners[i]!=owners[b]:
                conflicts[i,owners[b]].append(int(b))
    ii,jj,lower = [],[],[]
    def row(cols,lo):
        ii.extend([len(lower)]*len(cols))
        jj.extend(cols)
        lower.append(lo)
    for indices in groups.values():
        row(indices,1.)
    for (i,_),others in conflicts.items():
        row([i]+others,0.)
    matrix=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(lower),len(shapes))).tocsc()
    result=milp(-np.asarray(scores),integrality=np.ones(len(shapes)),bounds=Bounds(0.,1.),
                constraints=LinearConstraint(matrix,lower,1.),
                options={"time_limit":60., "mip_rel_gap":.001})
    if result.x is None:
        return base_indices, "retained_no_feasible_solution"
    ix = np.flatnonzero(result.x>.5).tolist()
    if len(ix)!=len(groups) or len({owners[i] for i in ix})!=len(groups):
        return base_indices, "retained_invalid_solution"
    if sum(scores[i] for i in ix) < sum(scores[i] for i in base_indices) + .001:
        return base_indices, "retained_original_score"
    return ix, "optimal" if result.success else "bounded"

def shape_score(b, p, camera, fields):
    top = np.column_stack([p[:,0],np.full(4,b['points_3d'][0][1]),p[:,1]])
    pixels,z = project(top,camera)
    if np.min(z) <= 1. or np.min(np.linalg.norm(pixels-np.roll(pixels,1,axis=0),axis=1)) < 8:
        return 0.
    return edge_support(pixels,fields)


def solve(buildings, survey, cam, rgb, bev, road, cars, sheds, trees, profile="balanced", *,
          on_match=None, measured=None):
    import cv2
    from itertools import chain
    from eave_lines import outline_candidates
    from vehicle_evidence import _footprint
    marks = survey.get("roofs",[])
    machine = survey.get("source")=="machine"
    edges = edge_fields(rgb)
    evidence = {}
    for mark in marks:
        p = np.array(mark["polygon"])
        xz = unproject_to_height(p, cam, 4.)
        if xz is None:
            continue
        footprint = Polygon(xz)
        fill = footprint.area / max(.001, footprint.minimum_rotated_rectangle.area)
        edge = edge_support(p, edges)
        # A well-supported outline can join several fragments of the depth map.
        # It still cannot displace vehicles, trees, roads or another building.
        confidence = mark.get("score", 1.)
        strong = (confidence >= .42 and edge >= .38 and fill >= .64 or
                  confidence >= .24 and edge >= .51 and fill >= .70)
        evidence[mark["id"]] = dict(edge=round(edge, 4), fill=round(fill, 4), strong=bool(strong))
    def supported(mark):
        return evidence.get(mark["id"], {}).get("strong", False)
    if machine:
        reliable = [m for m in marks if supported(m)]
        links = match_roofs(buildings, reliable, cam, .05)
        others = [b for b in buildings if b["id"] not in links]
        weak = [m for m in marks if not supported(m) and m.get("score", 0.) >= .25]
        links.update(match_roofs(others, weak, cam, .15))
    else:
        links = match_roofs(buildings, marks, cam)
    # Associate once against the original geometry, then back-project outlines
    # at the reviewed eave height and score candidates with the reviewed roof.
    if on_match:
        for building in buildings:
            if building["id"] in links:
                on_match(building, links[building["id"]])
    occupied = [Polygon(road[k]).buffer(0) for k in ("road_polygon_xz","road_apron_polygon_xz") if road.get(k)]
    occupied += [Polygon(_footprint(np.array(c['xz']),c['yaw_rad'],.05)) for c in cars]
    occupied += [Polygon(s['footprint_xz']) for s in sheds]
    # Blender clips the crown to clearance minus 8 cm, then requires a
    # radius above 30 cm. Reserve at least that much *before* moving a wall.
    occupied += [Point(t['xz']).buffer(.40) for t in trees]
    obstacles = unary_union(occupied)
    original = {b['id']:np.array(b['footprint_xz'],float) for b in buildings}
    goals = {}
    for b in buildings:
        k=b['id']
        if k not in links:
            continue
        patch = (measured or {}).get(links[k]["id"])
        if patch and not {"height_m","ridge_rise","stories"}.intersection(links[k]):
            from stereo_roofs import shape_profile
            fit = shape_profile(patch["points"],patch["rect"])
            if fit:
                height = fit["height_m"]
                b["height_m"] = height
                b["height_source"] = "stereo"
                b["stories"] = max(1,min(3,int(height/2.55)))
                for v in b["points_3d"]:
                    v[1] = height
        q = unproject_to_height(links[k]['polygon'],cam,b['points_3d'][0][1])
        if q is None:
            continue
        rect = (patch["rect"] if patch and patch["score"]>=.30 else
                cv2.boxPoints(cv2.minAreaRect(q.astype('float32'))).astype(float))
        a = Polygon(rect).area/max(Polygon(original[k]).area,.1)
        cautious = machine and not supported(links[k])
        if (.22 if cautious else .10)<=a<=(4. if cautious else 9.) and max(plan_params(rect)[1])<=75:
            goals[k] = rect
    area_of_interest = unary_union([Polygon(p) for p in goals.values()])
    wide = alternative_ground(bev)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    owners,shapes,coordinates,scores,source,base_indices = [],[],[],[],[],[]
    before = {}
    bounds = bev.get("bounds_xz")
    for b in buildings:
        k=b["id"]
        old=original[k]
        base=Polygon(old)
        mark=links.get(k)
        target=Polygon(mark["polygon"]) if mark else None
        old_score=iou(silhouette(b,cam),target) if mark else 0.
        old_edge=shape_score(b,old,cam,edges)
        before[k]=dict(iou=round(old_score,5) if mark else None,edge=round(old_edge,4))
        base_indices.append(len(scores))
        owners.append(k)
        coordinates.append(old)
        shapes.append(base)
        source.append("original")
        scores.append(old_score)
        if k in goals:
            alternatives=((p,"outline") for p in anchored_shapes(old,goals[k]))
        elif mark:
            continue
        elif goals and base.distance(area_of_interest)<=2.8 and profile!="conservative":
            alternatives=((p,"neighbor") for p in neighbor_shapes(old))
        elif not goals and profile!="conservative":
            eaves = [(p,"eave_lines") for s,p in outline_candidates(b,cam,gray) if s>=.35]
            alternatives=chain(image_shapes(old,bev,wide),eaves)
        else:
            continue
        ranking=[]
        for p, why in alternatives:
            if min(plan_params(p)[1])<3.1:
                continue
            if bounds:
                x0,x1,z0,z1=bounds
                if np.any((p[:,0]<x0)|(p[:,0]>x1)|(p[:,1]<z0)|(p[:,1]>z1)):
                    continue
            q=Polygon(p)
            if q.area<15. or (not obstacles.is_empty and q.distance(obstacles)<.12):
                continue
            if why=="outline":
                score=iou(target,silhouette(b,cam,p))
                if score<=old_score+.008:
                    continue
                if profile=="outline" and old_score<.5:
                    # Prioritise the weak matches that actually caused the retry.
                    score+=.85*(score-old_score)
                if profile=="conservative" or (machine and not supported(mark) and profile!="outline"):
                    drift=1.-iou(base,q)
                    score-=drift*(.28 if profile=="conservative" else .10)
                    if score<=old_score+.02:
                        continue
            elif why=="neighbor":
                score=-(.07 if profile=="outline" else .125)*(1.-iou(q,base))
            else:
                score=shape_score(b,p,cam,edges)-old_edge-.24*(1.-iou(q,base))
                if score<(.055 if why=="eave_lines" else .11):
                    continue
            ranking.append((score,p,q,why))
        # Bound alternatives per building even on dense surveys.
        for score,p,q,why in sorted(ranking,key=lambda v:-v[0])[:128]:
            owners.append(k)
            shapes.append(q)
            coordinates.append(p)
            scores.append(score)
            source.append(why)
    indices,status=choose_disjoint(shapes,owners,scores,base_indices)
    selected={owners[i]:i for i in indices}
    changed={}
    for b in buildings:
        k=b["id"]
        i=selected[k]
        p=aligned(coordinates[i], original[k]).round(6)
        if source[i]!="original":
            b['footprint_xz']=p.tolist()
            b["points_3d"]=[[float(x),b["points_3d"][0][1],float(z)] for x,z in p]
            changed[k]=dict(method=source[i],old=original[k].tolist(),new=p.tolist(),before=before[k],
                after=dict(edge=round(shape_score(b,p,cam,edges),4),
                    iou=round(iou(silhouette(b,cam),Polygon(links[k]["polygon"])),5) if k in links else None))
        if k in links:
            b["roof_observation"]=links[k]["id"]
    used={v['id'] for v in links.values()}
    return links,dict(strategy=profile,solver=status,candidates=len(scores),ground_windows_m=[18,30] if wide is not None else [18],
        changed=changed,assignment={k:v["id"] for k,v in links.items()},before=before,outline_support=evidence,
        unmatched=[s["id"] for s in marks if s["id"] not in used],observations=len(marks),
        protected_vehicle_boxes=[c["source_box"] for c in cars if c.get("source_box")],
        protected_tree_boxes=[c["source_box"] for c in trees if c.get("source_box")])
