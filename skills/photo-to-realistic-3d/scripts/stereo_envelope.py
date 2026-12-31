"""Metric wall, eave and roof hypotheses from the fit-only stereo cloud.

Wall coordinates are along the current edge, up, and out of the house.
Roof projections are independent from the recessed supporting walls.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def frame(building, edge):
    p = np.asarray(building["footprint_xz"], float)
    a = p[edge]
    u = p[(edge+1) % 4]-a
    length = float(np.linalg.norm(u))
    u = u/length
    n = np.array([-u[1], u[0]])
    if n @ (a-p.mean(0)) < 0:
        n = -n
    return a, u, n, length


def local_grade(x, y, d, length):
    """Fit a low, dense band *outside* the wall. Do not treat a balcony as ground."""
    keep = (d > .65) & (d < 3.) & (y > -1.45) & (y < 2.25)
    if keep.sum() < 55:
        return None
    x, y, d = x[keep], y[keep], d[keep]
    # Vote once per 25 cm cell so a densely reconstructed curb cannot dominate.
    ix = np.floor(x*4).astype(int)*20+np.floor(d*4).astype(int)
    order = np.argsort(y)
    ind = order[np.unique(ix[order], return_index=True)[1]]
    x,y,d = x[ind],y[ind],d[ind]
    bins = np.arange(-1.5,2.36,.08)
    peak = np.argmax(np.convolve(np.histogram(y, bins)[0], np.ones(5), 'same'))
    support = np.abs(y-bins[peak]-.04) < .25
    if (support.sum() < max(20, .35*len(ind)) or np.ptp(x[support]) < min(3., .44*length)
            or np.ptp(d[support]) < .64):
        return None
    X = np.column_stack([np.ones(support.sum()),d[support]-1.5])
    h, slope = np.linalg.lstsq(X,y[support],rcond=None)[0]
    level = h-1.5*np.clip(slope,-.085,.085)
    return dict(grade=round(float(level),3), grade_cells=int(support.sum()))


def wall_plane(x, y, d, length, height):
    """Vote in (yaw, depth), then refine with bounded residuals and spatial support."""
    grade = local_grade(x,y,d,length)
    floor = grade["grade"] if grade else 0.
    use = ((x > .18) & (x < length-.18) & (y > floor+.48) &
           (y < height-.50) & (np.abs(d) < 2.10))
    if use.sum() < 84 or height-floor < 2.20:
        return None
    x,y,d = x[use],y[use],d[use]
    # Voxel decimation makes a few dozen noisy ground, roof or hedge returns
    # at one location less persuasive than a continuous wall.
    cell = np.floor(np.column_stack([x,y,d])*8.).astype(np.int32)
    _,idx = np.unique(cell,axis=0,return_index=True)
    x,y,d = x[idx],y[idx],d[idx]
    if len(x) < 45:
        return None
    centered = x-.5*length
    edges = np.arange(-2.15,2.16,.085)
    best = (-1.,)
    for m in np.linspace(-.15,.15,31):
        z = d-m*centered
        votes = np.convolve(np.histogram(z,edges)[0], [1.,2.,3.,2.,1.], 'same')
        k = votes.argmax()
        peak = .5*(edges[k]+edges[k+1])
        score = votes[k]*(1.-.5*abs(m))
        if score > best[0]:
            best = score, peak, m
    _,offset,slope = best
    X = np.column_stack([np.ones_like(x),centered])
    for _ in range(4):
        delta = d-offset-slope*centered
        weight = np.clip(1.-(delta/.35)**2,0.,1.)
        offset,slope = np.linalg.lstsq(X*weight[:,None],d*weight,rcond=None)[0]
    error = np.abs(d-offset-slope*centered)
    use = error < .235
    if use.sum() < 40 or abs(offset) > 1.70 or abs(slope) > .17:
        return None
    cells = np.unique(np.floor(np.column_stack([x[use]/.58,y[use]/.52])),axis=0)
    span = np.ptp(np.percentile(x[use],[3,97]))
    rise = np.ptp(np.percentile(y[use],[4,96]))
    if (len(cells) < 12 or rise < .95 or span < min(4.,length*.50) or
            np.unique(cells[:,1]).size < 3 or use.mean() < .16):
        return None
    return dict(offset=round(float(offset),4), slope=round(float(slope),5),
                cells=len(cells), support=round(float(use.mean()),4),
                lateral_m=round(float(span),3), vertical_m=round(float(rise),3),
                median_m=round(float(np.median(error[use])),4),
                **(grade or dict(grade=None,grade_cells=0)))


def measure_wall(tree, points, building, edge):
    a,u,n,length = frame(building,edge)
    ids = tree.query_ball_point(a+.5*u*length, .5*length+3.)
    q = points[ids]
    x,d = ((q[:,::2]-a)@np.array([u,n]).T).T
    mask = (x>.08)&(x<length-.08)&(np.abs(d)<3.)
    return wall_plane(x[mask],q[mask,1],d[mask],length,building["height_m"])


def inset_walls(building, planes):
    """For a well-supported overhang keep the eaves and reduce the wall rectangle.

    Never expand into a neighbour. Keep all four fascia links non-degenerate
    when the inner and outer rectangles have different dimensions.
    """
    if (building.get("ridge_rise",0.) <= .05 or
            any(w.get("opening_evidence") or w.get("apertures") for w in building["walls"])):
        return {}
    original = np.array(building["footprint_xz"],float)
    target = {}
    for i,p in planes.items():
        length = float(np.linalg.norm(original[(i+1)%4]-original[i]))
        supported = (p["support"]>=.32 or
                     (p["support"]>=.21 and p["lateral_m"]>.78*length and p["cells"]>=58))
        if (p["offset"] <= -.20 and abs(p["slope"]) < .13 and
                p["lateral_m"] >= .46*length and p["cells"] >= 30 and
                p["vertical_m"]>1.55 and p["median_m"]<=.14 and supported):
            end_depths = -p["offset"]-p["slope"]*length*np.array([-.5,.5])
            target[i] = np.clip(end_depths,.065,1.50)
    if not target:
        return {}
    # Rotation is shared. Independent per-edge slopes turn a rectangular
    # building into a trapezoid. Weight longer, well-exposed spans more.
    yaw = np.average([planes[i]["slope"] for i in target],
                     weights=[planes[i]["cells"]*planes[i]["lateral_m"] for i in target])
    starts, normals = [], []
    for i in range(4):
        a,u,n,length = frame(building,i)
        cap = building.get("terminal_cap", {})
        allowance = max(.045, cap.get("length", 0.)) if i == cap.get("edge") else .045
        left,right = target.get(i,(allowance,allowance))
        inset = max(.045+abs(yaw)*length*.5,.5*(left+right))
        starts.append(a+.5*length*u-n*inset)
        normals.append(n-u*yaw)
    updated = []
    for i,n in enumerate(normals):
        updated.append(np.linalg.solve([normals[i-1],n],
                       [normals[i-1]@starts[i-1],n@starts[i]]))
    updated = np.round(updated,5)
    spans = np.linalg.norm(np.roll(updated,-1,axis=0)-updated,axis=1)
    before = np.linalg.norm(np.roll(original,-1,axis=0)-original,axis=1)
    if min(spans) < 3.20 or np.min(spans/before) < .72:
        return {}
    # Re-express the fitted planes in the inset wall's frame.
    envelope = dict(footprint_xz=updated)
    offsets = {}
    for i in range(4):
        a,u,n,L = frame(building,i)
        origin,along,normal,span = frame(envelope,i)
        ends = [i,(i+1)%4]
        measured = (original[ends]-updated[ends])@normal
        if measured.min()<.012 or measured.max()>1.68:
            return {}
        offsets[str(i)] = measured.round(4).tolist()
    for i,p in planes.items():
        a,u,n,L = frame(building,i)
        origin,along,normal,span = frame(envelope,i)
        axis = n-u*p["slope"]
        delta = a+.5*u*L+n*p["offset"]-origin-.5*along*span
        p["offset"] = round(float(delta@axis/(normal@axis)),4)
        p["slope"] = round(float(-along@axis/(normal@axis)),5)
    building["roof_xz"] = original.tolist()
    building["footprint_xz"] = updated.tolist()
    building["points_3d"] = [[float(x), building["height_m"], float(z)] for x,z in updated]
    return offsets


def roof_samples(points, corners, step=.44):
    """One robust height per patch. Reject elevated tree cover and stray ground points."""
    axes = np.asarray([corners[1]-corners[0],corners[3]-corners[0]])
    size = np.linalg.norm(axes,axis=1)
    uv = (points[:,::2]-corners[0])@axes.T/size
    ok = ((uv>.08)&(uv<size-.08)).all(axis=1)&(points[:,1]>1.85)&(points[:,1]<24.)
    if ok.sum()<240:
        return None
    uv,y = uv[ok],points[ok,1]
    dims = np.maximum(2,np.rint(size/step)).astype(int)
    ix = np.floor(uv/size*dims).astype(int)
    cells = ix[:,0]*dims[1]+ix[:,1]
    order = np.lexsort((y,cells))
    _,start,count = np.unique(cells[order],return_index=True,return_counts=True)
    stable = (count>=3)&(y[order[start+3*count//4]]-y[order[start+count//4]]<.65)
    if stable.sum()<max(65,.35*np.prod(dims)):
        return None
    ids = order[start[stable]+count[stable]//2]
    return size,uv[ids],y[ids],ix[ids]


def robust_profile(t,y):
    # Redescending loss leaves parapets, service equipment and dormers out of the base planes.
    x = np.column_stack((np.ones(len(y)),t))
    w = np.ones_like(y)
    for _ in range(5):
        h,rise = np.linalg.lstsq(x*w[:,None],y*w,rcond=None)[0]
        err = np.abs(h+t*rise-y)
        w = 1./np.sqrt(1.+(err/.33)**2)
    return float(h),float(rise)


def roof_profile(building,points):
    """Compare a gable, one hipped end and two hipped ends on a spatial validation split."""
    corners = np.asarray(building.get("roof_xz",building["footprint_xz"]),float)
    result = roof_samples(points,corners)
    if result is None or building.get("ridge_rise",0.)<=.05:
        return None
    size,uv,y,ix = result
    axis = building.get("ridge_axis",int(size[1]>size[0]))
    old = building["height_m"]+building["ridge_rise"]*(1.-abs(2.*uv[:,1-axis]/size[1-axis]-1.))
    # Keep neighbouring cells together, test on patches never used to estimate pitch.
    test = (ix[:,0]//2+2*(ix[:,1]//2))%4==0
    if min(test.sum(),(~test).sum()) < 16:
        return None
    def loss(err, mask):
        return float(np.mean(np.minimum(np.abs(err[mask]),1.35)))
    initial = loss(old-y,test)
    trials = []
    for along in (axis,1-axis):
        length,width = size[along],size[1-along]
        if length < .48*width:
            continue
        x = uv[:,along]
        slope = 1.-abs(2.*uv[:,1-along]/width-1.)
        options = [0., *[float(f*width) for f in (.28,.37,.45,.50,.56,.64,.75) if f*width < .91*length]]
        for start in options:
            for end in options:
                if start+end>length-.68:
                    continue
                t = slope.copy()
                if start:
                    t = np.minimum(t, x/start)
                if end:
                    t = np.minimum(t, (length-x)/end)
                if np.percentile(t,90)-np.percentile(t,10)<.37:
                    continue
                h,rise = robust_profile(t[~test],y[~test])
                if (not max(2.32,building["stories"]*2.3)<=h<=22. or
                        not .6 < rise < min(6.,width*.57) or
                        abs(h-building["height_m"])>1.65):
                    continue
                residual = h+rise*t-y
                cost = loss(residual,~test)+.012*((start>0)+(end>0))
                trials.append((cost,along,h,rise,start,end,loss(residual,test),residual))
    if not trials:
        return None
    best = min(trials,key=lambda q:q[0])
    cost,along,h,rise,start,end,error,residual = best
    if not (start or end) or error>.47 or error > initial*.83 or initial-error<.06:
        return None
    # A new hip requires actual low returns near that end, not just a better global average.
    x = uv[:,along]
    t = 1.-abs(2.*uv[:,1-along]/size[1-along]-1.)
    gable = np.abs(h+t*rise-y)
    counts = []
    for dist,cut in ((x,start),(size[along]-x,end)):
        if not cut:
            counts.append(0)
            continue
        end_region = dist < cut*(t-.135)
        improved = end_region & (np.abs(residual)+.24 < gable) & (np.abs(residual)<.52)
        if improved.sum()<max(10,.44*end_region.sum()) or np.ptp(dist[improved])<.24*cut:
            return None
        counts.append(int(improved.sum()))
    return dict(axis=int(along),height_m=round(h,3),ridge_rise=round(rise,3),
                insets_m=[round(start,3),round(end,3)],support=counts,
                cells=int(len(y)),test_cells=int(test.sum()),
                before_m=round(initial,4),after_m=round(error,4))


def paired_walls(building, planes, points):
    """Solve wall-to-wall width and yaw independently, then require the roof to corroborate."""
    from stereo_roofs import shape_profile
    pts = np.asarray(building["footprint_xz"])
    if building.get("ridge_rise",0.)<=.05:
        return None
    i = building.get("ridge_axis",0)
    j = (i+2)%4
    if i not in planes or j not in planes:
        return None
    front,back = planes[i],planes[j]
    a,u,n,length = frame(building,i)
    c,v,z,_ = frame(building,j)
    width = np.linalg.norm(a-pts[(i-1)%4])
    if (abs(front["slope"]-back["slope"])>.05 or
            any(p["support"]<.32 or p["lateral_m"]<.50*length or p["cells"]<35
                or p["median_m"]>.14 for p in (front,back))):
        return None
    yaw = (front["slope"]+back["slope"])*.5
    axis = (u+n*yaw)/np.hypot(1.,yaw)
    normal = (n-u*yaw)/np.hypot(1.,yaw)
    mid = a+u*length*.5+n*front["offset"]
    opposite = c+v*length*.5+z*back["offset"]
    new_width = float((mid-opposite)@normal)
    if not .75*width<new_width<1.26*width or new_width<3.2:
        return None
    target = np.array([mid-axis*length/2,mid+axis*length/2])
    target = np.roll(np.vstack([target,target[::-1]-new_width*normal]),i,axis=0).round(6)
    if np.max(np.linalg.norm(target-pts,axis=1))>2.2:
        return None
    data = roof_samples(points,pts)
    if data is None:
        return None
    _,uv,y,ix = data
    folds = (ix[:,0]//2+2*(ix[:,1]//2))%4==0
    # The sampled XY coordinates stay fixed for both hypotheses.
    basis = np.array([pts[1]-pts[0],pts[3]-pts[0]])
    xy = pts[0]+uv@(basis/np.linalg.norm(basis,axis=1)[:,None])
    sampled = np.column_stack([xy[:,0],y,xy[:,1]])
    fit = shape_profile(sampled[~folds],target)
    if (not fit or fit["ridge_axis"]!=i or fit["ridge_rise"]<=.05 or
            fit["height_m"]<2.3*building["stories"] or abs(fit["height_m"]-building["height_m"])>1.5):
        return None
    def error(corners,model):
        a,b,c,d = np.roll(corners,-i,axis=0)
        t = (xy[folds]-a)@(d-a)/np.sum((d-a)**2)
        predicted = model["height_m"]+model["ridge_rise"]*(1.-np.abs(2.*t-1.))
        return float(np.median(np.abs(y[folds]-predicted)))
    before,after = error(pts,building),error(target,fit)
    if folds.sum()<30 or after>.35 or after>.78*before or before-after<.07:
        return None
    return dict(corners=target.tolist(),height_m=fit["height_m"],ridge_rise=fit["ridge_rise"],
                test_cells=int(folds.sum()),before_m=round(before,4),after_m=round(after,4),
                wall_edges=[i,j],previous=pts.tolist(),fits=[front,back])


def unreviewed(b,links):
    mark = links.get(b["id"],{})
    return (len(b["footprint_xz"])==4 and not any(k in mark for k in
            ("facades","height_m","ridge_rise","stories","building")) and
            all("apertures" not in w and not w.get("opening_evidence") for w in b["walls"]))


def safely_resize(b,proposal,buildings,links,obstacles,locked):
    """Trim only the adjacent end of an unreviewed wing, or leave the whole block alone."""
    from shapely.geometry import Polygon
    from layout_fit import GAP
    from stereo_roofs import trimmed_neighbor
    poly = Polygon(proposal["corners"])
    if not poly.is_valid or any(poly.distance(p)<.12 for p in obstacles):
        return False
    trims = []
    for other in buildings:
        if other is b or poly.distance(Polygon(other["footprint_xz"]))>=GAP:
            continue
        if other["id"] in locked or not unreviewed(other,links):
            return False
        result = trimmed_neighbor(other,poly)
        if result is None or result[0]<.77:
            return False
        trims.append((other,result[1]))
    proposal["trimmed"] = []
    for other,q in trims:
        proposal["trimmed"].append(dict(building=other["id"],previous=other["footprint_xz"],new=q.tolist()))
        other["footprint_xz"] = q.tolist()
        other["points_3d"] = [[float(x),other["height_m"],float(z)] for x,z in q]
        locked.add(other["id"])
    b.update(height_m=proposal["height_m"],ridge_rise=proposal["ridge_rise"],
             footprint_xz=proposal["corners"],roof_profile_source="paired_walls")
    b["points_3d"] = [[x,b["height_m"],z] for x,z in b["footprint_xz"]]
    locked.add(b["id"])
    return True


def site_obstacles(road,cars,sheds,trees):
    from shapely.geometry import Polygon,Point
    from vehicle_evidence import _footprint
    result = [Polygon(road[k]).buffer(0) for k in ("road_polygon_xz","road_apron_polygon_xz") if road.get(k)]
    result.extend(Polygon(s["footprint_xz"]) for s in sheds)
    result.extend(Polygon(_footprint(np.asarray(c["xz"]),c["yaw_rad"],.12)) for c in cars)
    result.extend(Point(t["xz"]).buffer(.42) for t in trees)
    return result


def extend_split(b,outline,camera,points,pairs,buildings,obstacles):
    """Recover a cropped wing only when the uncovered image and a contiguous measured slope agree."""
    from shapely.geometry import Polygon
    from projection import iou,silhouette
    from layout_fit import GAP
    from stereo_structures import support
    if not outline or b["ridge_rise"]<=.05 or outline.get("score",1.)<.28 or "building" in outline:
        return None
    mark=Polygon(outline["polygon"])
    old=silhouette(b,camera)
    if not old.area or old.intersection(mark).area<.79*old.area or old.intersection(mark).area>.76*mark.area:
        return None
    existing=iou(old,mark)
    barriers=[Polygon(o["footprint_xz"]) for o in buildings if o is not b]
    quad=np.array(b["footprint_xz"],float)
    options=[]
    for i in range(4):
        a,u,n,L=frame(b,i)
        width=frame(b,(i+1)%4)[3]
        x,d=((points[:,::2]-a)@np.array([u,n]).T).T
        y=points[:,1]
        for amount in np.arange(.8,min(6.,.65*width),.35):
            p=quad.copy()
            p[[i,(i+1)%4]]+=amount*n
            if iou(silhouette(b,camera,p),mark)<existing+.092:
                continue
            # Require measured, elevated returns distributed across the added area.
            use=(d>.08)&(d<amount)&(x>.05)&(x<L-.05)&(y>b["height_m"]-1.3)&(y<b["height_m"]+b["ridge_rise"]+2.)
            filled=np.histogram2d(d[use],x[use],bins=(6,8),range=((0,amount),(0,L)))[0]>=3
            votes=support(pairs,use,42)
            if filled.mean()<.64 or filled[-1].sum()<4 or len(votes)<2:
                continue
            # The two long edges remain parallel. A small perpendicular trim
            # may be needed where the main roof joins a neighbouring wing.
            for trim in (0.,.15,-.15,.31,-.31,.48,-.48):
                q=p.copy()
                if trim>=0:
                    q[[i,(i-1)%4]]+=u*trim
                else:
                    q[[(i+1)%4,(i+2)%4]]+=u*trim
                poly=Polygon(q)
                if (abs(trim)>.088*L or any(poly.distance(r)<GAP+.003 for r in barriers)
                        or any(poly.distance(r)<.115 for r in obstacles)):
                    continue
                score=iou(silhouette(b,camera,q),mark)
                if score>existing+.085:
                    options.append((score,q,i,amount,trim,votes,int(filled.sum())))
                break
    winner=None
    for _,q,i,amount,trim,votes,cells in sorted(options,key=lambda z:-z[0])[:7]:
        trial=dict(b,footprint_xz=q.tolist())
        profile=roof_profile(trial,points)
        if not profile:
            continue
        trial.update(ridge_axis=profile["axis"],ridge_rise=profile["ridge_rise"],
                     hip_insets_m=profile["insets_m"],
                     points_3d=[[x,profile["height_m"],z] for x,z in q])
        overlap=iou(silhouette(trial,camera),mark)
        if overlap<existing+.08:
            continue
        rank=overlap-.38*profile["after_m"]
        if winner is None or rank>winner[0]:
            winner=(rank,dict(edge=i,amount=round(float(amount),3),trim=trim,previous=quad.tolist(),
                         corners=q.round(6).tolist(),region=outline["id"],evidence=votes,cells=cells,
                         before=round(existing,5),after=round(overlap,5)))
    if winner is None:
        return None
    b["footprint_xz"]=winner[1]["corners"]
    b["points_3d"]=[[x,b["height_m"],z] for x,z in b["footprint_xz"]]
    return winner[1]


def reconstruct(buildings,links,cloud,obstacles=(),camera=None):
    """Return fit evidence, mutating only unreviewed envelopes with sufficient support."""
    points = cloud["xyz"]
    tree = cKDTree(points[:,::2])
    measures,planned,locked = {},{},set()
    def nearby(b):
        roof = np.asarray(b["footprint_xz"])
        center = roof.mean(axis=0)
        ids = tree.query_ball_point(center,np.linalg.norm(roof-center,axis=1).max()+.15)
        return points[ids]
    def measure(b):
        measurements = {}
        initial = cloud.get("initial_rows", {}).get(b["id"])
        for edge,wall in enumerate(b["walls"]):
            if wall["role"] == "party_wall":
                continue
            p = None
            if initial is not None and edge != b["terminal_cap"]["edge"]:
                # Re-fitting the whole wall at a different sampling density can
                # rotate the opposite end and erase a previously supported deck.
                from clipped_ends import carry_plane
                previous = measure_wall(tree, points, initial, edge)
                if previous:
                    p = carry_plane(initial, b, edge, previous)
            if p is None:
                p = measure_wall(tree,points,b,edge)
            if p:
                measurements[edge] = p
        return measurements
    active = [b for b in buildings if b.get("height_source")=="stereo" and unreviewed(b,links)]
    cache = {b["id"]:measure(b) for b in active}
    for b in active:
        if b["id"] in locked or b.get("aligned_group"):
            continue
        proposal = paired_walls(b,cache[b["id"]],nearby(b))
        if proposal and safely_resize(b,proposal,buildings,links,obstacles,locked):
            planned[b["id"]] = proposal
    for b in active:
        expanded=None
        if camera and b["id"] not in planned and b["id"] in links and "pairs" in cloud:
            quad=np.array(b["footprint_xz"])
            center=quad.mean(0)
            ids=tree.query_ball_point(center,np.linalg.norm(quad-center,axis=1).max()+6.)
            expanded=extend_split(b,links[b["id"]],camera,points[ids],cloud["pairs"][ids],buildings,obstacles)
        measurements = measure(b) if b["id"] in locked or expanded else cache[b["id"]]
        profile = roof_profile(b,nearby(b))
        if profile:
            b.update(ridge_axis=profile["axis"],ridge_rise=profile["ridge_rise"],
                     height_m=profile["height_m"],hip_insets_m=profile["insets_m"],
                     roof_profile_source="stereo_hip")
            for pt in b["points_3d"]:
                pt[1] = profile["height_m"]
        insets = inset_walls(b,measurements)
        if measurements or profile or b["id"] in planned or expanded:
            measures[b["id"]] = dict(planes={str(i):p for i,p in measurements.items()},
                                     paired=planned.get(b["id"]),extension=expanded,wall_insets_m=insets,hip=profile)
    return measures
