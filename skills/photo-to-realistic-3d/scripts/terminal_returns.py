"""Recover a stepped terminal volume beyond a confirmed clipped row using extra stereo groups.

Only a primary aligned-row boundary can seed a search. Keep that row intact. Never
use the supplementary points for pose adjustment or unrelated building proposals.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from stereo_envelope import frame
from projection import project


def basis(b):
    q = np.asarray(b["footprint_xz"])
    end = b["terminal_cap"]["edge"]
    if end not in (1, 3):
        raise ValueError("Expected a short end of a calibrated roof")
    a, along, outer, _ = frame(b, 0)
    return q[int(end == 1)], along if end == 1 else -along, -outer, float(np.linalg.norm(q[0]-q[3]))


def local(b, camera, depth, group, *, rear=False):
    """Extract a bounded metric neighbourhood from a registered depth map, including the full ridge."""
    if camera.get("holdout") or camera.get("provenance") != "photo":
        return None
    a, u, n, width = basis(b)
    stop = min(24., 1.65*width)
    low, top = -.85, b["height_m"] + b["ridge_rise"] + 1.4
    begin, far = (-8., width+13.) if rear else (-1.5, width+1.)
    corners = np.array([[x, h, z] for x, z in (a + i*u + j*n for i in (begin, stop)
                         for j in (-4., far)) for h in (low, top)])
    uv, d = project(corners, camera)
    if d.max() < 1.:
        return None
    x0, y0 = np.maximum(0, np.floor(uv.min(0))).astype(int)
    x1, y1 = np.minimum(depth.shape[::-1], np.ceil(uv.max(0))).astype(int)
    if d.min() < .5:
        x0, y0, x1, y1 = 0, 0, *depth.shape[::-1]
    if x1-x0 < 10 or y1-y0 < 10:
        return None
    y, x = np.nonzero(depth[y0:y1:2,x0:x1:2] > 0)
    x, y = x*2+x0, y*2+y0
    z = depth[y,x]
    r, t = np.asarray(camera["r_cw"]), np.asarray(camera["t_cw"])
    xyz = (np.column_stack(((x-camera["cx"])*z/camera["fx"],(y-camera["cy"])*z/camera["fy"],z))-t)@r
    along, inward = ((xyz[:,::2]-a)@np.stack((u,n)).T).T
    h = xyz[:,1]
    keep = ((along>begin)&(along<stop)&(inward>(.68*width if rear else -4.))&
            (inward<far)&(h>low)&(h<top))
    if keep.sum()<40:
        return None
    return np.column_stack((along[keep], inward[keep], h[keep], np.full(int(keep.sum()), group))).astype(np.float32)

def sections(samples, width, h, crown):
    """Equal area and group voting. Several projections of a single stereo triple count once."""
    along, across, height, group = samples.T
    use = ((along >= 0.) & (across > -.10*width) & (across < width*1.02) &
           (height > max(2.40, h*.50)) & (height < crown+.85))
    if use.sum() < 600:
        return np.empty((0, 6))
    a, d, y, k = samples[use].T
    # Within an occupied square take a per-group median, then combine the
    # group heights. Discard outliers and cells supported by only one group.
    code = np.floor(a/.4).astype(int)*1024 + np.floor(d/.4).astype(int)+64
    order = np.argsort(code*128+k, kind="stable")
    unique, idx, counts = np.unique((code*128+k)[order], return_index=True, return_counts=True)
    cells = {}
    for nk, i, count in zip(unique, idx, counts):
        if count < 6:
            continue
        cid, gid = divmod(int(nk),128)
        cells.setdefault(cid,[]).append((gid, float(np.median(y[order[i:i+count]]))))
    rows = []
    for cid, v in cells.items():
        if len(v)<2:
            continue
        vals = np.array([z for key,z in v])
        good = abs(vals - np.median(vals)) < .36
        if good.sum()<2 or np.ptp(vals[good])>.51:
            continue
        i, j = divmod(cid,1024)
        rows.append(((i+.5)*.4, (j-64+.5)*.4, np.median(vals[good]), int(good.sum()), i, j-64))
    return np.asarray(rows,float).reshape((-1,6))

def fitted(samples, b):
    """Compare a two-level row against unbroken and single-height roofs on withheld spatial cells."""
    from scipy.optimize import least_squares
    a, u, n, width = basis(b)
    h = b["height_m"]
    crown = h + b["ridge_rise"]
    if not (7. <= width <= 23. and 4.5 <= h <= 11. and 2. <= crown-h < 7.):
        return
    grid = sections(samples, width, h, crown)
    if len(grid)<160:
        return
    x, d, y, k, ix, iy = grid.T
    reserved = (ix+iy*2)%5 == 3
    near = (d>.025*width) & (d<.30*width)
    center = abs(d-.47*width)<.137*width
    slope = 2.*(crown-h)/width
    strips=[]
    for j in range(60):
        chosen = (ix==j)&~reserved
        side = chosen&near
        middle = chosen&center
        if side.sum()<2 or middle.sum()<2 or chosen.sum()<max(7,width*.88):
            break
        strips.append((.4*(j+.5), np.median((y-slope*d)[side]), np.median(y[middle]),
                       np.ptp(np.percentile(y[chosen],[15,85]))))
    if len(strips)<16:
        return
    across, offset, ridge, spread = np.asarray(strips).T
    level = float(np.median(offset[:4]))
    # A high roof reaches the clipped side. Its front slope then steps down
    # before the outward slope of the terminal hip flattens across its full width.
    if abs(level-h)>1.3 or abs(np.median(ridge[:4])-crown)>.85:
        return
    candidates = [j for j in range(6,len(strips)-8) if
                  np.median(offset[j-3:j])>level-.36 and offset[j-1]-offset[j]>.30 and
                  np.median(offset[j:j+3])<level-.76 and np.min(ridge[j:j+3])>h+.83]
    if not candidates or candidates[-1]-candidates[0]>1:
        return
    cut = max(candidates, key=lambda j: offset[j-1]-offset[j])
    joint = .4*cut
    rim = [j for j in range(cut+8,len(strips)) if spread[j]<.30 and
           ridge[j]<ridge[cut]-1.75 and abs(ridge[j]-np.median(offset[cut:cut+4]))<.96]
    if not rim:
        return
    end = rim[-1]
    lip = across[end]
    if (lip-joint < .49*width or lip-joint>1.25*width or end<len(strips)-3 or
            np.median(np.diff(ridge[end-6:end+1]))>-.105):
        return
    # Include the lower near pitch, opposite pitch and full terminal slope.
    # At the far corner a separate transverse roof may emerge from a valley.
    use = (x>joint+.18) & (x<lip-.18) & (d>.15) & (d<.77*width)
    train, test = use & ~reserved, use & reserved
    if train.sum()<86 or test.sum()<27:
        return
    def surfaces(params):
        left, right, m, cap, gradient = params
        return np.vstack((left + m*d, right - m*d, cap - gradient*x))
    def error(params):
        return (surfaces(params).min(axis=0)-y)[train]
    start = np.median(offset[cut:cut+4])
    guess = np.array([start, start+slope*.95*width, slope, ridge[end]+slope*lip, slope])
    lo = [h-3.5, h, .21, h+.5, .22]
    hi = [h+.6, crown+width*.71, 1.24, crown+width*1.4, 1.25]
    result = least_squares(error,np.clip(guess,lo,hi),bounds=(lo,hi),loss="soft_l1",
                           f_scale=.085,max_nfev=64)
    if not result.success:
        return
    left, right, m, cap, gradient = result.x
    top = .5*(left+right)
    peak = (cap-top)/gradient
    mid = .5*(right-left)/m
    # The roof meets its visible fascia slightly above the outer drip edge.
    eave = cap - gradient*(lip-.22)
    half = (top-eave)/m
    faces = surfaces(result.x)
    pred = faces.min(axis=0)
    support = [(int((train&(faces.argmin(0)==i)).sum()),int((test&(faces.argmin(0)==i)).sum())) for i in range(3)]
    trial = np.mean(abs(y[test]-pred[test]))
    before = np.mean(abs(y[test]-faces[:2,test].min(axis=0)))
    full = np.mean(abs(y[test]-(h+np.minimum(d[test],width-d[test])*slope)))
    stats=dict(step_m=round(joint,3),rim_m=round(float(lip),3),tip_m=round(float(lip-.22),3),
               eave_m=round(float(eave),3),ridge_m=round(float(top),3),apex_m=round(float(peak),3),
               axis_m=round(float(mid),3),half_width_m=round(float(half),3),
               gradients=[round(float(q),4) for q in (m,gradient)],stations=len(strips),
               planes=[list(r)for r in support],test_cells=int(test.sum()),train_cells=int(train.sum()),
               after_m=round(float(trial),4),before_m=round(float(before),4),continuous_m=round(float(full),4))
    if (min(v[0] for v in support)<12 or min(v[1] for v in support)<4 or
            trial>.23 or before-trial<.23 or full-trial<.62 or
            not .39<=m<=.91 or not .39<=gradient<=.91 or abs(m-gradient)>.15 or
            not .77*width<2.*half<1.16*width or abs(mid-.5*width)>.115*width or
            not 2.6<eave<h-.42 or not h+.5<top<crown-.48 or
            not joint+1.02<peak<lip-2.4 or joint<3.48 or joint>.67*width):
        return
    # A descending roof could belong to a canopy. Require a broad end wall,
    # independently present in two groups, below the new fascia.
    X, D, Y, G = samples.T
    check = ((abs(X-(lip-.48))<.65) & (abs(D-mid)<.46*width) &
             (Y>max(.4,eave*.15)) & (Y<eave-.36))
    walls = []
    for group in np.unique(G[check]):
        mask = check & (G==group)
        if (mask.sum()<110 or np.ptp(np.percentile(D[mask],[5,95]))<.46*width or
                np.ptp(np.percentile(Y[mask],[5,95]))<1.1):
            continue
        # Textureless faces have a positive halo behind the leading edge.
        # Use the inner quartile in each supported strip, with equal votes.
        series=[]
        for lo in np.linspace(mid-.46*width,mid+.46*width,11)[:-1]:
            side = mask & (D>=lo) & (D<lo+.092*width)
            if side.sum()>=18:
                series.append(np.percentile(X[side],25))
        if len(series)<5 or np.median(abs(np.asarray(series)-np.median(series)))>.25:
            continue
        walls.append(dict(group=int(group),x=round(float(np.median(series)),3),
                          strips=len(series),samples=int(mask.sum())))
    if len(walls)<2 or np.ptp([r["x"] for r in walls])>.37:
        return
    stop = round(float(np.median([r["x"] for r in walls])),3)
    if not .10 < lip-.22-stop < .78:
        return
    stats.update(walls=walls, wall_m=stop, height_source="revisit_stereo")
    return stats


def connector(out, previous):
    """A closed stepped joint, under the lower pitch. The old and new shells stay intact."""
    edge = out["terminal_near"]
    a, u, n, _ = frame(out, edge)
    other_edge = (edge+2)%4
    _, _, normal, _ = frame(previous, other_edge)
    if n@normal>-.997:
        raise ValueError("Cannot connect non-parallel ends")
    # Each station crosses the joint from eave to eave. Do not stretch the
    # observed roof itself or extend windows through the internal partition.
    sections=[]
    for block, i, wall in ((out, edge, False), (out, edge, True), (previous, other_edge, True),
                           (previous, other_edge, False)):
        pts = np.array(block["footprint_xz" if not wall else "roof_xz"])
        left, right = sorted((pts[i], pts[(i+1)%4]), key=lambda v: v@u)
        station = []
        for t in (0.,.25,.5,.75,1.):
            x, d = ((1.-t)*left+t*right-a)@np.stack((u,n)).T
            height = out["height_m"] + (1.-abs(t*2.-1.))*out["ridge_rise"]
            station.append(dict(x=round(float(x),5),d=round(float(-d),5),h=round(height-.028,5)))
        sections.append(station)
    if not all(q["d"]>r["d"]+.015 for first,last in zip(sections,sections[1:])
               for q,r in zip(first,last)):
        raise ValueError("Non-monotone terminal joint")
    return dict(kind="tail_joint",edge=edge,previous=previous["id"],sections=sections)


def make_sections(parent, rec, index):
    """Create the upper continuation and its lower end as individually closed physical volumes."""
    a,u,n,width = basis(parent)
    edge = parent["terminal_cap"]["edge"]
    outer = (np.array(parent["roof_xz"])-a)@np.stack((u,n)).T
    end = outer[:,0].max()
    joint = rec["step_m"]
    numbers = rec["axis_m"],rec["half_width_m"]
    low, high = numbers[0]-numbers[1],numbers[0]+numbers[1]
    def quad(start, stop, near, far):
        if edge==3:
            start,stop=stop,start
        return np.round([a+x*u+y*n for x,y in ((start,near),(stop,near),(stop,far),(start,far))],6).tolist()
    result=[]
    for j in (0,1):
        first = (end+.35 if not j else joint+.175)
        last = (joint-.175 if not j else rec["tip_m"])
        if last-first < 2.76:
            return []
        near,far = (float(outer[:,1].min()),float(outer[:,1].max())) if not j else (low,high)
        inner_near,inner_far = (0.,width) if not j else (near+.45,far-.45)
        wall_end = rec["wall_m"] if j else last-.08
        corners = quad(first+.08,wall_end,inner_near,inner_far)
        eaves = quad(first,last,near,far)
        key = index + j
        props = ("archetype","roof_swatch","wall_swatch","side_wall_swatch",
                 "observed_wall_rgb","observed_roof_rgb")
        block = {key:parent[key] for key in props}
        height = rec["eave_m"] if j else parent["height_m"]
        upper = 1 if j else parent["stories"]
        rise = round(rec["ridge_m"]-height,3) if j else parent["ridge_rise"]
        block.update(id=f"house_{key+1:02d}",index=key,source="terminal_stereo",is_core=True,
                     height_m=height,height_source="stereo",height_prior_m=height,stories=upper,
                     roof_profile_source="revisit_stereo",ridge_axis=0,ridge_rise=rise,
                     footprint_xz=corners,roof_xz=eaves,points_3d=[[x,height,z] for x,z in corners],
                     terminal_parent=parent["id"],terminal_level="low" if j else "high",
                     has_parapet=False,has_eave_overhang=True,front_cornice_brick=False,solar_heater=False,
                     courtyard_segments_xz=[],road_distance_m=0.,terminal_near=(edge+2)%4,
                     walls=[dict(edge_index=i,swatch=parent["wall_swatch"],role="facade",
                                 apertures=[]) for i in range(4)])
        if j:
            cuts = [0.,0.]
            cuts[int(edge==1)] = round(last-rec["apex_m"],3)
            block["hip_insets_m"]=cuts
        block["tail_joint"]=connector(block, parent if not j else result[0])
        result.append(block)
    return result


def collect(folder, survey, parents, replay, rear):
    from revisit_depth import extra_views
    rows={p["id"]:[] for p in parents}
    for cam, _, depth, record in extra_views(folder,survey,replay=replay):
        for p in parents:
            pts=local(p,cam,depth,record["group"])
            if pts is not None:
                rows[p["id"]].append(pts)
            data=local(p,cam,depth,record["group"],rear=True)
            if data is not None:
                rear.setdefault(p["id"],[]).append(data)
    return {b["id"]:fitted(np.vstack(rows[b["id"]]),b) for b in parents if rows[b["id"]]}


def restore(buildings, aligned, envelope, obstacles, folder, survey, *, links, fixed, trees):
    """Require a verified clipped parent, a clear site and direct wall returns."""
    if len(survey.get("revisits",[]))<6:
        return []
    approved={e["building"] for e in aligned if e.get("end_recovery")}
    parents=[b for b in buildings if b["id"] in approved and b.get("aligned_group")
             and b.get("roof_xz") and b.get("terminal_cap") and not b.get("protected")
             and b["id"] in envelope and not b.get("measured") and b.get("ridge_axis")==0
             and not any(w.get("apertures") or w.get("opening_evidence") for w in b["walls"])]
    if not parents:
        return []
    rear={}
    fits=collect(folder,survey,parents,False,rear)
    recovered=[]
    for parent in parents:
        record=fits.get(parent["id"])
        if not record:
            continue
        seed=max(b["index"] for b in buildings)+1
        blocks=make_sections(parent,record,seed)
        if not blocks:
            continue
        cover=Polygon(blocks[0]["roof_xz"]).union(Polygon(blocks[1]["roof_xz"])).convex_hull
        occupied=[Polygon(b.get("roof_xz",b["footprint_xz"])) for b in buildings if b is not parent]
        if (any(cover.distance(p)<.32 for p in occupied) or
                any(cover.distance(p)<.15 for p in obstacles) or
                any(q["id"]==b["id"] for b in buildings for q in blocks)):
            continue
        buildings.extend(blocks)
        recovered.append(dict(parent=parent["id"],children=[q["id"] for q in blocks],measurement=record))
        from transverse_garage import recover
        garage=recover(parent,blocks[1],record,rear.get(parent["id"]),buildings,links,envelope,fixed,trees)
        if garage:
            recovered[-1]["transverse"]=garage
    return recovered


def check(folder, spec, survey, meshes):
    """Re-estimate from the extra depth maps and check vertices of both GLB shells."""
    from scipy.spatial import cKDTree
    from projection import roof_planes
    rows=spec["layout_fit"].get("terminal_returns",[])
    by_id={b["id"]:b for b in spec["buildings"]}
    owners={b["id"] for b in by_id.values() if b.get("terminal_parent") or b.get("tail_joint")
            or b.get("source")=="terminal_stereo"}
    branches={b["id"] for b in by_id.values() if any(b.get(k) for k in
               ("return_joint","garage_return","side_peak"))}
    if (len(branches)!=sum("transverse" in r for r in rows) or
            branches!={r["transverse"]["building"]for r in rows if "transverse" in r}):
        raise ValueError("Unbound transverse roof")
    if not rows:
        if owners:
            raise ValueError("Unreported supplemental row")
        return
    approved={e["building"] for e in spec["layout_fit"]["aligned_rows"] if e.get("end_recovery")}
    parents=[by_id[r["parent"]] for r in rows]
    if len({b["id"] for b in parents})!=len(rows) or any(p["id"] not in approved for p in parents):
        raise ValueError("Unverified or repeated parent of a stepped roof")
    rear={}
    fits=collect(folder,survey,parents,True,rear)
    for rec,parent in zip(rows,parents,strict=True):
        expected=fits.get(parent["id"])
        if not expected or expected!=rec["measurement"] or len(rec["children"])!=2:
            raise ValueError("Stepped roof does not match the extra stereo views")
        upper,lower=(by_id[k] for k in rec["children"])
        if "transverse" in rec:
            from transverse_garage import verify as check_garage
            check_garage(parent,lower,rec,rear[parent["id"]],by_id,spec["trees"],meshes)
        blocks=make_sections(parent,expected,upper["index"])
        for actual,want in zip([upper,lower],blocks,strict=True):
            bid=actual["id"]
            if bid not in owners:
                raise ValueError("Missing or duplicated extension")
            owners.remove(bid)
            for key in ("id","index","roof_xz","footprint_xz","points_3d","height_source","height_m",
                        "terminal_parent","terminal_level","stories","ridge_axis","ridge_rise","hip_insets_m",
                        "tail_joint","terminal_near","source"):
                if actual.get(key)!=want.get(key):
                    raise ValueError("Changed terminal volume "+bid+" "+key)
            plan=roof_planes(actual)
            vertices=np.vstack([*plan,np.array(actual["points_3d"])])
            tris=meshes[bid]
            if cKDTree(tris.reshape(-1,3)).query(vertices)[0].max()>.003:
                raise ValueError("Missing terminal roof or wall")
            for face in plan[2:]:
                distances=np.linalg.norm(tris[:,:,None,:]-face[None,None,:,:],axis=-1)
                if np.min(np.max(np.min(distances,axis=1),axis=1))>.003:
                    raise ValueError("Missing hipped end face")
    if owners:
        raise ValueError("Extra unchecked terminal volumes")
