"""Recover secondary massing only where several calibrated pairs see it.

Coordinates are metres along, out from and above a wall. Never read holdouts,
previous meshes or a scene-specific model. Small hardware is inferred, not measured.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from stereo_envelope import frame


def support(pairs,mask,minimum=12):
    values, counts = np.unique(pairs[mask],return_counts=True)
    return [{"pair_index":int(i),"samples":int(n)} for i,n in zip(values,counts)
            if n>=minimum]


def peaks(x,inward,z,pairs,length,slope,rise,window_centers):
    """Find a persistent triangular return crossing a previously fitted roof plane."""
    use = (x>.02)&(x<length-.02)&(inward>-.24)&(inward<2.05)&(z>-.48)&(z<rise+.30)
    x,y,z,pairs = x[use],inward[use],z[use],pairs[use]
    if len(z)<120:
        return []
    # Aggregate first in narrow strips. Cross-validation is spatial, on alternate cells.
    step=.20
    grid=np.floor(x/step).astype(int)*32+np.floor((y+.24)/.31).astype(int)
    order=np.lexsort((z,grid))
    _,first,count=np.unique(grid[order],return_index=True,return_counts=True)
    reliable=count>=3
    ids=order[first[reliable]+count[reliable]*3//5]
    if len(ids)<28:
        return []
    X,Y,Z=x[ids],y[ids],z[ids]
    base=np.maximum(0.,Y)*slope
    residual=Z-base
    bins = np.arange(0,length+step,step)
    strength=np.zeros(len(bins))
    for i in range(len(bins)):
        r=residual[(abs(X-bins[i])<.18)&(Y<.80)]
        strength[i]=np.median(r) if len(r)>1 else 0.
    smooth=gaussian_filter1d(strength,1.2)
    maxima = find_peaks(smooth,distance=6,prominence=.25,height=.33)[0]
    candidates=[(bins[i],None) for i in maxima]
    for center,w in window_centers:
        if not any(abs(center-a)<.60 for a,_ in candidates):
            candidates.append((center,w))
    confirmed=[]
    for center,hint in candidates:
        if min(center,length-center)<.67:
            continue
        near = [(a,w) for a,w in window_centers if abs(a-center)<.55]
        small = bool(near) and np.max(smooth[abs(bins-center)<.5])<.96
        if small:
            center,width=min(near,key=lambda aw:abs(aw[0]-center))
        radius = 1.38 if small else 4.0
        crop = (np.abs(X-center)<radius)&(Y<(.80 if small else 2.05))
        train = crop & ((grid[ids]//32+grid[ids]%32)%3!=0)
        test=crop&~train
        if train.sum()<(9 if small else 26) or test.sum()<(4 if small else 10):
            continue
        def model(v):
            cx,peak,s = v
            return np.maximum(base,peak-abs(X-cx)*s)
        def loss(v):
            return (model(v)-Z)[train]
        bounds=([center-(.28 if small else .67),.35 if small else .74,.33],
                [center+(.28 if small else .67),min(rise*.95,1.12 if small else 3.45),.96])
        if bounds[1][1]<=bounds[0][1]+.03:
            continue
        initial=[center,np.clip(strength[np.argmin(abs(bins-center))]+.32,
                                bounds[0][1]+.01,bounds[1][1]-.01),.59]
        fit=least_squares(loss,initial,bounds=bounds,loss="soft_l1",f_scale=.14,max_nfev=35)
        cx,peak,pitch=fit.x
        half=peak/pitch
        reach=peak/slope
        if (half<.62 or half>4.7 or (small and not .45*width<half<1.12*width) or
                min(cx,length-cx)<half*.78 or not .38<reach<7.):
            continue
        target=model(fit.x)
        delta=target-base
        inside=delta>.10
        validation=test&inside
        if validation.sum()<(2 if small else 8):
            continue
        before,after = (float(np.mean(np.minimum(1.6,np.abs(g[validation]-Z[validation]))))
                        for g in (base,target))
        if after>min(.35,before*.68) or before-after<(.10 if small else .19):
            continue
        raised = peak-np.abs(x-cx)*pitch
        agree = ((raised-np.maximum(y,0.)*slope)>.13)&(abs(raised-z)<.27)
        minimum = 6 if small else 18
        evidence = support(pairs,agree,minimum)
        if (len(evidence)<2 or min(np.sum(agree&(x<cx-.12)),np.sum(agree&(x>cx+.12)))<minimum
                or np.ptp(y[agree])<min(.85,reach*.42)):
            continue
        half=min(half,cx-.045,length-cx-.045)
        candidate = dict(kind="cross_gable",x=round(float(cx),3),width=round(float(half*2),3),
                         rise=round(float(peak),3),depth=round(float(reach),3),evidence=evidence,
                         small=bool(small),validation_cells=int(validation.sum()),before_m=round(before,4),
                         after_m=round(after,4))
        if not any(abs(p["x"]-cx) < p["width"]*.5+half+.08 for p in confirmed):
            confirmed.append(candidate)
    return confirmed


def gables(b,xyz,pairs):
    h,rise=b["height_m"],b["ridge_rise"]
    if rise<.7:
        return []
    axis=b["ridge_axis"]
    cuts=b.get("hip_insets_m",(0.,0.))
    roof=dict(footprint_xz=b.get("roof_xz",b["footprint_xz"]))
    result=[]
    for i in range(4):
        a,u,n,length=frame(roof,i)
        run = (frame(roof,(i+1)%4)[3]*.5 if i%2==axis else cuts[int(i==(axis+1)%4)])
        if not run:
            continue
        plane=(xyz[:,::2]-a)@np.array([u,-n]).T
        centers=[]
        start,along,_,_=frame(b,i)
        for row in b["walls"][i].get("stereo_openings",[]):
            op=row["opening"]
            if op["kind"]=="window" and op["bottom"]+op["height"]>h-.76:
                centers.append((float((start+along*op["x"]-a)@u),op["width"]))
        for p in peaks(*plane.T,xyz[:,1]-h,pairs,length,rise/run,rise,centers):
            if p["depth"]>run-.15:
                continue
            result.append(dict(edge=i,**p))
    return result


def runs(values):
    padded=np.r_[0,np.asarray(values,dtype=np.int8),0]
    return list(zip(np.flatnonzero(np.diff(padded)==1),np.flatnonzero(np.diff(padded)==-1)))


def ridge_equipment(b,xyz,pairs):
    """Look for paired raised screens along a long ridge, not isolated vents."""
    roof = dict(footprint_xz=b.get("roof_xz",b["footprint_xz"]))
    edge=b["ridge_axis"]
    a,u,n,L=frame(roof,edge)
    W=frame(roof,(edge+1)%4)[3]
    if L<14 or W<6.:
        return []
    x,t=((xyz[:,::2]-a)@np.array([u,-n]).T).T
    t-=W*.5
    y=xyz[:,1]
    ridge=b["height_m"]+b["ridge_rise"]
    valid=(x>.6)&(x<L-.6)&(abs(t)<W*.24)&(y>ridge+.18)&(y<ridge+2.2)
    if valid.sum()<200:
        return []
    rails=[]
    step=.20
    for sign in (-1,1):
        flank=t*sign
        ticks=np.arange(.75,min(3.8,W*.24),step)
        if len(ticks)<4:
            return []
        # A screen should recur in many longitudinal slices.
        hist=np.array([np.unique(np.floor(x[valid&(abs(flank-c)<.17)]/.42)).size for c in ticks])
        k=np.argmax(hist)
        p=ticks[k]
        near=valid&(abs(flank-p)<.27)
        if hist[k]<max(14.,.88*L) or near.sum()<88 or len(support(pairs,near))<2:
            return []
        rails.append((float(np.median(t[near])),near))
    if abs(rails[1][0]+rails[0][0])>.57:
        return []
    common=rails[0][1]|rails[1][1]
    lo,hi = np.percentile(x[common],[2,98])
    top = float(np.percentile(y[common],76))
    if top-ridge<.38 or hi-lo<.46*L:
        return []
    # Fit the equipment envelopes inside the recess independently. Positions,
    # not a particular equipment type, can be recovered at this resolution.
    centers = np.arange(lo+.3,hi-.25,.33)
    level=[]
    for c in centers:
        area=(abs(x-c)<.19)&(abs(t)<.98)&(y>ridge-.95)&(y<top)
        level.append(float(np.median(y[area])) if area.sum()>7 else ridge-.95)
    units=[]
    for l,r in runs(gaussian_filter1d(level,.78)>ridge+.14):
        if r-l<3:
            continue
        start,end=centers[l]-.12,centers[r-1]+.12
        use=(x>start)&(x<end)&(abs(t)<1.05)&(y>ridge+.06)&(y<top+.15)
        if len(support(pairs,use))<2:
            continue
        units.append(dict(x=round(float((start+end)/2),3),width=round(float(end-start),3),
                          top=round(float(np.percentile(y[use],72)),3)))
    if len(units)<2:
        return []
    return [dict(kind="roof_service",edge=edge,x=round(float((lo+hi)/2),3),width=round(float(hi-lo),3),
                 depth=round(rails[1][0]-rails[0][0],3),top=round(top,3),units=units,
                 evidence=support(pairs,common))]


def annexes(x,d,y,rgb,pairs,length,height):
    """Two-dimensional coverage distinguishes a separate low roof from a rail or tree."""
    bright = rgb.mean(1)
    vegetation=rgb[:,1].astype(float)-.5*(rgb[:,0].astype(float)+rgb[:,2])
    solid=(d>1.75)&(d<6.8)&(y>1.95)&(y<min(4.65,height-.85))&(bright>38)&(vegetation<12)
    if solid.sum()<180:
        return []
    edges=np.arange(.0,length+.28,.28)
    occupied=np.histogram2d(x[solid],d[solid],bins=(edges,np.arange(1.8,6.85,.31)))[0]
    cols=(occupied>=2).sum(axis=1)
    answers=[]
    for l,r in runs(gaussian_filter1d(cols.astype(float),.72)>=4.):
        if not 2.0<=edges[r]-edges[l]<=8.5:
            continue
        selected=solid&(x>=edges[l])&(x<edges[r])
        if selected.sum()<155:
            continue
        bottom,top=np.percentile(y[selected],[14,90])
        if top-bottom>.75:
            continue
        flat = selected&(y>bottom-.15)&(y<top+.16)
        lo,hi=np.percentile(d[flat],[5,96])
        if hi-lo<1.62 or hi<3.65:
            continue
        covered=support(pairs,flat,25)
        if len(covered)<2 or len(np.unique(np.floor(d[flat]*3)))<6:
            continue
        a,b=edges[l],min(length-.06,edges[r])
        if b-a<1.9:
            continue
        answers.append(dict(kind="annex",x=round(float((a+b)*.5),3),width=round(float(b-a),3),
                            setback=round(float(lo),3),depth=round(float(hi-lo),3),
                            top=round(float(top),3),evidence=covered))
    return answers


def balconies(x,d,y,rgb,pairs,length,wall):
    """Only consider decks with a measured tall upper opening and a projecting rail band."""
    candidates=[]
    for group in wall.get("stereo_openings",[]):
        o=group["opening"]
        if o["kind"]=="window" and 2.55<o["bottom"]<6. and o["height"]>=1.58:
            candidates.append([o["x"],o["bottom"]])
    if not candidates:
        return []
    level=float(np.median(np.array(candidates)[:,1]))
    good=(d>1.08)&(d<3.56)&(y>level-.68)&(y<level+1.05)&(rgb.mean(1)>50)
    ticks=np.arange(0.,length+.32,.32)
    hist=np.histogram(x[good],ticks)[0]
    result=[]
    for l,r in runs(gaussian_filter1d(hist.astype(float),1.)>=5.):
        a,b=max(.10,ticks[l]),min(ticks[r],length-.1)
        entrances=[k for k,h in candidates if a-.4<=k<=b+.4 and abs(h-level)<.37]
        if not entrances or not 1.9<b-a<10.:
            continue
        match=good&(x>a)&(x<b)
        if match.sum()<120 or len(support(pairs,match,22))<2:
            continue
        width=np.ptp(np.percentile(d[match],[10,90]))
        bands=np.ptp(np.percentile(y[match],[9,90]))
        if width<.44 or not .48<bands<1.58:
            continue
        reach=float(np.percentile(d[match],82))
        if np.mean(abs(d[match]-reach)<.50)<.42:
            continue
        result.append(dict(kind="balcony",x=round(float((a+b)*.5),3),width=round(float(b-a),3),
                           depth=round(reach,3),top=round(level-.08,3),
                           upper_openings=entrances,evidence=support(pairs,match)))
    return result


def stairs(x,d,y,pairs,length):
    """A run requires a sustained drop perpendicular to the wall, in multiple independent baselines."""
    candidates=[]
    for center in np.arange(1.,length-1.,.35):
        nearby=(abs(x-center)<.82)&(y>.18)&(y<4.35)&(d>1.28)&(d<5.85)
        if nearby.sum()<120:
            continue
        uu,h=d[nearby],y[nearby]
        ticks=np.arange(1.55,5.8,.34)
        profile=np.array([np.percentile(r,52) if len(r:=h[abs(uu-k)<.19])>5 else np.nan for k in ticks])
        for start in (0,1,2):
            for end in (9,11,13):
                observed=profile[start:end]
                if len(observed)<8 or not np.isfinite(observed).all():
                    continue
                t=ticks[start:end]
                slope,intercept=np.polyfit(t,observed,1)
                residual=np.mean(abs(observed-(slope*t+intercept)))
                if not -.91<=slope<=-.43 or residual>.15 or observed[0]-observed[-1]<1.23:
                    continue
                if np.mean(np.diff(observed)<-.03)<.70:
                    continue
                good = nearby&(abs(y-(slope*d+intercept))<.41)&(d>t[0]-.18)&(d<t[-1]+.18)
                evidence=support(pairs,good,20)
                if (len(evidence)<2 or np.ptp(np.percentile(x[good],[7,93]))<.74 or
                        np.ptp(d[good])<2.55):
                    continue
                level=float(slope*t[0]+intercept-.40)
                depth=float(t[0]+level/(-slope))
                if not 1.45<level<3.8 or depth>7.2:
                    continue
                candidates.append((residual-.00045*good.sum(),dict(kind="stairs",x=round(float(center),3),
                     width=round(float(np.ptp(np.percentile(x[good],[4,96]))),3),depth=round(depth,3),
                     landing=round(float(t[0]),3),top=round(level,3),evidence=evidence)))
    return [min(candidates,key=lambda v:v[0])[1]] if candidates else []


def project_area(b,row):
    """A footprint for each side projection, with its own attachment edge excluded."""
    from shapely.geometry import Polygon
    i=row["edge"]
    a,u,n,L=frame(b,i)
    lo=max(.02,row["x"]-.5*row["width"])
    hi=min(L-.02,row["x"]+.5*row["width"])
    if row.get("kind")=="party_screen":
        lo,hi=row["x"]-.5*row["width"],row["x"]+.5*row["width"]
    if row.get("kind") in ("porch","lower_landing"):
        lo+=min(0,row["stair_side"]*row["run"])
        hi+=max(0,row["stair_side"]*row["run"])
    if row.get("kind")=="service_return":
        lo=min(lo,row["stair_x"])
        hi=max(hi,row["stair_x"])
    start=row.get("setback",.01)
    end=row.get("setback",0.)+row["depth"]
    return Polygon([a+u*x+n*y for x,y in [(lo,start),(hi,start),(hi,end),(lo,end)]])


def projected_tree_conflict(tree,feature,cloud,index):
    """Keep protected trees. A replicated, pale deck band can refute a low inferred crown."""
    if (feature["kind"]!="balcony" or tree.get("measured") or tree.get("protected")
            or tree.get("source_box") or tree.get("source_view") or tree["height_m"]>6.):
        return None
    ids=np.array(index.query_ball_point(tree["xz"],min(1.,.70*tree["radius_m"])),int)
    level=feature["top"]
    y=cloud["xyz"][ids,1]
    subset=(y>level-1.55)&(y<max(level+3.,tree["height_m"]+1.))
    if subset.sum()<50:
        return None
    y=y[subset]
    rgb=cloud["rgb"][ids[subset]].astype(float)
    green=2*rgb[:,1]-rgb[:,0]-rgb[:,2]>19
    deck=(y>level-.44)&(y<level+1.03)
    witness=support(cloud["pairs"][ids[subset]],deck,9)
    if (deck.mean()<.49 or green.mean()>.08 or np.mean(y>level+1.12)>.05 or
            len(witness)<2 or np.median(rgb[deck])<97 or np.median(np.ptp(rgb[deck],axis=1))>65):
        return None
    return dict(tree=tree["id"],xz=tree["xz"],height_m=tree["height_m"],evidence=witness,
                reason="inferred_crown_on_deck",surface_fraction=round(float(deck.mean()),4),
                foliage_fraction=round(float(green.mean()),4))


def service_walls(b,features):
    """Do not leave inferred terraced-house bays in a measured service entrance or window band."""
    if (not any(f["kind"]=="roof_service" for f in features) or
            not any(len(w.get("partial_openings",[]))>=4 for w in b["walls"])):
        return
    from facade_geometry import wall_openings
    from facade_scan import conflicts
    for i,w in enumerate(b["walls"]):
        if (w["role"]=="party_wall" or w.get("opening_evidence")=="reviewed"
                or any(r["evidence"] not in ("partial_sill","stereo_frame","image_edges")
                       for r in w.get("opening_evidence",[]))
                or not w.get("stereo_openings") or w.get("registered_openings")):
            continue
        length=frame(b,i)[3]
        inferred=[]
        keep=[g["opening"] for g in w["stereo_openings"]+w.get("partial_openings",[])]
        # An exterior stair is observed; the opening it serves is an inference.
        # No speculative portal goes through another protected opening.
        for obj in features:
            if obj["kind"]!="stairs" or obj["edge"]!=i:
                continue
            y=obj["top"]+.035
            h=min(b["height_m"]-y-.205,2.10)
            if h<1.72:
                continue
            op=dict(kind="door",x=obj["x"],width=round(min(1.12,obj["width"]-.13),3),
                    height=round(h,3),bottom=round(y,3),depth=.19)
            if (op["width"]>=.67 and op["x"]-op["width"]*.5>.24 and
                    op["x"]+op["width"]*.5<length-.24 and not any(conflicts(op,k) for k in keep)):
                keep.append(op)
                inferred.append(op)
        before=w["apertures"]
        w["apertures"]=keep
        try:
            wall_openings(b,i,length,b["height_m"])
        except ValueError:
            w["apertures"]=before
            continue
        w["service_layout"]=dict(dropped_templates=[o for o in before if o not in keep],
            landing_access=inferred,source="equipment_and_repeated_glazing")
        if inferred:
            w["opening_evidence"].extend(dict(kind="door",x=q["x"],evidence="inferred_stair_access")
                                         for q in inferred)


def reconstruct(buildings,measures,cloud,obstacles,trees=None):
    """New massing cannot cross the neighbouring block or displace a measured object."""
    from shapely.geometry import Polygon,Point
    points=cloud["xyz"]
    tree=cKDTree(points[:,::2])
    roofs = {b["id"]:Polygon(b.get("roof_xz",b["footprint_xz"])) for b in buildings}
    taken=[project_area(b,w["porch"]) for b in buildings for w in b["walls"] if w.get("porch")]
    status=[]
    for b in buildings:
        if b["id"] not in measures or b.get("ridge_rise",0.)<.55:
            continue
        p=np.array(b.get("roof_xz",b["footprint_xz"]))
        center=p.mean(axis=0)
        ids=np.array(tree.query_ball_point(center,np.linalg.norm(p-center,axis=1).max()+7.),int)
        xyz,pairs,rgb=points[ids],cloud["pairs"][ids],cloud["rgb"][ids]
        features=gables(b,xyz,pairs)+ridge_equipment(b,xyz,pairs)
        features.extend(w["porch"] for w in b["walls"] if w.get("porch"))
        from gable_plane import add_faces
        add_faces(b, features, xyz, pairs, cloud.get("perimeter"))
        if b.get("terminal_gable"):
            new=b["terminal_gable"]
            if any(f["kind"]=="cross_gable" and f["edge"]==new["edge"] and
                   abs(f["x"]-new["x"]) < (f["width"]+new["width"])*.5+.08 for f in features):
                raise ValueError("Conflicting independently measured roof extensions")
            features.append(new)
        for i,w in enumerate(b["walls"]):
            if str(i) not in measures[b["id"]]["planes"] or w["role"]=="party_wall":
                continue
            a,u,n,length=frame(b,i)
            x,d=((xyz[:,::2]-a)@np.array([u,n]).T).T
            mask=(x>.02)&(x<length-.02)&(d>0)&(d<7.)
            xx,dd,yy,colors,tags=x[mask],d[mask],xyz[mask,1],rgb[mask],pairs[mask]
            side = (annexes(xx,dd,yy,colors,tags,length,b["height_m"])+
                    balconies(xx,dd,yy,colors,tags,length,w)+stairs(xx,dd,yy,tags,length))
            from deck_probe import measure as measure_decks, place_partitions
            band = (x>.02)&(x<length-.02)&(d>-.32)&(d<3.65)
            grade = measures[b["id"]]["planes"][str(i)].get("grade")
            local = x[band], d[band], xyz[band,1], rgb[band], pairs[band]
            side.extend(measure_decks(b,i,a,u,n,length,grade,local,cloud.get("perimeter"),side))
            for obj in side:
                row=dict(**obj,edge=i)
                area=project_area(b,row)
                if (not area.is_valid or area.area<1. or
                        any(area.distance(other)<.10 for key,other in roofs.items() if key!=b["id"]) or
                        any(area.distance(other)<.07 for other in [*taken,*obstacles])):
                    status.append(dict(building=b["id"],kind=obj["kind"],edge=i,skipped="occupied"))
                    continue
                conflicts=[t for t in trees or [] if area.distance(Point(t["xz"]))<.49]
                reviews=[projected_tree_conflict(t,row,cloud,tree) for t in conflicts]
                if any(evidence is None for evidence in reviews):
                    status.append(dict(building=b["id"],edge=i,kind=obj["kind"],skipped="tree_conflict"))
                    continue
                if conflicts:
                    for t in conflicts:
                        trees.remove(t)
                    row["excluded_guesses"]=reviews
                if row["kind"]=="balcony":
                    place_partitions(w,row)
                taken.append(area)
                features.append(row)
        if features:
            service_walls(b, features)
            b["stereo_structures"]=features
            status.extend(dict(building=b["id"],edge=q["edge"],kind=q["kind"],
                               pairs=len(q["evidence"])) for q in features)
    return status


def protect_site(buildings,walls,shrubs,basins=()):
    """Reserve the space occupied by measured extensions and raised driveways."""
    from shapely.geometry import Point,LineString,Polygon
    from shapely.ops import unary_union
    protected=[Polygon(b["outer_xz"]) for b in basins]
    for b in buildings:
        for obj in [*b.get("stereo_structures",[]),*b.get("revisit_structures",[])]:
            if obj["kind"] in ("balcony","annex","stairs","porch","service_return","party_screen","end_deck","plant_box","lower_landing"):
                protected.append(project_area(b,obj))
        for i,w in enumerate(b["walls"]):
            for group in w.get("stereo_openings",[]):
                op=group["opening"]
                if op["kind"]=="window" or op["bottom"]<=.20:
                    continue
                run=min(w["neighbor_gap_m"]-.25,max(2.,(op["bottom"]-.06)*7.2))
                protected.append(project_area(b,dict(edge=i,x=op["x"],width=op["width"]+.30,depth=run)))
    if not protected:
        return {}
    space=unary_union(protected)
    removed_walls=[q for q in walls if LineString([q["a_xz"],q["b_xz"]]).distance(space)<.10]
    removed_shrubs=[q for q in shrubs if Point(q["xz"]).distance(space)<q["radius_m"]+.04]
    if any(q.get("measured") or q.get("protected") or q.get("source_box")
           for q in removed_walls+removed_shrubs):
        raise ValueError("A measured extension would displace a protected site feature")
    walls[:]=[w for w in walls if w not in removed_walls]
    shrubs[:]=[s for s in shrubs if s not in removed_shrubs]
    return dict(excluded_boundaries=removed_walls,excluded_shrubs=removed_shrubs)
