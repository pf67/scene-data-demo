"""Rejoin a perpendicular garage with a stepped row using disjoint stereo groups."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon
from stereo_envelope import frame, unreviewed
from terminal_returns import basis


def roof_cells(data,width,level,top):
    # Metric samples require a vertical consensus from separate stereo groups.
    x,d,y,tag=data.T
    sel=((x>-.25*width)&(x<1.04*width)&(d>width-.4)&(d<1.85*width)&
         (y>max(2.38,level-2.6))&(y<top+.31))
    if sel.sum()<400:
        return np.empty((0,6))
    x,d,y,tag=data[sel].T
    key=(np.floor(x/.37).astype(int)*1024+np.floor(d/.37).astype(int)+96)*128+tag.astype(int)
    order=np.argsort(key,kind="stable")
    ids,beg,n=np.unique(key[order],return_index=True,return_counts=True)
    store={}
    for k,offset,count in zip(ids,beg,n):
        if count<6:
            continue
        cell,group=divmod(k,128)
        store.setdefault(cell,[]).append(float(np.median(y[order[offset:offset+count]])))
    out=[]
    for cell,heights in store.items():
        if len(heights)<2:
            continue
        good=abs(np.asarray(heights)-np.median(heights))<.32
        if good.sum()<2:
            continue
        i,j=divmod(cell,1024)
        out.append([.37*(i+.5),.37*(j+.5-96),np.median(np.asarray(heights)[good]),good.sum(),i,j-96])
    return np.array(out,float).reshape(-1,6)


def fit(data,parent,record):
    from scipy.optimize import least_squares
    origin,u,n,width=basis(parent)
    cells=roof_cells(data,width,parent["height_m"],parent["height_m"]+parent["ridge_rise"])
    if len(cells)<140:
        return
    X,D,Y,N,ix,iy=cells.T
    # The outer transverse pitch meets two lower planes at a single ridge.
    eave=record["eave_m"]
    center=record["step_m"]
    xzone=(X>center-.47*width)&(X<center+.53*width)&(D<width*1.62)&(D>width+.13)
    valid=xzone&(Y>eave-.77)
    test=(ix-iy*2)%5==2
    train=~test&valid
    test=test&valid
    if train.sum()<120 or test.sum()<30:
        return
    def heights(q):
        apex,peak,m0,m1,stop,pitch=q
        return np.vstack([peak+(X-apex)*m0,peak-(X-apex)*m1,eave+pitch*(stop-D)])
    def delta(q):
        return (heights(q).min(axis=0)-Y)[train]
    m=record["gradients"][0]; start=record["ridge_m"]
    guess=[center,start,m,m,1.56*width,m]
    bounds=([center-.24*width,start-1.45,.32,.32,1.33*width,.34],
            [center+.24*width,start+1.20,.88,.88,1.80*width,.9])
    fit=least_squares(delta,guess,bounds=bounds,loss="soft_l1",f_scale=.102,max_nfev=90)
    if not fit.success:
        return
    apex,peak,m0,m1,stop,pitch=fit.x
    f=heights(fit.x)
    actual=f.min(0)
    residual=Y-actual
    use=abs(residual)<.34
    support=[int((test&use&(f.argmin(axis=0)==j)).sum())for j in range(3)]
    end_peak=stop-(peak-eave)/pitch
    x0=apex-(peak-eave)/m0
    x1=apex+(peak-eave)/m1
    if (min(support)<5 or sum(support)<.75*test.sum() or abs(apex-center)>1.3 or
            max(m0,m1,pitch)-min(m0,m1,pitch)>.14 or
            not .70*width<x1-x0<1.24*width or abs(peak-start)>.6 or
            not width+.23<end_peak<width*1.34 or not .28*width<stop-end_peak<.68*width):
        return
    # Make the shared edge slightly higher than the end fascia and keep
    # the two faces of the gable symmetric around their measured centre.
    near=round(width+.46,3)
    eave=round(float(eave-.10),3)
    peak=round(float(peak),3)
    front=round(float(stop+.19),3)
    toe=round(max(near+.62,float(end_peak)),3)
    left,right=round(float(x0),3),round(float(x1),3)
    if not (near<toe<front-.8 and front-near>4.6 and right-left>7.8):
        return
    middle=.5*(left+right)
    full_h=eave+(peak-eave)*np.minimum(1.-2.*abs(X-middle)/(right-left), (front-D)/(front-toe))
    original=eave+(peak-eave)*(1.-2.*abs(X-middle)/(right-left))
    from stereo_structures import peaks
    x,d,y,tag=data.T
    scan=(x>left-.25)&(x<right+.25)&(d>near)&(d<front+.7)
    pos=right-x if parent["terminal_cap"]["edge"]==1 else x-left
    features=peaks(pos[scan],front-d[scan],y[scan]-eave,tag[scan].astype(int),
                   right-left,(peak-eave)/(front-toe),peak-eave,[])
    peaks_here=[p for p in features if not p["small"] and p["width"]>3.6
                and p["depth"]<front-toe-.15 and len(p["evidence"])>=2]
    if len(peaks_here)!=1:
        return
    gable=dict(peaks_here[0],edge=2,revisit=True)
    gable["groups"]=[dict(group=k["pair_index"],samples=k["samples"])for k in gable.pop("evidence")]
    keep=(X>left)&(X<right)&(D>near)&(D<front)&test
    # The independent pitch test uses the main roof without the extra gable.
    before=float(np.mean(abs(Y[keep]-original[keep])))
    after=float(np.mean(abs(Y[keep]-full_h[keep])))
    if keep.sum()<27 or after>.265 or before-after<.23:
        return
    # Confirm two broad end planes separated in range. Leave door positions
    # for the image check, including the bay which recedes beneath the eaves.
    rear=(y>1.2)&(y<eave-.51)&(abs(d-stop)<1.23)
    panels=[]
    for j in (0,1):
        offset=.5*(right-left)*(j+.5)
        inside=abs(pos-offset)<.168*(right-left)
        points=rear&inside
        if points.sum()<100 or np.ptp(np.percentile(pos[points],[8,92]))<1.7:
            return
        samples=[]
        for g in np.unique(tag[points]):
            valid=points&(tag==g)
            if valid.sum()>=80 and np.ptp(np.percentile(pos[valid],[5,95]))>1.58:
                samples.append(dict(group=int(g),count=int(valid.sum()),distance=round(float(np.median(d[valid])),3)))
        if not samples:
            return
        panels.append(dict(samples=samples,wall_m=round(float(np.median(d[points])),3)))
    wall=round(front-.09,3)
    if (len({k["group"]for a in panels for k in a["samples"]})<2 or
            not .25<abs(panels[0]["wall_m"]-panels[1]["wall_m"])<1.16 or
            not -.22<wall-max(p["wall_m"]for p in panels)<.42 or
            wall-min(p["wall_m"]for p in panels)>1.2):
        return
    for p in panels:
        p["pocket_m"]=round(max(.11,wall-p["wall_m"]),3)
    heights=[]
    yard=(x>left+.4)&(x<right-.4)&(d>front+.63)&(d<front+2.56)&(y>-.8)&(y<eave-1.9)
    for group in np.unique(tag[yard]):
        pts=y[yard&(tag==group)]
        if len(pts)>50 and np.ptp(np.percentile(pts,[15,85]))<.34:
            heights.append(dict(group=int(group),y=round(float(np.median(pts)),3)))
    if len(heights)<2 or np.ptp([p["y"]for p in heights])>.34:
        return
    grade=round(float(np.median([p["y"]for p in heights])),3)
    if not (.04<grade<1.55 and 2.6<eave-grade<4.22):
        return
    return dict(left_m=left,right_m=right,near_m=near,front_m=front,wall_m=wall,
                peak_m=peak,eave_m=eave,toe_m=toe,grade=grade,grades=heights,
                train_cells=int(train.sum()),test_cells=int(keep.sum()),support=support,
                before_m=round(before,4),after_m=round(after,4),gable=gable,panels=panels)


def return_shape(parent, low, q):
    """Construct the transverse roof and a raised, closed junction into the two existing pitches."""
    a,u,n,width=basis(parent)
    left,right=q["left_m"],q["right_m"]
    front,near=q["front_m"],q["near_m"]
    height=q["eave_m"]
    rise=round(q["peak_m"]-height,3)
    def quad(lo,hi,back,end):
        if parent["terminal_cap"]["edge"]==3:
            lo,hi=hi,lo
        return np.round([a+x*u+y*n for x,y in ((lo,back),(hi,back),(hi,end),(lo,end))],6).tolist()
    roof=quad(left,right,near,front)
    wall=quad(left+.425,right-.425,near+.085,q["wall_m"])
    body=dict(footprint_xz=wall,roof_xz=roof,points_3d=[[x,height,z]for x,z in wall],
              height_m=height,ridge_rise=rise,ridge_axis=1,hip_insets_m=[0.,round(front-q["toe_m"],3)],
              height_source="stereo",roof_profile_source="transverse_stereo",
              garage_return=dict(parent=parent["id"],grade=q["grade"],panels=q["panels"]))
    # A cap sweeps into the existing sloping roofs as far as their
    # intersection. The obscured valley itself is not an observation.
    lo,axis,normal,_=frame(body,0)
    sections=[[],[],[]]
    for t in (0.,.25,.50,.75,1.):
        p=(1.-t)*np.array(roof[0])+t*np.array(roof[1])
        x=(p-a)@u
        z=height+rise*(1.-abs(2.*t-1.))
        receiver=low if x>=np.min((np.array(low["roof_xz"])-a)@u) else parent
        halves=(np.array(receiver["roof_xz"])-a)@n
        run=np.ptp(halves)*.5
        inset=np.clip((z-receiver["height_m"])/receiver["ridge_rise"],0.,1.)*run
        stop=halves.max()-inset-.12
        for row,d in zip(sections,(near+.085,near,stop),strict=True):
            xx,dd=(a+x*u+d*n-lo)@np.stack((axis,normal)).T
            row.append(dict(x=round(float(xx),5),d=round(float(-dd),5),h=round(z-.023,5)))
    body["return_joint"]=dict(kind="garage_joint",edge=0,sections=sections)
    body["side_peak"]=q["gable"]
    return body


def conflicting_tree(t, parent, data, roof):
    """Exclude only a low procedural tree entirely underneath a measured roof."""
    if (any(t.get(k) for k in ("protected","measured","source_box","source_view")) or
            t["height_m"]>5.25 or not roof.contains(Point(t["xz"]).buffer(.65))):
        return
    a,u,n,_=basis(parent)
    x,d=(np.asarray(t["xz"])-a)@np.stack((u,n)).T
    along,across,h,tags=data.T
    inside=(along-x)**2+(across-d)**2 < .64**2
    if inside.sum()<100 or np.percentile(h[inside],5)<t["height_m"]+1.1:
        return
    witnesses=[]
    for tag in np.unique(tags[inside]):
        hit=h[inside&(tags==tag)]
        if len(hit)>=34:
            witnesses.append(dict(group=int(tag),samples=len(hit),height=round(float(np.median(hit)),3)))
    if len(witnesses)<2 or np.ptp([w["height"]for w in witnesses])>.41:
        return
    return dict(id=t["id"],xz=t["xz"],height_m=t["height_m"],evidence=witnesses,
                reason="inferred_tree_below_verified_roof")


def recover(parent,low,record,samples,buildings,links,layout,obstacles,trees):
    """Only replace an unsupported fragment mostly inside the newly measured roof, never an assigned building."""
    if not samples:
        return
    data=np.vstack(samples)
    scan=fit(data,parent,record)
    if not scan:
        return
    body=return_shape(parent,low,scan)
    roof=Polygon(body["roof_xz"])
    if any(roof.distance(p)<.18 for p in obstacles):
        return
    close=[b for b in buildings if roof.distance(Polygon(b.get("roof_xz",b["footprint_xz"])))<.32]
    if len(close)!=1:
        return
    original=close[0]
    old=Polygon(original["footprint_xz"])
    if (original["id"] in links or original["id"] in layout or original.get("roof_xz") or
            original.get("aligned_group") or original.get("hip_insets_m") or
            original.get("source")!="single_photo_bev" or original["stories"]!=1 or
            original["height_source"]!="stereo" or original["roof_swatch"]!="slate_roof" or
            original.get("protected") or original.get("measured") or original.get("terminal_parent") or
            not unreviewed(original,links) or old.area>.68*roof.area or
            old.intersection(roof).area<.68*old.area):
        return
    omitted=[]
    for tree in trees:
        if roof.distance(Point(tree["xz"]))>=.56:
            continue
        evidence=conflicting_tree(tree,parent,data,roof)
        if not evidence:
            return
        omitted.append(evidence)
    if len(omitted)>2:
        return
    receipt=dict(building=original["id"],previous=original["footprint_xz"],roof=scan,trees=omitted)
    trees[:]=[t for t in trees if not any(p["id"]==t["id"] for p in omitted)]
    original.update(body)
    original["walls"]=[dict(edge_index=i,swatch=original["wall_swatch"],role="facade",apertures=[])
                       for i in range(4)]
    return receipt


def verify(parent,low,record,samples,by_id,trees,meshes):
    from scipy.spatial import cKDTree
    from projection import roof_planes
    receipt=record["transverse"]
    b=by_id[receipt["building"]]
    data=np.vstack(samples)
    scan=fit(data,parent,record["measurement"])
    if not scan or scan!=receipt["roof"]:
        raise ValueError("Transverse garage estimate cannot be reproduced")
    for key,value in return_shape(parent,low,scan).items():
        if b.get(key)!=value:
            raise ValueError("Changed transverse garage volume "+key)
    shell=meshes[b["id"]]
    face=roof_planes(b)
    verts=np.vstack([*face,np.array(b["points_3d"])])
    if cKDTree(shell.reshape(-1,3)).query(verts)[0].max()>.003:
        raise ValueError("Missing transverse hip or eave")
    if np.min(np.max(np.min(np.linalg.norm(shell[:,:,None,:]-face[2][None,None,:,:],
                                            axis=-1),axis=1),axis=1))>.003:
        raise ValueError("Missing front pitch above the garage")
    cover=Polygon(b["roof_xz"])
    outline=Polygon(receipt["previous"])
    if (not outline.is_valid or outline.area>.68*cover.area or outline.area<1.
            or outline.intersection(cover).area<.68*outline.area):
        raise ValueError("Unmatched fragment under the garage")
    for row in receipt["trees"]:
        if any(q["id"]==row["id"] for q in trees) or conflicting_tree(row,parent,data,cover)!=row:
            raise ValueError("A crown exclusion does not match the garage observations")
