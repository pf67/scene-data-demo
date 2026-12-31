"""Recover an unlabelled row when several independent sloping roofs share a measured axis.

Only connected, low-confidence groups can be replaced. An isolated house, a
manually reviewed part, a second orientation or an obstructed plan is retained.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from stereo_envelope import roof_profile,measure_wall
from stereo_roofs import shape_profile
from shapely.geometry import Polygon
from stereo_structures import support,runs

def roof_axes(xyz):
    heights=xyz[:,1]
    top=(heights>3.45)&(heights<14.)
    p=xyz[top][:,[0,2,1]].astype(float)
    if len(p)<500:return
    keys=np.floor(p[:,:2]/.45).astype(int)
    _,indices=np.unique(keys,axis=0,return_index=True)
    tree=cKDTree(p[:,:2])
    q=p[indices]
    neigh=tree.query_ball_point(q[:,:2],.73)
    signals=[]
    for point,ids in zip(q,neigh):
        if len(ids)<10:continue
        x,z,h=(p[ids]-point).T
        M=np.column_stack([x,z,np.ones(len(x))])
        if np.linalg.cond(M)>7.:continue
        fit=np.linalg.lstsq(M,h,rcond=None)[0]
        if .28<np.linalg.norm(fit[:2])<.78 and np.std(h-M@fit)<.073:
            signals.append((np.arctan2(fit[1],fit[0]),*point))
    if len(signals)<90:return
    vec=np.array(signals)
    phi=np.exp(4j*vec[:,0]);mean=phi.mean()
    angle=np.angle(mean)/4
    d=np.angle(phi/mean)/4
    good=abs(d)<np.radians(8.)
    if good.sum()<80 or abs(mean)<.72:return
    return float(angle+np.median(d[good])),round(float(abs(mean)),3),int(good.sum())

def axes_for_group(members,index,xyz):
    angles=[];notes=[]
    for b in members:
        p=np.array(b["footprint_xz"]);center=p.mean(0)
        ids=sorted(index.query_ball_point(center,np.linalg.norm(p-center,axis=1).max()+4.5))
        answer=roof_axes(xyz[ids])
        if not answer:return
        theta,score,count=answer
        angles.append(theta);notes.append((round(float(np.degrees(theta)),3),score,count))
    mean=np.angle(np.mean(np.exp(4j*np.array(angles))))/4
    theta=np.angle(np.exp(4j*(np.array(angles)-mean)))/4
    if np.ptp(theta)>np.radians(6):return
    angle=mean+np.median(theta)
    box=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    return box,notes

def infer_row(blocks,xyz,tags,index):
    answer=axes_for_group(blocks,index,xyz)
    if answer is None:return
    axes,summary=answer
    outlines=[np.array(b["footprint_xz"])for b in blocks]
    centers=np.array([p.mean(axis=0)for p in outlines])
    center=centers.mean(0)
    radius=np.linalg.norm(np.vstack(outlines)-center,axis=1).max()+3.7
    ids=np.array(index.query_ball_point(center,radius),int)
    pts=xyz[ids];pairs=tags[ids]; y=pts[:,1];xy=pts[:,::2]-center
    ground=y[(y>-1.25)&(y<1.7)]
    if len(ground)<160:return
    grade=float(np.median(ground))
    roof=(y>grade+2.9)&(y<grade+10.5)
    if roof.sum()<3000:return
    ridge_level=np.percentile(y[roof],95)
    top=roof&(y>ridge_level-.46)&(y<ridge_level+.68)
    if top.sum()<350:return
    span=np.ptp(np.percentile(xy[top]@axes.T,[7,93],axis=0),axis=0)
    if span.max()<12. or span.max()<2.35*span.min():return
    if span[0]>span[1]:axes=np.stack([-axes[1],axes[0]])
    if np.median(xy[top]@axes[0])>0:axes=-axes
    x,z=(xy@axes.T).T
    mids=(centers-center)@axes.T
    spine=np.median(x[top])
    # Find facade support below the eaves, excluding the ground and vehicles.
    wall=(y>grade+.89)&(y<grade+2.79)
    edges=np.arange(-radius,radius+.16,.16)
    density=gaussian_filter1d(np.histogram(x[wall],edges)[0].astype(float),1.4)
    peaks=find_peaks(density,distance=10,height=30)[0]
    hits=[]
    for k in peaks:
        pos=edges[k]+.08
        band=wall&(abs(x-pos)<.52)
        coverage=int(np.count_nonzero(np.histogram(z[band],np.arange(-radius,radius+1.,1.))[0]>=6))
        hits.append((round(float(np.median(x[band])),3),coverage,round(float(density[k]))))
    def best(low,high,coverage):
        options=[v for v in hits if low<=v[0]<=high and v[1]>=coverage]
        if options:return max(options,key=lambda v:v[1]*v[2])[0]
    rear=best(spine-8.8,spine-3.4,9)
    if rear is None:return
    ahead=2*spine-rear
    inner=best(ahead-1.7,ahead+1.7,4)
    if inner is None:return
    forward=best(inner+4.8,inner+12.5,12)
    if forward is None:return
    front=wall&(abs(x-forward)<.91)
    bins=np.arange(-radius,radius+.33,.33)
    density=gaussian_filter1d(np.histogram(z[front],bins)[0].astype(float),1.)
    threshold=max(6.,.20*np.percentile(density,92))
    spans=[(bins[a],bins[b])for a,b in runs(density>threshold)if 5.1<bins[b]-bins[a]<19.5]
    if len(spans)!=len(blocks)-1 or len(spans)<2:return
    if min(b[0]-a[1]for a,b in zip(spans,spans[1:]))<1.38:return
    return dict(center=center,axes=axes,mids=mids,summary=summary,ids=ids,pts=pts,grade=grade,top=top,
                spans=spans,rear=rear,inner=inner,forward=forward,spine=spine,x=x,z=z,y=y,tag=pairs)


def propose_group(members,xyz,tags,index,barriers=(),limits=None):
    params=infer_row(members,xyz,tags,index)
    if not params:return []
    x,z,y,pts,axes,center,spans,inner,outer,rear,grade=[params[k]for k in
        ("x","z","y","pts","axes","center","spans","inner","forward","rear","grade")]
    bins=np.arange(spans[0][0]-5.,spans[-1][1]+5.,.45)
    usable=(x>rear)&(x<inner)&(y>grade+2.6)&(y<grade+10.3)
    density=np.histogram2d(z[usable],x[usable],bins=(bins,np.linspace(rear,inner,21)))[0]
    continuous=[(bins[a],bins[b]) for a,b in runs((density>=3).sum(1)>=9)
                if bins[a]<=spans[0][0]+.65 and bins[b]>=spans[-1][1]-.90]
    if len(continuous)!=1:return []
    z0,z1=continuous[0]
    z0=max(z0,spans[0][0]-3.2)
    z1=min(z1,spans[-1][1]+2.)
    if not (16.<z1-z0<56.):return []
    order=sorted(range(len(members)),key=lambda i:params["mids"][i,0])
    if params["mids"][order[0],0]>inner-1.:return []
    order=[order[0]]+sorted(order[1:],key=lambda i:params["mids"][i,1])
    proposed=[]
    def cap(left,lo,right,hi):return np.array([[left,lo],[left,hi],[right,hi],[right,lo]])@axes+center
    pads=.56
    poses=[cap(rear-.80,z0,inner+.72,z1)]+[cap(inner+1.11,lo-pads,outer+.60,hi+pads)for lo,hi in spans]
    if limits is not None:
        a,b,c,d=limits
        def in_bounds(p):
            return (np.min(p[:,0])>=a and np.max(p[:,0])<=b and
                    np.min(p[:,1])>=c and np.max(p[:,1])<=d)
        for j in range(16):
            p=poses[0]
            edges=[v for v in (0,1) if not in_bounds(p[[v,3-v]])]
            if not edges:break
            for side in edges:
                p[[side,3-side]]+=axes[1]*(.20 if side==0 else -.20)
        if (any(not in_bounds(p) for p in poses) or
                np.linalg.norm(poses[0][0]-poses[0][1])<max(16.,z1-z0-3.25)):
            return []
    outlines=[]
    for n,(i,p) in enumerate(zip(order,poses)):
        old=members[i]
        poly=Polygon(p)
        previous=Polygon(old["footprint_xz"])
        covered=poly.intersection(previous).area/min(poly.area,previous.area)
        if (covered<.36 or not .35<poly.area/previous.area<2.9 or
            any(poly.distance(q)<.33 for q in outlines) or any(poly.distance(q)<.10 for q in barriers)):
            return []
        outlines.append(poly)
        local=(pts[:,::2]-p.mean(0))@axes.T
        radii=np.ptp(p@axes.T,axis=0)*.5
        inside=(abs(local)<radii-.08).all(1)&(y>grade+2.5)&(y<grade+10.)
        part=pts[inside]
        source=support(params["tag"],inside,65)
        if len(source)<2:return []
        q=shape_profile(part,p)
        if not q or q['cells']<34 or q["ridge_rise"]<.70:return []
        trial=dict(old,footprint_xz=p.round(6).tolist(),height_m=q["height_m"],ridge_rise=q["ridge_rise"],
                   ridge_axis=q["ridge_axis"],stories=1)
        trial["points_3d"]=[[cx,trial["height_m"],cz]for cx,cz in trial["footprint_xz"]]
        hip=roof_profile(trial,pts)
        wall=measure_wall(index,xyz,trial,0 if n==0 else 2)
        if (not wall or wall["cells"]<40 or wall["support"]<.29 or wall["vertical_m"]<1.42
                or wall["median_m"]>.16 or wall["grade"] is None or abs(wall["offset"])>1.50):
            return []
        if n:
            if not hip or hip["after_m"]>.33 or hip["axis"]!=1:
                return []
        elif q["median_error_m"]>.43 or q["ridge_axis"]!=0:
            return []
        trial.update(height_source="stereo",roof_profile_source="aligned_group",
                     stories=2 if q["height_m"]>=4.72 and not n else 1,
                     has_eave_overhang=True,has_parapet=False,archetype="gable_slate_tile")
        info=dict(building=old["id"],previous=old["footprint_xz"],corners=trial["footprint_xz"],
                  direction=round(float(np.degrees(np.arctan2(*axes[0,::-1]))),3),
                  axes=params["summary"],axis=0 if not n else 1,
                  wall=wall,fit=q,roof_cells=q["cells"],pairs=source)
        proposed.append((old,trial,info))
    return proposed



def recover(buildings,links,cloud,obstacles,limits):
    from stereo_envelope import unreviewed
    initial=[b for b in buildings if b.get("height_source")=="depth" and b["id"] not in links
             and not any(b.get(k)for k in ("measured","protected","roof_observation"))
             and b.get("ridge_rise",0.)>.05 and unreviewed(b,links)]
    if len(initial)<3 or "pairs" not in cloud:
        return []
    index=cKDTree(cloud["xyz"][:,::2])
    result=[]
    while initial:
        group=[initial.pop(0)]
        for b in group:
            base=Polygon(b["footprint_xz"])
            for c in initial[:]:
                if Polygon(c["footprint_xz"]).distance(base)<2.0:
                    group.append(c)
                    initial.remove(c)
        if not 3<=len(group)<=6:
            continue
        protected=[Polygon(b["footprint_xz"]).buffer(.235) for b in buildings if b not in group]
        proposal=propose_group(group,cloud["xyz"],cloud["pairs"],index,[*obstacles,*protected],limits)
        for old,trial,info in proposal:
            old.update(trial)
            old["aligned_group"]=True
            result.append(info)
    return result


def verify(spec):
    """Check the links to measured walls and the exported eave geometry, not the original guess."""
    fits=spec["layout_fit"]
    count=0
    pairs=spec["metric_capture"]["stereo"]["pairs"]
    groups={r["building"]:r for r in fits.get("aligned_rows",[])}
    for b in spec["buildings"]:
        if not b.get("aligned_group"):continue
        key=b["id"]
        row=groups.pop(key,None)
        if not row:raise ValueError("Missing evidence for a realigned row")
        if row.get("end_recovery") or b.get("terminal_cap") or b.get("terminal_gable"):
            from clipped_ends import verify as verify_clipped_end
            verify_clipped_end(b, row, pairs, spec["calibration"]["bev_bounds_xz"])
        evidence=row["pairs"]
        votes={q["pair_index"]for q in evidence}
        planes=fits["stereo_envelope"][key]
        if (min(votes,default=-1)<0 or max(votes,default=-1)>=len(pairs) or
                len(votes)<2 or len(votes)!=len(evidence) or
                any(not 65<=v["samples"]<=pairs[v["pair_index"]]["kept"] for v in evidence) or
                row["roof_cells"]<34 or len(row["axes"])<3 or row["wall"]["cells"]<40 or
                not all(p[1]>=.72 and p[2]>=80 for p in row["axes"]) or
                any(abs(np.angle(np.exp(4j*np.radians(p[0]-row["direction"]))))>np.radians(24.1)
                    for p in row["axes"]) or
                not np.allclose(b.get("roof_xz",b["footprint_xz"]),row["corners"],atol=.002) or
                ("0" if row["axis"]==0 else "2") not in planes["planes"] or
                b["height_source"]!="stereo"):
            raise ValueError("Unsupported change to an unlabelled roof group")
        count+=1
    if groups:raise ValueError("Removed a measured roof group")
    return count
