"""Measured below-grade courtyards and empty light-lined basins in calibrated sites.

Candidate depressions originate in fit-only stereo. Silhouettes are voted at
the estimated rim height, never painted onto the ground or used as depth.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,Point
from shapely import contains_xy

from projection import project
from stereo_structures import support


def pale(rgb):
    r,g,b = np.asarray(rgb,np.float32).transpose(2,0,1)
    cool = (b>103.) & (b-r>17) & (g-r>4) & (b-g>4)
    light = (r>148.) & (g>143.) & (b>151.) & (b>r-5.) & (g>r-10.)
    return cool | light


def seeds(xyz,rgb):
    """Suppress shadows and roofs by requiring a cool cluster below the site datum."""
    keep=(xyz[:,1]<-.42)&(xyz[:,1]>-3.8)&pale(rgb[:,None,:])[:,0]
    if keep.sum()<300:
        return []
    pts=xyz[keep,::2]
    low=pts.min(0)
    bins=np.floor((pts-low)*2.).astype(int)
    w,h=bins.max(0)+3
    if w*h>12_000_000:
        return []
    grid=np.zeros((h,w),np.uint16)
    np.add.at(grid,(bins[:,1]+1,bins[:,0]+1),1)
    active=(grid>=2).astype(np.uint8)
    closed=cv2.morphologyEx(active,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,labels,properties,_=cv2.connectedComponentsWithStats(closed)
    found=[]
    for i,(x,y,dx,dy,area) in enumerate(properties[1:],1):
        size=max(dx,dy)*.5
        if not (7.5<size<45. and min(dx,dy)>=8 and area>=80):
            continue
        points=pts[labels[bins[:,1]+1,bins[:,0]+1]==i]
        if len(points)<300:
            continue
        center=low+np.array([x+dx*.5-1,y+dy*.5-1])*.5
        found.append((len(points),center,float(size)))
    return sorted(found,key=lambda t:-t[0])[:6]


def boundary(center,size,level,views,read_image):
    """All candidates require a closed footprint and multiple photos covering its rim."""
    step=.125
    radius=min(35.,size*.84+3.)
    offsets=np.arange(-radius,radius+step,step)
    x,z=np.meshgrid(offsets+center[0],offsets+center[1])
    xyz=np.stack([x,np.full_like(x,level),z],axis=-1)
    ballots=[]
    for i,c in views:
        uv,depth=project(xyz,c)
        valid=((uv>3)&(uv<[c["width"]-3,c["height"]-3])).all(axis=2)&(depth>1.)
        if valid.sum()<.05*valid.size:
            continue
        color=cv2.remap(read_image(i),uv.astype(np.float32),None,cv2.INTER_LINEAR)
        vote=pale(color)&valid
        if vote.sum()<.015*vote.size:
            continue
        ballots.append((c["cam_key"],vote))
    if len(ballots)<2:
        return None
    weight=np.sum([v for k,v in ballots],axis=0)
    seed=weight>=2
    # Bridge small occlusions only. A single strongly lit fragment cannot add a new lobe.
    mask=cv2.morphologyEx(seed.astype(np.uint8),cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    labels=cv2.connectedComponentsWithStats(mask)
    for i in np.argsort(labels[2][1:,4])[::-1]+1:
        active=binary_fill_holes(labels[1]==i)
        raw_area=active.sum()*step**2
        if not 35.<raw_area<850. or (active&seed).sum()<.51*active.sum():
            continue
        contour=max(cv2.findContours(active.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],
                    key=cv2.contourArea)[:,0,:]
        if contour.min()<4 or contour.max()>len(offsets)-5:
            continue
        pts=gaussian_filter1d(contour.astype(float),4.,axis=0,mode="wrap")
        poly=Polygon(pts*step+center+offsets[0]).simplify(.084)
        if (not poly.is_valid or poly.area<.55*poly.convex_hull.area or
                not poly.buffer(1.).covers(Point(center)) or len(poly.exterior.coords)>128):
            continue
        votes={key:int((valid&active).sum()) for key,valid in ballots if (valid&active).sum()>.14*active.sum()}
        if len(votes)<2:
            continue
        return poly,votes,round(float((seed&active).sum()/active.sum()),4)
    return None


def measure(cloud,cameras,survey,read_image,barriers):
    if not cloud or "pairs" not in cloud:
        return []
    xyz=cloud["xyz"]
    views=[(i,c) for i,c in enumerate(cameras) if not c.get("holdout") and
           (not i or (survey["views"][i-1]["role"]=="fit" and
            survey["views"][i-1]["provenance"]=="photo" and c.get("provenance")=="photo"))]
    found=[]
    candidates=seeds(xyz,cloud["rgb"])
    if not candidates:
        return []
    tree=cKDTree(xyz[:,::2])
    for _,center,size in candidates:
        ids=np.array(tree.query_ball_point(center,size+7.),int)
        p=xyz[ids]
        distance=np.linalg.norm(p[:,::2]-center,axis=1)
        rim=p[(distance>size*.47)&(distance<size*.78)&(abs(p[:,1])<.70),1]
        if len(rim)<150:
            continue
        level=float(np.median(rim))
        match=boundary(center,size,level,views,read_image)
        if match is None:
            continue
        poly,votes,common=match
        if any(poly.distance(other)<.39 for other in barriers):
            continue
        inside=contains_xy(poly.buffer(-.27),p[:,0],p[:,2])
        lower=inside&(p[:,1]<level-.47)&(p[:,1]>level-3.6)
        if lower.sum()<max(400,.36*inside.sum()):
            continue
        support_pairs=support(cloud["pairs"][ids],lower,65)
        if len(support_pairs)<2:
            continue
        pavement=contains_xy(poly.buffer(2.05),p[:,0],p[:,2])&~contains_xy(poly.buffer(.3),p[:,0],p[:,2])
        surrounding=p[pavement&(np.abs(p[:,1]-level)<.75),1]
        if len(surrounding)<140:
            continue
        floor=np.percentile(p[lower,1],[14,50,86])
        depth=float(np.median(surrounding)-floor[1])
        if not .62<depth<3.55 or floor[2]-floor[0]>1.31:
            continue
        inner=poly.buffer(-.17,join_style=2)
        outer=poly.buffer(.24,join_style=2)
        if (inner.geom_type!="Polygon" or len(inner.exterior.coords)!=len(poly.exterior.coords)
                or len(outer.exterior.coords)!=len(poly.exterior.coords)):
            continue
        contour=np.asarray(poly.exterior.coords[:-1]).round(4)
        # Contract toward the inside using the nearest offset corner. The
        # construction rejects any ring which would reverse or fold.
        def align(polygon):
            v=np.asarray(polygon.exterior.coords[:-1])
            _,idx=cKDTree(v).query(contour)
            return v[idx].round(4)
        a,b=align(inner),align(outer)
        if any(len(np.unique(v,axis=0))!=len(contour) or not Polygon(v).is_valid for v in (a,b)):
            continue
        record=dict(rim=contour.tolist(),floor_xz=a.tolist(),outer_xz=b.tolist(),depth_m=round(depth,3),
                    observed_grade=round(float(np.median(surrounding)),3),area_m2=round(poly.area,3),
                    photos=votes,overlap=common,evidence=support_pairs,floor_quantiles=floor.round(3).tolist(),
                    finish="pale_lining",water_state="unknown")
        found.append(record)
        barriers=[*barriers,outer]
    return found
