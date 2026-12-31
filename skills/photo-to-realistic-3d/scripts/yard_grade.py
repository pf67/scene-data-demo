"""Local yard grade at measured low terraces. The transition back to flat site is inferred."""
from __future__ import annotations

from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point

from stereo_envelope import frame
from wing_extension import votes


def yard(b,f,points,pairs,obstacles):
    """Fit a robust slope on the visible apron. Never sample the deck or the wall."""
    a,u,n,length=frame(b,f["edge"])
    x,d=((points[:,::2]-a)@np.stack((u,n)).T).T
    y=points[:,1]
    grade=f["grade"]
    run=f['stair_side']*f["run"]
    toe=f["x"]+f["stair_side"]*.5*f["width"]+run
    depth=f["depth"]
    lo=min(f["x"]-.5*f["width"],toe)
    hi=max(f["x"]+.5*f["width"],toe)
    outside=(x<lo-.18)|(x>hi+.18)|(d>depth+.23)
    near=outside&(x>-.5)&(x<length+.5)&(d>.4)&(d<depth+3.4)&(abs(y-grade)<.42)
    ids=np.flatnonzero(near)
    if len(ids)<100:
        return None
    grid=np.floor(np.column_stack((x[ids],d[ids]))/.56).astype(int)
    _,group,count=np.unique(grid,axis=0,return_inverse=True,return_counts=True)
    cells=[]
    indexes=[]
    for k in np.flatnonzero(count>=6):
        hits=ids[group.ravel()==k]
        if len(np.unique(pairs[hits]))<2 or np.ptp(np.percentile(y[hits],[15,85]))>.29:
            continue
        cells.append((np.median(x[hits]),np.median(d[hits]),np.median(y[hits])))
        indexes.append(hits)
    if len(cells)<12:
        return None
    X,D,Y=np.array(cells).T
    xy=np.column_stack([np.ones(len(cells)),X-toe,D-(depth-.6)])
    mask=np.ones(len(cells),bool)
    for _ in range(3):
        if mask.sum()<10 or np.ptp(X[mask])<2. or np.ptp(D[mask])<.95:
            return None
        coeff=np.linalg.lstsq(xy[mask],Y[mask],rcond=None)[0]
        residual=abs(xy@coeff-Y)
        mask=residual<.125
    if (abs(coeff[0]-grade)>.14 or np.linalg.norm(coeff[1:])>.18 or mask.sum()<10
            or mask.mean()<.62):
        return None
    support=votes(pairs,np.concatenate([idx for idx,ok in zip(indexes,mask) if ok]),12)
    if len(support)<2:
        return None
    # Keep the stair toe level. Taper to zero behind the wall, by nearby
    # foreground objects, and at a closed perimeter outside the measured area.
    heights=[]
    from shapely.ops import unary_union
    occupied=unary_union(obstacles)
    def exposure(offset):
        t=min(1.,max(0.,offset))
        return t*t*(3.-2.*t)
    grid_x=np.linspace(-2.,length+2.,max(14,round((length+4.)/.50)+1))
    grid_d=np.linspace(-1.6,depth+5.2,19)
    for i,j in product(range(len(grid_x)),range(len(grid_d))):
        xx,dd=grid_x[i],grid_d[j]
        pos=a+xx*u+dd*n
        dist=occupied.distance(Point(pos)) if not occupied.is_empty else 5.
        blend=min((xx+2.)/2.9,(length+2.-xx)/2.,(dd+1.6)/1.8,(depth+5.2-dd)/3.45,
                  (dist-.06)/1.1)
        weight=exposure(blend)
        if i in (0,len(grid_x)-1) or j in (0,len(grid_d)-1):
            weight=0.
        if lo-.43<=xx<=hi and .18<=dd<=depth+.32 and dist>.10:
            weight=1.
        h=grade+coeff[1]*(xx-toe)+coeff[2]*(dd-depth+.60)
        if abs(xx-toe)<.68 and depth-1.5<=dd<=depth+.38:
            h=grade
        elevation=-.02+weight*max(0.,min(f["top"]-.24,h)+.02)
        heights.append([round(float(pos[0]),5),round(float(elevation),4),round(float(pos[1]),5)])
    return dict(method="local_apron",evidence=support,cells=int(mask.sum()),
                candidates=len(cells),slope=coeff[1:].round(5).tolist(),
                toe_difference_m=round(float(coeff[0]-grade),4),
                median_residual_m=round(float(np.median(residual[mask])),4),points=heights,
                transition="inferred_border",shape=[len(grid_x),len(grid_d)])


def verify(b,f,pairs,ground,*,buildings=()):
    patch=f["yard"]
    points=np.array(patch["points"])
    rows,cols=patch["shape"]
    votes_=patch["evidence"]
    if (not 10<=patch["cells"]<=patch["candidates"] or abs(patch["toe_difference_m"])>.14 or
            np.linalg.norm(patch["slope"])>.181 or not 0.<=patch["median_residual_m"]<=.125 or
            rows*cols!=len(points) or not np.isfinite(points).all() or
            len({q["pair_index"]for q in votes_})<2 or
            any(not 0<=q["pair_index"]<len(pairs) or not 12<=q["samples"]<=pairs[q["pair_index"]]["kept"]
                for q in votes_)):
        raise ValueError("Unsupported terrain under the stairs")
    grid=points[:,1].reshape(rows,cols)
    if not np.allclose(grid[[0,-1]],-.02) or not np.allclose(grid[:,[0,-1]],-.02):
        raise ValueError("Open yard boundary")
    from site_grades import joined_yard
    actual=np.asarray(joined_yard(patch,buildings)["points"]) if buildings else points
    if cKDTree(ground.reshape(-1,3)).query(actual)[0].max()>.002:
        raise ValueError("Missing graded vertices in the exported ground")
    a,u,n,_=frame(b,f["edge"])
    lo=f["x"]+f["stair_side"]*(.5*f["width"]+f["run"])
    end=a+lo*u+(f["depth"]-.6)*n
    distance,index=cKDTree(points[:,::2]).query(end)
    if distance>.5 or max(abs(points[index,1]-f["grade"]),abs(actual[index,1]-f["grade"]))>.052:
        raise ValueError("Stair ends above or below reconstructed grade")
