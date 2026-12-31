"""Multi-view roof pigment, course spacing and rows of small raised fittings.

The data consist of robust statistics and metric detections. Neither source
patches nor their exposure or shadows are emitted as texture maps.
"""
from __future__ import annotations

import cv2
import numpy as np
from projection import project, roof_planes

PPM=40


def metric_chart(b,side,ppm=PPM):
    """Rectify a pitch in metres. y runs down the plane from the ridge."""
    face=roof_planes(b)[side]
    o=face[2]
    u=face[3]-o
    length=np.linalg.norm(u)
    u=u/length
    v=face[1]-o
    v-=u*(u@v)
    depth=np.linalg.norm(v)
    v=v/depth
    n=np.cross(u,v)
    if n[1]<0:
        n=-n
    x0=(face[1]-o)@u
    x1=(face[0]-o)@u
    xx,yy=np.meshgrid(np.arange(int(ppm*length))/ppm,np.arange(int(ppm*depth))/ppm)
    inside=(xx>x0*(1.-yy/depth)+.15)&(xx<length+(x1-length)*(1.-yy/depth)-.15)
    xyz=o+u*xx[...,None]+v*(depth-yy[...,None])
    return xyz,inside,n


def hip_chart(b,index,ppm=PPM):
    """Rectify a sloping triangular end in its own metric frame."""
    tri=roof_planes(b)[index]
    if len(tri)!=3:
        return
    tip=int(np.argmax(tri[:,1]))
    ridge=tri[tip]
    start,end=tri[(tip+1)%3],tri[(tip+2)%3]
    if abs(start[1]-end[1])>.10:
        return
    u=end-start
    width=np.linalg.norm(u)
    if width<5.5:
        return
    u=u/width
    x=(ridge-start)@u
    vec=ridge-start-x*u
    rise=np.linalg.norm(vec)
    if not (5.5<width<48. and 3.75<rise<21. and .20*width<x<.80*width):
        return
    v=vec/rise
    normal=np.cross(u,v)
    if normal[1]<0:normal=-normal
    xx,yy=np.meshgrid(np.arange(int(ppm*width))/ppm,np.arange(int(ppm*rise))/ppm)
    taper=1.-yy/rise
    inside=(xx>taper*x+.17)&(xx<width+(x-width)*taper-.17)&(yy<rise-.13)
    xyz=start+xx[...,None]*u+v*(rise-yy[...,None])
    return xyz,inside,normal


def rectified(chart,camera,rgb,ranges):
    xyz,inside,n=chart
    eye=-np.array(camera["r_cw"]).T@np.array(camera["t_cw"])
    delta=eye-xyz[xyz.shape[0]//2,xyz.shape[1]//2]
    front=float(delta@n/np.linalg.norm(delta))
    if front<.32 or camera.get("holdout") or camera.get("provenance","photo")!="photo":
        return None
    uv,z=project(xyz,camera)
    mask=inside&(z>1.)&(uv>=2).all(axis=2)&(uv<np.array(rgb.shape[1::-1])-2).all(axis=2)
    if mask.mean()<.12:
        return None
    uv=uv.astype(np.float32)
    depth=cv2.remap(ranges,uv,None,cv2.INTER_NEAREST)
    near=mask&(depth>0)&(np.abs(depth-z)*front<.47)
    if near.mean()<.10:
        return None
    pixels=cv2.remap(rgb,uv,None,cv2.INTER_LINEAR)
    ratio=float(np.linalg.norm(np.median(np.diff(uv,axis=0)[near[:-1]],axis=0)))*PPM
    gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY).astype(np.float32)
    return dict(camera=camera['cam_key'],eye=eye,gray=gray,color=pixels,near=near,uv=uv,
                quality=ratio,facing=front)


def courses(p):
    """Estimate the strongest repeating cross-slope spacing on unobstructed strips."""
    im=p["gray"]
    if p["quality"]<12.:
        return None
    # Robust vertical edge profiles. Cross-check with independent patches.
    gh=cv2.Sobel(im,cv2.CV_32F,0,1,ksize=3)/8.
    rows=[]
    size=80
    nfft=256
    hz=np.fft.rfftfreq(nfft,d=1./PPM)
    tested=(hz>3.8)&(hz<9.2)
    for i in range(9,len(im)-size,66):
        for j in range(12,im.shape[1]-size,70):
            sl=np.s_[i:i+size,j:j+size]
            if p["near"][sl].mean()<.71 or np.mean(im[sl]<28.)>.10:
                continue
            part=gh[sl]
            if np.std(part)<1.1 or np.std(part)>16.:
                continue
            sd=np.median(abs(part))
            clip=np.clip(part,-max(sd*3.,3.),max(sd*3.,3.))
            spec=abs(np.fft.rfft(clip*np.hanning(size)[:,None],n=nfft,axis=0))**2
            score=np.mean(spec,axis=1)
            rows.append(score/np.maximum(np.median(score[tested]),1.e-6))
    if len(rows)<3:
        return None
    power=np.array(rows)
    # Normalize for the optical rolloff of the camera.
    curve=np.median(power,axis=0)
    cutoff=np.mean([np.roll(curve,d)for d in (-7,-6,-5,5,6,7)],axis=0)
    ratio=curve/np.maximum(cutoff,.04)
    peak=int((ratio*tested).argmax())
    fraction=float(np.mean(power[:,peak]>np.mean(power[:,[peak-6,peak+6]],axis=1)*1.35))
    return dict(step=round(1./float(hz[peak]),4),strength=round(float(ratio[peak]),3),
                votes=round(fraction,3),blocks=len(rows))


def ridge_row(p):
    """Look for a run of similar small bodies with a dark neck and lighter lower cap."""
    im=p["gray"]
    h,w=im.shape
    if w<PPM*7 or h<PPM*2.5 or p["quality"]<9.:
        return None
    # Short vertical return in the centre, but not on either side.
    low=cv2.blur(im,(9,5))
    upper=np.roll(low,4,axis=0)
    lower=np.roll(low,-4,axis=0)
    sides=np.minimum(np.roll(upper,11,axis=1),np.roll(upper,-11,axis=1))
    flank=np.maximum(np.roll(lower,11,axis=1),np.roll(lower,-11,axis=1))
    dark=sides-upper
    bright=lower-flank
    match=np.minimum(lower-upper,.93*(np.maximum(dark,bright)+.22*np.minimum(dark,bright)))
    stable=(cv2.blur(p['near'].astype(np.float32),(23,21))>.36)
    match[~stable|(lower<77.)|(dark<-20.)|(bright<-40.)]=0.
    match[:6,:]=0.
    match[int(.62*h):,:]=0.
    match[:,:16]=0.
    match[:,-16:]=0.
    # Only include actual local maxima. Never fill gaps by periodic repetition.
    maxima=(cv2.dilate(match,np.ones((13,23),np.uint8))==match)&(match>=19.)
    y,x=np.nonzero(maxima)
    if len(x)<5:
        return None
    a=match[y,x]
    align=(abs(y[:,None]-y[None,:])<=6)
    k=int(np.argmax(align@np.minimum(a,60.)))
    near=align[k]
    if near.sum()<5:
        return None
    xx=x[near]
    yy=y[near]
    scores=a[near]
    order=xx.argsort()
    xx,yy,scores=xx[order],yy[order],scores[order]
    return dict(x=xx,y=yy,scores=scores)


def band_candidates(row):
    x,y,scores=row["x"],row["y"],row["scores"]
    # Suppress one fitting's two flanks, and isolated irregular shadows.
    choice=[]
    for i in np.argsort(-scores):
        if any(abs(int(x[i])-u)<.47*PPM for u,_ in choice):
            continue
        choice.append((int(x[i]),int(y[i])))
    choice.sort()
    if len(choice)<7 or choice[-1][0]-choice[0][0]<5.3*PPM:
        return []
    steps=np.diff([u for u,_ in choice])/PPM
    if not (.74<np.median(steps)<2.05 and np.mean((steps>.54)&(steps<2.3))>=.74
            and np.median(np.abs(steps-np.median(steps)))<.31):
        return []
    return choice


def match_rows(b,side,records):
    """Each fitting needs three independent images. Never infer a missing member."""
    import itertools
    good=[r for r in records if r["row"]]
    if len(good)<3 or b.get("ridge_axis") not in (0,1):
        return None
    edge=b["ridge_axis"]+2*side
    roof=roof_planes(b)[side]
    origin=roof[2]
    axis=roof[3]-origin
    axis/=np.linalg.norm(axis)
    riser=roof[1]-origin
    riser-=axis*(axis@riser)
    depth=float(np.linalg.norm(riser))
    start,stop=(roof[:2]-origin)@axis
    start,stop=sorted((start,stop))
    fits=[]
    for r in good:
        for x,y in r["row"]:
            near=[]
            for o in good:
                candidates=[(u,v)for u,v in o["row"] if abs(u-x)<=6 and abs(v-y)<=9]
                if len(candidates)==1:
                    near.append((o,*candidates[0]))
            if len(near)<3:
                continue
            gap=max(np.linalg.norm(i[0]["eye"]-j[0]["eye"]) for i,j in itertools.combinations(near,2))
            if gap<1.25:
                continue
            a,c=np.median([(u,v) for _,u,v in near],axis=0)/PPM
            if (not .28<=c<.60*depth or not (start*(1-c/depth)+.33<a<
                    stop+(np.linalg.norm(roof[3]-origin)-stop)*c/depth-.33) or
                    any(q["kind"]=="roof_service" and c*float(np.linalg.norm(riser[::2]))/depth<
                        q["depth"]*.5+.36 for q in b.get("stereo_structures",())) or
                    any(q["kind"]=="cross_gable" and q["edge"]==edge and
                        abs(q["x"]-a)<q["width"]*.55 and
                        q["depth"]+.35>=(depth-c)*np.linalg.norm(riser[::2])/depth
                        for q in b.get("stereo_structures",()))):
                continue
            fits.append(dict(x=round(float(a),3),drop=round(float(c),3),gap_m=round(float(gap),3),
                witnesses=[dict(camera=o["camera"],grid_px=[u,v])for o,u,v in near]))
    keep=[]
    for q in sorted(fits,key=lambda f:(-len(f["witnesses"]),-f["gap_m"],f["x"])):
        if all(abs(q['x']-k['x'])>.48 for k in keep):
            keep.append(q)
    if len(keep)<7 or np.std([q["drop"]for q in keep])>.115:
        return None
    return dict(kind="ridge_fittings",edge=edge,fittings=sorted(keep,key=lambda f:f["x"]),
                support="three_view_roof_alignment",inferred=["cap_shape","neck_height","metal_finish"])


def profile(p):
    """Collect only supported surface statistics and positions."""
    ok=p["near"]&(p["gray"]>33.)&(p["gray"]<221.)
    if ok.sum()<200:
        return None
    xy=np.rint(p["uv"][ok]).astype(int)
    if len(np.unique(xy[:,0]*65536+xy[:,1]))<230:
        return None
    colors=p["color"][ok]
    observed=np.median(colors,axis=0)
    spread=np.median(abs(np.mean(colors,axis=1)-observed.mean()))
    if spread>32.:
        return None
    row=ridge_row(p)
    return dict(camera=p["camera"],eye=p["eye"],course=courses(p),
                row=band_candidates(row) if row is not None else [],
                coverage=round(float(ok.mean()),4),rgb=observed.tolist(),
                quality=round(float(p["quality"]),3))


def estimate(b,sides):
    """Look for agreement in measured spacing, independently of view scale."""
    from itertools import combinations
    fittings=[]
    for i,rows in enumerate(sides[:2]):
        detected=match_rows(b,i,rows)
        if detected:
            fittings.append(detected)
    votes={}
    for i,rows in enumerate(sides):
        for r in rows:
            t=r["course"]
            if (not t or t["strength"]<2.1 or t["votes"]<.69 or
                    not .108<=t["step"]<=.22 or r["coverage"]<.19):
                continue
            if r["camera"] not in votes or votes[r["camera"]][1]["course"]["strength"]<t["strength"]:
                votes[r["camera"]]=(i,r)
    if len(votes)<2:
        return None
    pitch=np.median([r["course"]["step"] for i,r in votes.values()])
    valid=[(i,r) for i,r in votes.values() if abs(r["course"]["step"]-pitch)<=.071*pitch]
    if len(valid)<max(2,len(votes)*.64):
        return None
    separation=max(np.linalg.norm(p["eye"]-q["eye"]) for (_,p),(_,q) in combinations(valid,2))
    if separation<1.25 or sum(r["course"]["blocks"]for _,r in valid)<10:
        return None
    mean_step=float(np.median([r["course"]["step"]for _,r in valid]))
    # Only lit, mutually consistent observations determine the base pigment.
    # With shade only, keep the original diffuse family and use the spacing alone.
    base=None
    pigments=[]
    for i,rows in enumerate(sides):
        chosen=[r for r in rows if r["coverage"]>.28 and r["quality"]>=12. and
                102.<np.mean(r["rgb"])<190. and np.ptp(r["rgb"])<25.]
        if len(chosen)<2:
            continue
        med=np.median([q["rgb"]for q in chosen],axis=0)
        used=[q for q in chosen if np.max(abs(q["rgb"]-med))<14.]
        if len(used)<2 or max(np.linalg.norm(p["eye"]-q["eye"])for p,q in combinations(used,2))<.65:
            continue
        tone=np.median([r["rgb"] for r in used],axis=0)
        if base is None or np.mean(base)<tone.mean():
            base=tone.tolist()
            pigments=[dict(camera=q["camera"],side=i,median_rgb=q["rgb"],fraction=q["coverage"])for q in used]
    return dict(method="layered_roof",pitch_m=round(mean_step,4),gap_m=round(float(separation),3),
                courses=[dict(side=i,camera=r["camera"],**r["course"]) for i,r in valid],
                pigment_views=pigments,median_rgb=base,rows=fittings,
                assumed=["shingle_shape","granularity","relief","roughness","stagger"])


class PitchSurvey:
    """Use only the registered RGB/depth stream already used by wall measurements."""
    def __init__(self,buildings,survey,*,include_hips=False):
        self.items=[]
        locked={r["id"] for r in survey.get("roofs",()) if "roof_swatch" in r}
        for b in buildings:
            if (b["ridge_rise"]<.50 or len(b["footprint_xz"])!=4 or b.get("roof_swatch")!="slate_roof"
                    or b.get("roof_observation") in locked or b.get("roof_color_source")=="reviewed"):
                continue
            planes=roof_planes(b)
            if len(planes)<2:
                continue
            size=np.linalg.norm(planes[0][2]-planes[0][3])
            if not (4.1<size<52. and 2.3<np.linalg.norm(planes[0][2]-planes[0][1])<24.):
                continue
            charts=[metric_chart(b,i)for i in (0,1)]
            if include_hips:
                charts.extend(hip_chart(b,i)for i in range(2,len(planes)))
            self.items.append((b,charts,[[] for chart in charts]))

    def visit(self,cam,rgb,depth):
        for _,charts,rows in self.items:
            for side,chart in enumerate(charts):
                if chart is None:
                    continue
                p=rectified(chart,cam,rgb,depth)
                if p is not None:
                    q=profile(p)
                    if q:
                        rows[side].append(q)

    def finish(self):
        result={}
        for b,_,rows in self.items:
            fit=estimate(b,rows[:2])
            # The end is a separate measurement. Do not let its small
            # projected area displace a confirmed fit on the main slopes.
            if not fit and len(rows)>2:
                fit=estimate(b,rows)
                if fit:
                    fit["hip_sources"]=sorted({r["side"] for r in fit["courses"] if r["side"]>=2})
                    if not fit["hip_sources"]:
                        continue
            if fit:
                result[b["id"]]=fit
        return result
