"""Measure openings on calibrated walls using only real, stereo-supported fit frames.

A patch is a temporary measuring instrument. It is never exported as a texture.
Its rows run upwards, in the same order as the local metric wall coordinates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from projection import project, region_mask
from stereo_envelope import frame

PPM = 24
PAD = 12


@dataclass
class Patch:
    camera: str
    eye: np.ndarray
    facing: float
    quality: float
    gray: np.ndarray
    color: np.ndarray
    valid: np.ndarray
    near: np.ndarray
    blocked: np.ndarray
    uv: np.ndarray
    hints: dict
    behind: np.ndarray | None = None


def pixels(building,edge,plane):
    """Metric grid on a fitted vertical plane. Restrict large outliers to bounded memory."""
    a,u,n,length = frame(building,edge)
    h = building["height_m"]
    if not (2.5<=length<=75. and 2.2<=h<=25.):
        return None
    x = (np.arange(round(length*PPM)+2*PAD+1)-PAD)/PPM
    y = (np.arange(round(h*PPM)+2*PAD+1)-PAD)/PPM
    d = plane["offset"]+plane["slope"]*(x-length*.5)
    xz = a+x[:,None]*u+d[:,None]*n
    xyz = np.empty((len(y),len(x),3),np.float32)
    xyz[:,:,::2] = xz[None,:,:]
    xyz[:,:,1] = y[:,None]
    return xyz


def rectify(xyz,normal,cam,image,depth,exclude,hints):
    if cam.get("holdout") or cam.get("provenance","photo")!="photo" or depth is None:
        return None
    eye = -np.asarray(cam["r_cw"]).T@cam["t_cw"]
    center = xyz[len(xyz)//2,xyz.shape[1]//2]
    ray = eye-center
    facing = float((ray[::2]@normal)/max(1.,np.linalg.norm(ray)))
    if facing < .295:
        return None
    corners,z = project(xyz[::len(xyz)-1,::xyz.shape[1]-1,:],cam)
    size = np.array([cam["width"],cam["height"]])
    if z.min()<1. or (corners.max((0,1))<1).any() or (corners.min((0,1))>=size).any():
        return None
    density = min(cam["fx"],cam["fy"])/np.max(z)*facing
    if density < 4.:
        return None
    uv,z = project(xyz,cam)
    uv = uv.astype(np.float32)
    def warp(field, mode=cv2.INTER_NEAREST):
        return cv2.remap(field,uv,None,mode)
    d = warp(depth)
    in_frame = ((uv>1)&(uv<size-2)).all(axis=2)
    tolerance = np.clip(.011*z+.17,.45,1.05)
    close = (d>0)&(np.abs(d-z)<tolerance)
    blocked = ((d>0)&(d<z-tolerance)) | ~in_frame
    if exclude is not None:
        blocked |= warp(exclude)>0
    valid = close&~blocked
    if valid.sum()<PPM**2*.58:
        return None
    rgb = warp(image,cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    # Distance behind the fitted facade normal, not the oblique viewing range.
    separation = np.abs((xyz[:,:,::2]-eye[::2])@normal)
    behind = ((d-z)*separation/np.maximum(z,.01)).astype(np.float32)
    return Patch(cam["cam_key"],eye,facing,float(density),gray,rgb,valid,close,blocked,uv,
                 {name:warp(m)>0 for name,m in hints.items()},behind)


def observations(buildings, measures, cameras, survey, depth_maps, read_image):
    """Process one camera at a time. A holdout is never even passed to the image loader."""
    patches,grids = {},{}
    for b in buildings:
        for idx,plane in measures.get(b["id"],{}).get("planes",{}).items():
            edge = int(idx)
            w = b["walls"][edge]
            if (w["role"]=="party_wall" or w.get("opening_evidence")=="reviewed" or
                    plane["support"]<.21 or plane["cells"]<17 or plane["grade"] is None):
                continue
            grid = pixels(b,edge,plane)
            if grid is not None:
                grids[b["id"],edge] = (grid,frame(b,edge)[2])
    if not grids:
        return {}
    for i,(camera,view) in enumerate(zip(cameras,[survey,*survey["views"]],strict=True)):
        key = camera["cam_key"]
        if i and (camera.get("holdout") or view["role"]!="fit" or
                  view["provenance"]!="photo" or camera.get("provenance")!="photo"):
            continue
        if key not in depth_maps:
            continue
        depth = depth_maps[key]
        if depth is None:
            continue
        image = read_image(i)
        if image is None or image.shape[:2]!=depth.shape or list(image.shape[:2][::-1])!=view["size"]:
            raise ValueError("Stereo frame and depth have different dimensions")
        mask = region_mask(view.get("regions",[]),view["size"],{"tree","car","exclude","sign","pole"})
        if view.get("roofs"):
            mask |= region_mask([{**r,"kind":"roof"} for r in view["roofs"]],view["size"],{"roof"})
        hints = {kind:region_mask(view.get("regions",[]),view["size"],{kind})
                 for kind in ("window","door","shutter") if any(
                 o["kind"]==kind for o in view.get("regions",[]))}
        for label,(xyz,n) in grids.items():
            patch = rectify(xyz,n,camera,image,depth,mask,hints)
            if patch is not None:
                patches.setdefault(label,[]).append(patch)
    return patches


def box_m(rect):
    x0,y0,x1,y1=rect
    return ((x0+x1-2*PAD)*.5/PPM,(y0-PAD)/PPM,(x1-x0)/PPM,(y1-y0)/PPM)


def components(patch):
    """Closed ranges at several exposures. Small gaps may be mullions within one window."""
    image = cv2.GaussianBlur(patch.gray,(3,3),.86)
    seen = set()
    for step in range(16,246,12):
        for flag in (cv2.THRESH_BINARY_INV,cv2.THRESH_BINARY):
            mask=cv2.threshold(image,step,255,flag)[1]
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            for kernel in ((3,3),(5,8)):
                smooth = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones(kernel,np.uint8))
                for contour in cv2.findContours(smooth,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    x,y,w,h=cv2.boundingRect(contour)
                    if not (11<=w<=154 and 14<=h<=83 and 4<=x and 4<=y
                            and x+w<image.shape[1]-4 and y+h<image.shape[0]-4):
                        continue
                    if cv2.contourArea(contour)<.67*w*h:
                        continue
                    rect = (x,y,x+w,y+h)
                    if rect not in seen:
                        seen.add(rect)
                        yield rect


def score_box(patch,rect,grade,length,height):
    """Require a physical scale, depth agreement and opposing frame edges."""
    x,y,w,h = box_m(rect)
    x0,y0,x1,y1 = rect
    relative = y-grade
    if (x-w/2 < -.045 or x+w/2 > length+.045 or y<-.12 or
            y+h>height+.04 or relative<-.31 or w/h>3.25 or h/w>3.):
        return None
    garage = (2.70<=w<=min(6.2,.78*length) and 1.68<=h<=3.05 and 1.42<=w/h<=3.05 and
              -.26<=relative<=.51)
    if not garage and not (.48<=w<=3.15 and .64<=h<=2.48):
        return None
    inside = np.s_[y0+2:y1-2,x0+2:x1-2]
    valid = patch.valid[inside]
    blocked = patch.blocked[inside]
    fraction = float(valid.mean())
    occlusion = float(blocked.mean())
    if fraction<.14 or occlusion>(.57 if garage else .27):
        return None
    ids = np.rint(patch.uv[inside][valid]).astype(np.int32)
    votes = len(np.unique(ids[:,0]+ids[:,1]*65536))
    if votes<max(14,8*w*h):
        return None
    gray = patch.gray
    core = gray[inside][~blocked]
    lum = float(np.median(core))
    spreads = float(np.percentile(core,82)-np.percentile(core,18))
    rgb = np.median(patch.color[inside][~blocked],axis=0)
    # Measure both sides of the boundary. The outer sample may be the narrow
    # bright casing rather than the field colour. Edge continuity matters more
    # than the largest contrast at a single corner.
    sides = [gray[y0+3:y1-3,x0-4:x0+5],gray[y0+3:y1-3,x1-5:x1+4][:,::-1],
             gray[y0-4:y0+5,x0+3:x1-3].T,gray[y1-5:y1+4,x0+3:x1-3][::-1].T]
    contrasts, continuity = [], []
    for side in sides:
        delta = side[:,:4].astype(np.float32)-side[:,-3:].mean(axis=1,keepdims=True)
        border = np.median(delta,axis=1)
        contrasts.append(float(np.median(border)))
        continuity.append(float((np.abs(border)>max(6.,.055*lum)).mean()))
    left,right,below,above = contrasts
    hints = {k:float(m[inside].mean()) for k,m in patch.hints.items()}
    recess = {}
    if garage:
        # A dark, apparently open bay additionally needs multiple physical
        # returns behind the front wall. Never infer a room or a door state.
        dark = lum<42 and patch.behind is not None
        if dark:
            if (spreads>33 or min(left,right)<8. or max(left,right)<28. or min(continuity[:2])<.54
                    or max(above,abs(below))<5. or w<3.):
                return None
            delta=patch.behind[inside]
            zone=(delta>.43)&(delta<2.6)&~blocked&(gray[inside]<57)
            if zone.sum()<max(68,.14*zone.size):
                return None
            distinct=len(np.unique(np.rint(patch.uv[inside][zone]),axis=0))
            if distinct<62:
                return None
            recess=dict(recess_m=round(float(np.median(delta[zone])),3),recess_pixels=distinct)
        # A neutral panel in open shade often has a strong blue cast. Compare
        # the middle channel to the red-blue axis rather than testing saturation alone.
        if not dark and (lum<58 or below>-18 or np.ptp(rgb)>115 or abs(rgb[1]-.5*(rgb[0]+rgb[2]))>19
                or spreads>max(30.,lum*.33) or (min(left,right)>-5 and max(left,right)<7) or
                sorted(continuity)[1]<.45 or continuity[2]<.62 or min(continuity[:2])<.28):
            return None
        kind = "shutter"
        score = (.4*min(1.,(left+right)/76. if dark else -below/45.)+
                 .3*max(0.,1.-spreads/45.)+.3*min(1.,w/4.))
    else:
        # A window is darker than both jambs. A narrow, tall opening near
        # grade additionally needs door proportions or a class observation.
        if (max(hints.get("window",0.),hints.get("door",0.))<.18 and min(left,right)<9
                or max(left,right)<14 or max(above,below)<8 or
                min(continuity[:2])<.50 or sorted(continuity)[1]<.48 or
                lum>210 or spreads>max(105.,lum*.85) or
                rgb[1]-.5*(rgb[0]+rgb[2])>15):
            return None
        if relative<.48 and .7<=w<=1.97 and h>=1.70 and h/w>=1.03:
            kind = "door"
        elif relative>=.24 or (relative>=.03 and w>=1.7 and h>=1.45):
            kind = "window"
        else:
            return None
        if h<.84 and w>2. or w<.62 and h>1.65:
            return None
        score = (.42*min(1.,(left+right)/80.)+.26*min(1.,max(above,below)/45.)+
                 .17*min(1.,w*h/2.)+.15*hints.get(kind,0.))
    score = .44*score+.23*np.mean(continuity)+.19*fraction+.14*patch.facing
    bbox = patch.uv[[y0,y0,y1,y1],[x0,x1,x1,x0]]
    return dict(kind=kind,box=np.round([x,y,w,h],4).tolist(), score=round(float(score),4),
                camera=patch.camera,coverage=round(fraction,4),occlusion=round(occlusion,4),
                pixels=votes,polygon=np.round(bbox.astype(float),2).tolist(),
                contrast=np.round(contrasts,1).tolist(),rgb=np.round(rgb,1).tolist(),**recess)


def agree(a,b):
    if (a["kind"]!=b["kind"] or ("recess_m" in a)!=("recess_m" in b) or
            abs(a.get("recess_m",0.)-b.get("recess_m",0.))>.42):
        return False
    x,y,w,h=a["box"]
    X,Y,W,H=b["box"]
    return (abs(x-X)<min(.49,.17+.19*min(w,W)) and abs(y-Y)<.34 and
            abs(y+h-Y-H)<.48 and min(w,W)>.65*max(w,W) and min(h,H)>.67*max(h,H))


def consensus(patches,grade,length,height):
    """Several thresholds and nearby duplicate masks on one camera still get one vote."""
    choices = []
    eyes = {p.camera:p.eye for p in patches}
    for patch in patches:
        for rect in components(patch):
            row = score_box(patch,rect,grade,length,height)
            if row is not None and row["score"]>=.50:
                choices.append(row)
    choices.sort(key=lambda q:-q["score"])
    groups = []
    seen = set()
    for seed in choices:
        votes = {seed["camera"]:seed}
        for row in choices:
            if row["camera"] not in votes and agree(seed,row):
                votes[row["camera"]] = row
        if len(votes)<2:
            continue
        rows = list(votes.values())
        keys = tuple(sorted((k,tuple(r["box"])) for k,r in votes.items()))
        if keys in seen:
            continue
        seen.add(keys)
        gap = max(np.linalg.norm(eyes[a]-eyes[b]) for a in votes for b in votes)
        if gap<.55 or max(r["coverage"] for r in rows)<.24 or min(r["occlusion"] for r in rows)>.39:
            continue
        kind = seed["kind"]
        box = np.median([r["box"] for r in rows],axis=0)
        confidence = float(np.mean([v["score"] for v in rows]))+.042*min(len(rows)-2,3)
        if confidence < .575:
            continue
        x,y,w,h=box
        if kind=="window":
            confidence+=min(.085,w*h*.022)
        item=dict(kind=kind,box=box.round(3).tolist(),confidence=round(float(confidence)/1.22,4),
                  gap_m=round(float(gap),3),witnesses=rows)
        if "recess_m" in seed:
            item["recess_m"]=round(float(np.median([r["recess_m"] for r in rows])),3)
        groups.append(item)
    keep = []
    for candidate in sorted(groups,key=lambda g:-g["confidence"]):
        if not any(agree(candidate,a) for a in keep):
            keep.append(candidate)
    return keep


def paired_panes(left,right):
    """Same sill, adjacent narrow frames and two shared photographs support one divided light."""
    if left["kind"]!="window" or right["kind"]!="window":
        return None
    x,y,w,h=left["box"]
    a,b,c,d=right["box"]
    gap=a-x-.5*(w+c)
    if (not -.095<=gap<=.245 or max(w,c)>1.16 or min(w,c)<.64*max(w,c)
            or abs(y-b)>.21 or min(h,d)<.58*max(h,d) or abs(y+h-b-d)>.54):
        return None
    shared = {q["camera"] for q in left["witnesses"]}&{q["camera"] for q in right["witnesses"]}
    if len(shared)<2:
        return None
    # Group dimensions enclose both detected panes. A shaded, partially
    # hidden jamb is not an independent opening at a different elevation.
    lo,hi=x-.5*w,a+.5*c
    bottom,top=min(y,b),max(y+h,b+d)
    return dict(kind="window",box=np.round([.5*(lo+hi),bottom,hi-lo,top-bottom],3).tolist(),
                confidence=float(np.round(.5*(float(left["confidence"])+float(right["confidence"])),4)),
                panes=[left,right],witnesses=[q for q in left["witnesses"] if q["camera"] in shared])


def conflicts(a,b):
    return (abs(a["x"]-b["x"]) < (a["width"]+b["width"])/2+.147 and
            min(a["bottom"]+a["height"],b["bottom"]+b["height"]) >
            max(a["bottom"],b["bottom"])-.13)


def as_opening(group,length,height,grade):
    x,b,w,h = group["box"]
    kind = group["kind"]
    # Keep the measured lintel, snap near-grade entries to their local landing.
    top = min(b+h,height-.19)
    if kind in ("door","shutter"):
        b = max(.10,grade+.08)
    left,right = max(.23,x-w/2),min(length-.23,x+w/2)
    if right-left<.86*w or top-b<max(.50,.80*h) or top-b>1.25*h:
        return None
    if kind=="shutter" and (top-b>3.22 or top-b<1.65):
        return None
    if "recess_m" in group and not .43<=group["recess_m"]<=1.50:
        return None
    return dict(kind=kind,x=round((left+right)/2,3),width=round(right-left,3),
                bottom=round(b,3),height=round(top-b,3),
                depth=group.get("recess_m",{"window":.145,"door":.19,"shutter":.15}[kind]))


def flat_paint(patches,opening):
    """Remove a rule-based opening only if multiple photographs show a blank surface."""
    x,y,w,h=(opening[k] for k in ("x","bottom","width","height"))
    box=np.s_[round((y+.10*h)*PPM)+PAD:round((y+.9*h)*PPM)+PAD,
              round((x-.40*w)*PPM)+PAD:round((x+.40*w)*PPM)+PAD]
    votes = []
    for patch in patches:
        valid = patch.valid[box]
        if valid.size<64 or valid.mean()<.72 or any(m[box].mean()>.12 for m in patch.hints.values()):
            continue
        values = patch.gray[box][valid]
        mid = float(np.median(values))
        if mid<54 or np.ptp(np.percentile(values,[6,94]))>max(15.,.17*mid):
            continue
        votes.append(patch)
    if len(votes)>1 and max(np.linalg.norm(a.eye-b.eye) for a in votes for b in votes)>.55:
        return [p.camera for p in votes]
    return []


def belt_course(patches,length,height,grade):
    """A continuous bright horizontal band with blank siding above and below it.

    Row medians are only a proposal. Require the two flanks, broad depth coverage
    and an unbroken light return over almost the entire length in each camera.
    """
    from scipy.signal import find_peaks, peak_widths
    from scipy.ndimage import gaussian_filter1d
    if length<5. or height-grade<3.3:
        return None
    rows=[]
    start=PAD+round(max(.12,grade+.63)*PPM)
    end=PAD+round((height-.78)*PPM)
    if end-start<PPM*2.:
        return None
    border=PAD+round(.49*PPM)
    for p in patches:
        if p.facing<.52 or p.quality<6. or any(m[start:end,border:-border].mean()>.018 for m in p.hints.values()):
            continue
        g=p.gray[start:end,border:-border].astype(float)
        valid=p.valid[start:end,border:-border]
        if g.size<600 or valid.mean()<.62 or np.percentile(valid.mean(0),10)<.32:
            continue
        median=np.median(g,axis=1)
        if (np.percentile(median,10)<63 or
                np.percentile(np.abs(g-median[:,None]),94)>max(17.,.16*np.median(median))):
            continue
        light=gaussian_filter1d(median,1.15)
        peaks,props=find_peaks(light,prominence=max(9.,.077*np.median(median)),distance=.42*PPM)
        if len(peaks)!=1:
            continue
        _,_,lo,hi=peak_widths(light,peaks,rel_height=.5)
        low,high=round(lo[0]),round(hi[0])
        if (not 5<=high-low<=22 or low<9 or high+9>len(g) or
                p.blocked[start+low-3:start+high+3,border:-border].mean()>.12):
            continue
        bright=np.median(g[low+1:high-1],0)
        side=np.maximum(np.median(g[low-9:low-3],0),np.median(g[high+3:high+9],0))
        good=(bright-side>6)&(valid[low:high].mean(0)>.45)
        if good.mean()<.76 or any(piece.mean()<.47 for piece in np.array_split(good,8)):
            continue
        rows.append((p,dict(camera=p.camera,bottom=round(float(start+lo[0]-PAD)/PPM,3),
                       top=round(float(start+hi[0]-PAD)/PPM,3),coverage=round(float(good.mean()),3),
                       contrast=round(float(props["prominences"][0]),2))))
    if (len({r["camera"] for _,r in rows})<2 or
            max(np.linalg.norm(p.eye-q.eye) for p,_ in rows for q,_ in rows)<.55):
        return
    y=np.array([[r["bottom"],r["top"]] for _,r in rows])
    if np.ptp(y,axis=0).max()>.18:
        return
    bottom,top=np.median(y,axis=0)
    return dict(kind="belt_course",x=round(length*.5,3),width=round(length-.09,3),
                bottom=round(float(bottom),3),top=round(float(top),3),
                depth=.065,depth_source="inferred",witnesses=[r for _,r in rows])


def upper_strip(patches,confirmed,length,height,grade):
    """Upper transoms whose heads are hidden by the eave.

    This is explicitly a hypothesis, separate from the stereo opening count.
    Require a continuous sill and several bright piers aligned to a measured row.
    """
    from scipy.ndimage import gaussian_filter1d
    from stereo_structures import runs
    low = [g["opening"] for g in confirmed if g["kind"]=="window" and
           g["opening"]["width"]>1.45 and g["opening"]["height"]>1.4 and
           g["opening"]["bottom"]-grade<.71]
    if len(low)<3:
        return []
    heads = np.array([a["bottom"]+a["height"] for a in low])
    level = float(np.median(heads))
    if height-level<1.28 or np.percentile(abs(heads-level),70)>.34:
        return []
    best = None
    for p in patches:
        if p.facing<.40 or p.quality<7.5:
            continue
        gray = p.gray.astype(np.float32)
        for j in range(PAD+round((level+.41)*PPM),PAD+round(min(height-.42,level+1.7)*PPM)):
            # A relatively thin bright band, several dark panes, and continued
            # vertical piers. A shadow over the entire wall has no pier support.
            below = np.median(gray[j-10:j-5],axis=0)
            inside = np.median(gray[j:j+6],axis=0)
            pane = (inside<195)&(below>142)&(below-inside>43)
            if pane.mean()<.10:
                continue
            labels = gaussian_filter1d(pane.astype(float),1.36)>.425
            slots = []
            aligned = 0
            for start,stop in runs(labels):
                x0 = max(PAD+6,int(start))
                x1 = min(round(length*PPM)+PAD-6,int(stop))
                if not .84*PPM < x1-x0 < 3.6*PPM:
                    continue
                span = slice(x0+2,x1-2)
                region = np.s_[j:j+6,span]
                if p.blocked[region].mean()>.48 or np.mean(pane[span])<.70:
                    continue
                gap = np.median(inside[span])+24.
                if not (np.max(inside[x0-6:x0+1])>gap and np.max(inside[x1-1:x1+6])>gap):
                    continue
                first = max(PAD,j-11)
                levels = np.median(gray[first:j+6,span],axis=1)
                sill = int(np.argmin(np.diff(levels)))+first+1
                if levels.min()>178 or levels[0]-levels[-1]<37:
                    continue
                # One view can locate a lower edge while the upper edge
                # disappears behind the eaves. Only infer a bounded head.
                width = (x1-x0)/PPM
                x = ((x0+x1)*.5-PAD)/PPM
                if any(abs(o["x"]-x)<.32 and abs(o["width"]-width)<.40 for o in low):
                    aligned+=1
                slots.append((x,width,(sill-PAD)/PPM))
            if aligned<3 or len(slots)<4:
                continue
            med = float(np.median([a[2] for a in slots]))
            stable = [q for q in slots if abs(q[2]-med)<.20]
            if len(stable)<4:
                continue
            score=(aligned,len(stable),p.facing,float(np.median((below-inside)[pane])))
            if best is None or score>best[0]:
                best=score,p.camera,stable,med
    if best is None:
        return []
    (aligned,_,_,_),key,slots,sill=best
    pane_h=min(float(np.clip(np.median([a[1] for a in slots])*.395,.62,1.04)),height-sill-.21)
    if pane_h<.42:
        return []
    return [dict(opening=dict(kind="window",x=round(x,3),bottom=round(sill,3),
                    width=round(width,3),height=round(pane_h,3),depth=.145),
                 camera=key,aligned_bays=aligned,evidence="partial_sill",height_source="inferred")
            for x,width,_ in slots]


def coating_hint(samples,wall,plane,length,height):
    """Estimate a finish family from repeated small surfaces. Do not claim a full-wall observation."""
    if len(samples)<2 or not wall.get("stereo_openings") or wall.get("finish_source")=="reviewed":
        return None
    yy,xx=(np.indices(samples[0].valid.shape)-PAD)/PPM
    surface=((xx>.18)&(xx<length-.18)&(yy>max(0.,plane["grade"])+.39)&(yy<height-.46))
    for mark in wall["stereo_openings"]+wall.get("partial_openings",[])+wall.get("repeated_openings",[]):
        op=mark["opening"]
        surface &= ~((abs(xx-op["x"])<op["width"]*.5+.13)&
                     (yy>op["bottom"]-.13)&(yy<op["bottom"]+op["height"]+.13))
    matches=[]
    for p in samples:
        flat=np.abs(p.gray.astype(float)-cv2.GaussianBlur(p.gray,(7,7),1.9))<4.
        selection=surface&p.valid&flat&(p.gray>55)&(np.max(p.color,axis=2)<252)
        good=cv2.morphologyEx(selection.astype("uint8"),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
        if good.sum()<140:
            continue
        for other,mask in matches:
            if np.linalg.norm(other.eye-p.eye)<.55:
                continue
            overlap=good&mask&(np.max(abs(p.color.astype(float)-other.color),axis=2)<20)
            if overlap.sum()<120:
                continue
            distinct=[len(np.unique(np.rint(v.uv[overlap]),axis=0)) for v in (other,p)]
            if min(distinct)<38:
                continue
            colors=(p.color[overlap].astype(float)+other.color[overlap])*.5
            rgb=np.median(colors,axis=0)
            if np.median(np.max(abs(colors-rgb),axis=1))>12 or rgb[1]-.5*(rgb[0]+rgb[2])>9:
                continue
            if rgb.mean()>189. and np.ptp(rgb)<33.:
                family="plaster_warm" if rgb[0]-rgb[2]>9. else "plaster_white"
            elif (rgb.mean()>62. and rgb.mean()<140. and 8<rgb[2]-rgb[0]<57 and
                    2.*rgb[1]-rgb[2]-rgb[0]>-32):
                family="plaster_grey"
            else:
                continue
            return dict(swatch=family,cameras=[other.camera,p.camera],distinct=distinct,
                        shared_cells=int(overlap.sum()),median_rgb=rgb.round(1).tolist(),
                        evidence="finish_family_only")
        matches.append((p,good))
    return None


def install(building, edge, patches, plane, other_bands):
    """Protect manual and registered openings; reconcile full frames before cutting the shell."""
    from facade_geometry import wall_openings
    from photo3d_geometry import count_window_rows
    wall = building["walls"][edge]
    if wall["role"]=="party_wall" or wall.get("opening_evidence")=="reviewed" or len(patches)<2:
        return None
    length = frame(building,edge)[3]
    height = building["height_m"]
    grade = plane["grade"]
    found = consensus(patches,grade,length,height)
    pairs = [pair for a in found for b in found if (pair:=paired_panes(a,b))]
    found = pairs+found
    if (not wall.get("registered_openings") and not wall.get("apertures") and
            sum(r["kind"]=="shutter" for r in found)<2):
        from garage_pairs import recover_gates
        found=recover_gates(patches,grade,length,height)+found
    grouped,inferred=[],[]
    if building["stories"]>=2 and not wall.get("registered_openings") and not wall.get("apertures"):
        from mullions import propose
        grouped,inferred=propose(patches,found,length,height,grade)
        found=grouped+found
    if building["stories"] == 1 and not wall.get("registered_openings") and not wall.get("opening_evidence"):
        # A bright single-storey window need not have a second row to disambiguate it.
        from bright_panes import bright_triples
        found=bright_triples(patches,grade,length,height)+found
    measured,removed,kept = [],[],[]
    porch=wall.get("porch")
    if porch:
        kept.append(porch["access"]["opening"])
    proposals = [(as_opening(g,length,height,grade),g) for g in found]
    proposals = [(a,g) for a,g in proposals if a is not None]
    # Resolve overlapping sub-panes as one bay. Never merge observations by
    # simply averaging all thresholds, which would count the same camera twice.
    proposals.sort(key=lambda pair:(not (porch and pair[1].get("bright_panes") and
                                         len(pair[1]["witnesses"])>=3),
                   pair[0]["kind"]=="window","recess_m" in pair[1],
                   not pair[1].get("paired_jambs",False),"divisions" not in pair[1],
                   -pair[1]["confidence"]-.035*min(5.,pair[0]["width"]*pair[0]["height"])
                   +(.40*np.mean([q["occlusion"] for q in pair[1]["witnesses"]]) if "recess_m" in pair[1] else 0.)
                   -.12*("panes" in pair[1])))
    original = [asdict(o) for o in wall_openings(building,edge,length,height)]
    known = [a for a in original if any(abs(a["x"]-o["x"])<.002 and abs(a["bottom"]-o["bottom"])<.002
                                        for o in wall.get("registered_openings",[]))]
    refused = []
    def reject(a,why):
        refused.append(dict(kind=a["kind"],x=a["x"],reason=why))
    def bands(items):
        return [(o["bottom"],o["bottom"]+o["height"]) for o in items if o["kind"]=="window"]
    for a,g in proposals:
        if (porch and abs(a["x"]-porch["x"])<.5*(a["width"]+porch["width"])+.12
                and a["bottom"]<porch["top"]+porch["rail"] and not g.get("bright_panes")):
            reject(a,"occluded_by_landing")
            continue
        if "recess_m" in g:
            depth=frame(building,(edge+1)%4)[3]
            if (a["depth"]>.33*depth or not any(q["kind"]=="shutter" and q["depth"]<.25 and
                    .62<a["width"]/q["width"]<1.46 and abs(q["height"]-a["height"])<.62 and
                    abs(q["x"]-a["x"])<.5*(q["width"]+a["width"])+1.50 for q in kept)):
                reject(a,"dark_region_without_adjacent_gate")
                continue
        if any(conflicts(a,b) for b in known+kept):
            reject(a,"duplicate_or_conflict")
            continue
        if a["kind"]=="window" and (a["height"]<.74 or
                (a["width"]<.76 or a["height"]<.80) and len(g["witnesses"])<3):
            reject(a,"small_unconfirmed")
            continue
        if count_window_rows(other_bands+bands(known+kept+[a]))>building["stories"]:
            reject(a,"storey_conflict")
            continue
        if a["kind"] in ("shutter","door") and grade>.21:
            # A raised entry requires a real, unobstructed approach to ground.
            if .155*(wall["neighbor_gap_m"]-.55)<grade or grade>1.65:
                reject(a,"approach_clearance")
                continue
        kept.append(a)
        measured.append(dict(opening=a,**g))
    partial = []
    if building["stories"]>=2:
        for q in upper_strip(patches,measured,length,height,grade):
            op=q["opening"]
            if (any(conflicts(op,g) for g in known+kept) or
                    count_window_rows(other_bands+bands(known+kept+[op]))>building["stories"]):
                continue
            partial.append(q)
            kept.append(op)
    transferred=[]
    # Only repeat a rhythm that survived all the normal clearance checks.
    # A proposed opening from a repeated stack cannot displace a measurement.
    if inferred and len([m for m in measured if m.get("divisions")==3])==len(grouped):
        for candidate in inferred:
            op=candidate["opening"]
            if (any(conflicts(op,g) for g in known+kept) or
                    count_window_rows(other_bands+bands(known+kept+[op]))>building["stories"]):
                reject(op,"inferred_conflict")
                continue
            transferred.append(candidate)
            kept.append(op)
    belt=None
    if not (known or measured or partial or porch or wall.get("opening_evidence") or wall.get("registered_openings") or
            any(op["kind"]!="window" for op in original)):
        belt=belt_course(patches,length,height,grade)
    for prior in original:
        if prior in known:
            kept.append(prior)
        elif porch and (conflicts(prior,porch["access"]["opening"]) or
                        abs(prior["x"]-porch["x"])<.5*(prior["width"]+porch["width"])+.12):
            removed.append(dict(opening=prior,reason="porch_access"))
        elif any(conflicts(prior,r["opening"]) for r in measured+partial+transferred):
            removed.append(dict(opening=prior,reason="replaced"))
        elif belt:
            removed.append(dict(opening=prior,reason="continuous_siding"))
        elif (cameras:=flat_paint(patches,prior)):
            removed.append(dict(opening=prior,reason="blank",cameras=cameras))
        elif count_window_rows(other_bands+bands(kept+[prior]))>building["stories"]:
            removed.append(dict(opening=prior,reason="storey_conflict"))
        else:
            kept.append(prior)
    if not measured and not removed and not belt and not porch:
        return None
    previous = wall.get("apertures")
    dark_bays = [q["opening"]["x"] for q in measured if "recess_m" in q]
    if dark_bays:
        wall["dark_bays"]=dark_bays
    wall["apertures"] = kept
    try:
        wall_openings(building,edge,length,height)
    except ValueError:
        if porch:
            raise
        wall.pop("dark_bays",None)
        if previous is None:
            wall.pop("apertures")
        else:
            wall["apertures"] = previous
        return dict(measured=[],removed=[],rejected=refused,skipped="wall_clearance")
    if belt:
        wall["belt_course"]=dict(belt,edge=edge)
    if measured:
        wall["stereo_openings"] = measured
        if transferred:
            wall["repeated_openings"]=transferred
            for q in transferred:
                wall.setdefault("opening_evidence",[]).append(dict(kind="window",x=q["opening"]["x"],
                        evidence=q["evidence"],camera=q["camera"]))
        if partial:
            wall["partial_openings"]=partial
            for q in partial:
                wall.setdefault("opening_evidence",[]).append(dict(kind="window",x=q["opening"]["x"],
                        evidence="partial_sill",camera=q["camera"]))
        for group in measured:
            op = group["opening"]
            wall.setdefault("opening_evidence",[]).append(dict(kind=op["kind"],x=op["x"],
                evidence="stereo_frame",cameras=[r["camera"] for r in group["witnesses"]]))
            if op["kind"]=="shutter" and "recess_m" not in group:
                wall.setdefault("sectional_centers",[]).append(op["x"])
    if porch:
        access=porch["access"]
        wall.setdefault("opening_evidence",[]).append(dict(kind="door",x=access["opening"]["x"],
            evidence="porch_access",cameras=[r["camera"] for r in access["witnesses"]]))
    return dict(measured=measured,partial=partial,removed=removed,rejected=refused,
                **({"repeated":transferred} if transferred else {}),
                **({"belt_course":wall["belt_course"]} if belt else {}))


def apply(buildings,measures,cameras,survey,depth_maps,read_image,*,patches=None):
    """Run the same detector on every supported wall. No scene IDs, prior models or test photographs."""
    from facade_geometry import wall_openings
    if patches is None:
        patches = observations(buildings,measures,cameras,survey,depth_maps,read_image)
    rows = []
    for b in buildings:
        for i,w in enumerate(b["walls"]):
            key = b["id"],i
            if key not in patches:
                continue
            planes = measures[b["id"]]["planes"]
            bands = [(o.bottom,o.bottom+o.height) for j in range(4) if j!=i
                     for o in wall_openings(b,j,frame(b,j)[3],b["height_m"]) if o.kind=="window"]
            report = install(b,i,patches[key],planes[str(i)],bands)
            if report:
                hint = coating_hint(patches[key],w,planes[str(i)],frame(b,i)[3],b["height_m"])
                if hint:
                    w["coating_hint"] = hint
                    w["swatch"] = hint["swatch"]
                rows.append(dict(building=b["id"],edge=i,**report))
    return rows
