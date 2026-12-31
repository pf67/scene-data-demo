"""Detect a lower attached roof and a second landing at a screened balcony end."""
from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy.signal import find_peaks

from stereo_envelope import frame


def candidates(building):
    """The divider is a search hint. It is insufficient to infer a roof or a landing."""
    b = building
    if (b.get("stories", 1) < 2 or len(b["footprint_xz"]) != 4 or not b.get("roof_xz")
            or b.get("hip_insets_m") or b.get("height_source") != "stereo"
            or not 1.4 < b.get("ridge_rise", 0.) < 6. or b.get("protected") or b.get("measured")):
        return
    for f in b.get("stereo_structures", ()):
        if f["kind"] != "balcony" or not f.get("partitions"):
            continue
        i = f["edge"]
        w = b["walls"][i]
        if (b.get("ridge_axis") != i % 2 or w.get("registered_openings") or
                any(q.get("opening_evidence") == "reviewed" or q.get("finish_source") == "reviewed"
                    for q in b["walls"])):
            continue
        length = frame(b, i)[-1]
        for sign in (-1, 1):
            terminal = f["x"] + sign*f["width"]*.5
            for g in f["partitions"]:
                split = g["x"] if sign < 0 else length-g["x"]
                if abs(terminal-g["x"]) > .57 or not 5.75 < split < min(.43*length, 12.):
                    continue
                other = [v for v in b["stereo_structures"] if v != f and v["edge"] == i and
                         (v["x"] - g["x"])*sign + .5*v["width"] > -.58]
                if not other:
                    yield i, sign, split, f, g


def independent(rows):
    cameras = {r["camera"] for r in rows}
    return (len(cameras) >= 3 and len(cameras) == len(rows) and
            any(k.startswith("revisit_") for k in cameras) and
            any(k.startswith("survey_") or k == "ref" for k in cameras))


def roof_fit(b, i, sign, split, samples):
    """Fit both heights against the pitched plane. Test a hip on separate inward samples."""
    a, u, n, length = frame(b, i)
    corners = np.array(b["roof_xz"])
    width = np.linalg.norm(corners[(i-1)%4] - corners[i])
    pitch = b["ridge_rise"]/(.5*width)
    if not .23 < pitch < 1.12:
        return None
    end = corners[i] if sign < 0 else corners[(i+1)%4]
    start = a if sign < 0 else a+length*u
    lip, extra = (end-start)@n, (end-start)@(sign*u)
    if not .06 < lip < 1.5 or not .06 < extra < 1.7:
        return None
    planes, hips = [], []
    for r in samples:
        x, d, y = r["x"], r["d"], r["y"]
        across = lip - d
        spread = np.minimum(across, width-across)
        basis = y - pitch*across
        with_slope = (across>1.18) & (across<.79*.5*width)
        low = with_slope & (x>1.55) & (x<split-1.1) & (x+extra>across+.9)
        high = with_slope & (x>split+.68) & (x<split+3.49)
        if min(low.sum(), high.sum()) < 235:
            continue
        z0, z1 = np.median(basis[low]), np.median(basis[high])
        if (not .58 < z1-z0 < 2.4 or abs(b["height_m"]-z1)>.24 or
                max(np.ptp(np.percentile(basis[k],[20,80])) for k in (low,high)) > .34 or
                min(np.ptp(np.percentile(across[k],[9,91])) for k in (low,high)) < 1.56):
            continue
        zone = with_slope & (abs(basis-z1)<.31) & (abs(x-split)<1.45)
        if zone.sum()<85:
            continue
        onset = np.percentile(x[zone], 3.)
        if not split-1.15 < onset < split+.17:
            continue
        planes.append(dict(camera=r["cam"],low_m=round(float(z0),3),high_m=round(float(z1),3),
                       break_m=round(float(onset),3),samples=[int(low.sum()),int(high.sum())]))
        # The end slope must converge to the same eave, and explain points
        # significantly better than simply using the long side slope.
        zone = (x+extra>1.15) & (x+extra<spread-1.) & (x<split-1.)
        if zone.sum() < 155 or np.ptp(np.percentile(x[zone], [10,90]))<1.32:
            continue
        axis = (x+extra)[zone]
        z = y[zone]-z0
        slope = np.median(z/axis)
        error = float(np.median(abs(z-axis*slope)))
        plain = float(np.median(abs(z-spread[zone]*pitch)))
        if abs(slope-pitch) > .16 or error>.235 or plain<error+.37:
            continue
        hips.append(dict(camera=r["cam"],inset=round(float(b["ridge_rise"]/slope),3),
                         residual_m=round(error,3),unmodified_m=round(plain,3),points=int(zone.sum())))
    if not independent(planes) or not independent(hips):
        return None
    rows=np.array([[p["low_m"],p["break_m"]]for p in planes])
    eave, offset = np.median(rows,axis=0)
    at_tip = np.median([g["inset"]for g in hips])
    eyes=[p["eye"]for p in samples if p["cam"]in {r["camera"]for r in planes}]
    gap=max(np.linalg.norm(m-k)for m,k in combinations(eyes,2))
    if (offset+extra<at_tip+.55 or eave<2.65 or np.ptp(rows[:,0])>.36 or
            np.ptp(rows[:,1])>.72 or gap<2. or abs(eave-b["height_m"])<.55):
        return None
    return dict(edge=i,sign=sign,break_m=round(float(offset),3),low_m=round(float(eave),3),
                hip_m=round(float(at_tip),3),height_samples=planes,hip_samples=hips,gap_m=round(float(gap),3),
                inferred=["back_pitch_from_front","junction_flashing","soffit_thickness"])


def wing_points(camera,depth,b,i,side,split):
    """Clip to a narrow end of the original footprint. Ignore other roofs."""
    from projection import project
    if camera.get("holdout") or camera.get("provenance","photo")!="photo":
        return None
    a,u,n,length=frame(b,i)
    w=frame(b,(i+1)%4)[3]
    r=np.asarray(camera["r_cw"]);t=np.asarray(camera["t_cw"])
    eye=-r.T@t
    if side>0:
        a=a+u*length
        u=-u
    H=b["height_m"]
    lo=max(1.,H-2.55)
    hi=H+b["ridge_rise"]+.46
    corners=np.array([[x,y,z] for x,z in (a+s*u+v*n for s in (-1.5,split+3.7)
                                             for v in (-w-.7,1.9))for y in (lo,hi)])
    uv,Z=project(corners,camera)
    if min(Z)<.4:
        return None
    left,top=np.maximum(0,np.floor(uv.min(0))).astype(int)
    right,bottom=np.minimum(depth.shape[::-1],np.ceil(uv.max(0))).astype(int)
    if right-left<20 or bottom-top<20:
        return None
    y,x=np.nonzero(depth[top:bottom,left:right]>0)
    x+=left
    y+=top
    d=depth[y,x]
    xyz=(np.column_stack(((x-camera["cx"])*d/camera["fx"],(y-camera["cy"])*d/camera["fy"],d))-t)@r
    along,out=((xyz[:,::2]-a)@np.stack((u,n)).T).T
    keep=((along>=-1.25)&(along<split+3.5)&(out>=-w-.35)&(out<1.5)&
          (xyz[:,1]>=lo)&(xyz[:,1]<hi))
    if keep.sum()<350:
        return None
    return dict(cam=camera["cam_key"],x=along[keep],d=out[keep],y=xyz[keep,1],eye=eye)

def low_window(patches, stop, sign, length, grade, eave):
    """Locate the four bright stile lines and two horizontal frame edges under the low roof."""
    from facade_scan import PAD, PPM
    records = []
    stop = round((stop-.18)*PPM)
    if stop < 1.9*PPM:
        return None
    low, high = round((eave-1.36)*PPM), round((eave-.75)*PPM)
    if low < round((grade+.84)*PPM) or high-low < 11:
        return None
    for p in patches:
        if p.facing < .47 or p.quality < 8.:
            continue
        def view(arr):
            sl = arr[PAD:, PAD:PAD+round(length*PPM)]
            return (sl if sign < 0 else sl[:,::-1])[:,:stop]
        gray = view(p.gray).astype(float)
        profile = np.median(gray[low:high], axis=0)
        peaks = find_peaks(profile, distance=round(.4*PPM), prominence=7.)[0]
        options = []
        for k in range(len(peaks)-3):
            bars = peaks[k:k+4]
            step = np.diff(bars)
            left, right = bars[0], bars[-1]
            if (left < .25*PPM or right >= stop-.08*PPM or min(step)<.52*PPM or max(step)>.92*PPM
                    or np.ptp(step)>.16*PPM):
                continue
            levels = [np.median(profile[a+3:z-2]) for a,z in zip(bars,bars[1:])]
            if min(profile[bars[0]]-levels[0], profile[bars[3]]-levels[2])<16.:
                continue
            row = np.mean(gray[:,left:right], axis=1)
            borders = find_peaks(row,prominence=6., distance=round(.3*PPM))[0]
            head = [j for j in borders if high<=j<round((eave-.26)*PPM)]
            sill = [j for j in borders if round((eave-1.89)*PPM)<j<=low]
            if not head or not sill:
                continue
            u, v = sill[-1],head[0]
            if (not .65 < (v-u)/PPM < 1.26 or min(row[u],row[v])-np.median(row[low:high]) < 14.):
                continue
            valid = view(p.valid)[u:v,left:right] & ~view(p.blocked)[u:v,left:right]
            pixels = np.rint(view(p.uv)[u:v,left:right][valid])
            count = len(np.unique(pixels,axis=0))
            if valid.mean() < .42 or count < 95:
                continue
            options.append(dict(camera=p.camera, bars=bars.tolist(), sill=int(u), head=int(v),
                                pixels=count, visible=round(float(valid.mean()),4)))
        if len(options) == 1:
            records.extend(options)
    if not independent(records):
        return None
    data=np.array([[r["bars"][0],r["bars"][3],r["sill"],r["head"]]for r in records])/PPM
    if np.any(np.ptp(data,axis=0)>[.19,.19,.21,.32]):
        return None
    left, right, sill, head = np.median(data,axis=0)
    x = (left+right)*.5
    op = dict(kind="window", x=round(float(x if sign<0 else length-x),3),
              width=round(float(right-left),3), bottom=round(float(sill),3),
              height=round(float(head-sill),3), depth=.145)
    return dict(opening=op, divisions=3, witnesses=records, inferred=["reveal_depth","glass"])


def lower(b, i, sign, split, upper, divider, profile, records, patches, roof):
    """Independently observe a second level below the balcony and its railing line."""
    _, _, _, length = frame(b,i)
    def axis(x):
        return length-x if sign>0 else x
    wall = b["walls"][i]
    x_pos = profile["first"] + profile["step"]*np.arange(len(profile["near"]))
    local = float(np.interp(axis(split-3.9), x_pos, profile["near"]))
    adjacent = [v["opening"] for v in wall.get("stereo_openings",[])
                if .85<split-axis(v["opening"]["x"])<4.25 and
                local+.34<v["opening"]["bottom"]<min(upper["top"]-.52,local+1.14)]
    if len(adjacent)!=1 or local < .15:
        return None
    access = adjacent[0]
    if (access["height"]<1.17 or access["width"]<.9 or
            access["bottom"]+access["height"]>roof["low_m"]-.19):
        return None
    out=upper["depth"]
    target=access["bottom"]-.045
    edges=[]
    for r in records:
        x,d,y = axis(r["x"]), r["d"], r["y"]
        face = (x>split-5.42)&(x<split-.34)&(abs(d-out)<.62)
        slab = face & (abs(y-target)<.235)
        rail = face & (y>target+.59)&(y<target+1.19)
        if min(slab.sum(),rail.sum())<68:
            continue
        left,right=np.percentile(x[slab],[5,95])
        begin,end=np.percentile(x[rail],[5,95])
        base, crest = np.median(y[slab]), np.median(y[rail])
        depth = np.median(d[rail])
        if (right-left<2.5 or split-right>.99 or end-begin<1.41 or abs(depth-np.median(d[slab]))>.32
                or abs(crest-base-.92)>.195 or not 2.92<split-left<5.11):
            continue
        # Require a second surface away from the railing, on the landing.
        inner=(x>left+.54)&(x<right-.18)&(d>.58)&(d<depth-.27)&(abs(y-target)<.22)
        under=(x>left-.98)&(x<split+.22)&(d>out+.35)&(d<out+1.98)&(abs(y-local)<.21)
        if under.sum()<34 or inner.sum()<9:
            continue
        edges.append(dict(camera=r["cam"],landing=int(slab.sum()), floor=int(inner.sum()),
            rail=int(rail.sum()), ground=int(under.sum()), outer=round(float(left),3),
            front=round(float(depth),3), top=round(float(base),3), crest=round(float(crest),3)))
    if not independent(edges) or sum(q["floor"]>=42 for q in edges)<2:
        return None
    values = np.array([[r[k] for k in ("outer","front","top","crest")]for r in edges])
    if np.any(np.ptp(values,axis=0)>[.82,.45,.26,.24]):
        return None
    corner, lip, level, hand = np.median(values,0)
    top=round(float(level+.072),3)
    if abs(top-target)>.115 or not .36<top-local<1.05 or upper["top"]-top<.64:
        return None
    steps=int(np.ceil((top-local)/.185))
    run=round((steps-1)*.285,3)
    # The outer samples include the high treads. Keep the run beyond the
    # floor and a clear tolerance to the original neighbouring slab.
    start=corner+min(.43,.52*run)
    finish=axis(upper["x"])-.5*upper["width"]-.075
    if (start<run+.43 or finish-start<2.55 or start>axis(access["x"])-.5*access["width"]+.03
            or not .76<hand-top<1.14):
        return None
    near = low_window(patches,start,sign,length,local,roof["low_m"])
    rec=dict(kind="lower_landing",edge=i,x=round(float(axis(.5*(start+finish))),3),
             width=round(float(finish-start),3),depth=round(float(lip+.115),3),
             top=top,grade=round(local,3),rail=round(float(hand-top),3),stair_side=sign,
             steps=steps,run=run,split=divider["x"],divider_top=divider["top"],
             start=0. if sign<0 else round(length-split,3),end=round(split,3) if sign<0 else round(length,3),
             neighbor_top=upper["top"],neighbor_depth=upper["depth"],adjacent=access,observations=edges,
             low_window=near,roof_fit=roof,
             inferred=["post_spacing","stair_width","treads_from_rise","divider_base","junction_flashing"])
    return rec


def compatible(b, wing):
    """Keep every prior observation. A wing may retire only provisional templates."""
    from yard_profiles import fixed_openings
    i = wing["edge"]
    sign = wing["stair_side"]
    Q = wing["roof_fit"]
    a, u, n, length = frame(b,i)
    low = Q["low_m"]
    for j,w in enumerate(b["walls"]):
        at, axis, _, _ = frame(b,j)
        for op in fixed_openings(w):
            x = (at+axis*op["x"]-a)@u
            if sign > 0:
                x = length-x
            if x-.5*op["width"]<Q["break_m"]+.19 and op["bottom"]+op["height"]>low-.15:
                return False
        if i != j and w.get("apertures"):
            return False
    end = (i+3 if sign < 0 else i+1)%4
    if b["walls"][end]["role"]=="party_wall":
        return False
    return True


class Returns:
    """Reuse in-memory depth for the small number of possible terminal step changes."""
    def __init__(self, buildings):
        self.tasks = [(b,*item,[]) for b in buildings for item in candidates(b)]

    def visit(self, camera, depth):
        for b,i,sign,split,_,_,samples in self.tasks:
            row = wing_points(camera,depth,b,i,sign,split)
            if row is not None:
                samples.append(row)

    def detect(self,b,i,records,patches,profile):
        options=[]
        for target,edge,sign,split,upper,divider,samples in self.tasks:
            if b is not target or i != edge:
                continue
            fit=roof_fit(b,i,sign,split,samples)
            if fit is None:
                continue
            wing=lower(b,i,sign,split,upper,divider,profile,records,patches,fit)
            if wing and compatible(b,wing):
                options.append(wing)
        return options[0] if len(options)==1 else None
