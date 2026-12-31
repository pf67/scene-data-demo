"""Local glass response at each measured light.

Keep only relative colour and low-order gradients that survive two or more
viewpoints. Fresnel response, roughness, seal shadows and bow are approximate.
The output has no room imagery and does not bake a view of the surroundings.
"""
from __future__ import annotations

from io import BytesIO
import hashlib
import math

import numpy as np
from PIL import Image

from facade_scan import PAD, PPM


def variation(group, j, views):
    """Compare halves of the same light. Reject shifting reflections and short baselines."""
    op=group["opening"]
    col=op["width"]/group["columns"]
    x=op["x"]-.5*op["width"]+col*(j+.5)
    head=group.get("sampled")=="upper_strip"
    low,high=(.55,.89) if head else (.16,.84)
    ya=PAD+round((op["bottom"]+low*op["height"])*PPM)
    yb=PAD+round((op["bottom"]+high*op["height"])*PPM)
    left=PAD+round((x-col*.33)*PPM)
    right=PAD+round((x+col*.33)*PPM)
    if min(right-left,yb-ya)<8:
        return {}
    sl=np.s_[ya:yb,left:right]
    seen={0:[],1:[]}
    for obs in group["pane_tones"][j]["witnesses"]:
        p=views[obs["camera"]]
        if p.behind is None:
            continue
        valid=p.valid[sl]&~p.blocked[sl]&(abs(p.behind[sl])<.45)
        if valid.size<65 or valid.mean()<.67:
            continue
        lum=p.gray[sl].astype(float)
        for axis in (0,1):
            values=[]
            for level,mask,uv in zip(np.array_split(lum,2,axis=axis),np.array_split(valid,2,axis=axis),
                                     np.array_split(p.uv[sl],2,axis=axis)):
                if mask.mean()<.52 or len(np.unique(np.rint(uv[mask]),axis=0))<11:
                    break
                values.append(float(np.median(level[mask])))
            if len(values)==2:
                delta=(values[1]-values[0])/max(40.,np.mean(values))
                if .028<abs(delta)<.39:
                    seen[axis].append((delta,p))
    result={}
    for axis,values in seen.items():
        if len(values)<2:
            continue
        mid=float(np.median([v for v,p in values]))
        good=[(v,p) for v,p in values if abs(v-mid)<.078 and v*mid>0.]
        if len(good)<max(2,.61*len(values)):
            continue
        eyes=np.array([p.eye for v,p in good])
        if np.max(np.linalg.norm(eyes[:,None,:]-eyes,axis=-1))<1.20:
            continue
        result[("vertical","along")[axis]]=dict(
            slope=round(float(np.clip(2*np.median([v for v,p in good]),-.28,.28)),4),
            cameras=[p.camera for v,p in good])
    return result


def display_level(wall,ratio):
    """Approximate inverse contrast for the configured daylight view transform.

    Interpolate smoothly between a shaded reference, a middle exposure and
    a sunlit reference. Keep every curve monotonic. These are calibration
    priors, not measurements of the optical transmission of the glass.
    """
    x=[.12,.24,.36,.47,.67,.84,.98]
    lit=np.interp(ratio,x,[.12,.24,.36,.445,.54,.785,.94])
    shade=np.interp(ratio,x,[.10,.166,.373,.576,.765,.885,.97])
    exposure=float(np.clip((np.mean(wall)-103.)/112.,0.,1.))
    return float(shade+exposure*(lit-shade))


def collect(buildings,fields,daylight,verify):
    assignments={(p["building"],p["edge"]):np.asarray(p["target_rgb"],float)
                 for p in (daylight or {}).get("assignments",[])}
    rows=[]
    for b in buildings:
        for i,w in enumerate(b["walls"]):
            key=b["id"],i
            slots=[]
            for group in w.get("measured_lights",[]):
                sources={p.camera:p for p in fields[key]}
                rgb=np.asarray(w["field_paint"]["median_rgb"],float)
                reference=assignments.get(key,np.full(3,214.))
                slots.append(len(rows))
                for j,pane in enumerate(group["pane_tones"]):
                    # Colour relative to paint in the same light. Bound the tint
                    # separately so a cast shadow cannot saturate the glass blue.
                    ratio=float(np.clip(pane["ref_ratio"],.12,.98))
                    relative=np.array(pane["median_rgb"])/np.maximum(35.,rgb)
                    tint=relative/max(.085,float(relative.mean()))
                    neutral=np.clip(reference.mean(),181.,225.)
                    response=np.clip(.78*tint+.22*np.array([.83,.99,1.15]),.64,1.42)
                    value=np.clip(neutral*response*max(.085,display_level(rgb,ratio)-.024),12.,227.)
                    change=variation(group,j,sources)
                    rows.append(dict(building=b["id"],edge=i,x=group["opening"]["x"],
                        bottom=group["opening"]["bottom"],column=j,rgb=value.round(2).tolist(),
                        material=pane["material"],gradient=change))
            if verify and slots!=w.get("glass_slots",[]):
                raise ValueError("Wrong glass material assigned to a measured pane")
            if not verify and slots:
                w["glass_slots"]=slots
    return rows


def textures(rows,grid):
    # Every piece of glazing has its own small, padded cell. All transoms of
    # a given column use that cell in physical sill-to-head coordinates.
    tile=max(24,min(128,4096//grid))
    size=tile*grid
    albedo=np.zeros((size,size,3),np.uint8)
    normal=np.zeros_like(albedo)
    normal[:]=(128,128,255)
    rough=np.full((size,size),58,np.uint8)
    x=np.clip((np.arange(tile)+.5)/tile-.5,-.43,.43)/.86
    u,v=np.meshgrid(x,-x)
    seal=np.minimum(.5-abs(u),.5-abs(v))
    for index,rec in enumerate(rows):
        tint=np.asarray(rec["rgb"])
        fy=rec["gradient"].get("vertical",{}).get("slope",0.)
        fx=rec["gradient"].get("along",{}).get("slope",0.)
        # Slight edge roll-off around a recessed, gasketed pane. A low
        # frequency normal changes reflections with the camera, not the hue.
        border=np.exp(-np.maximum(0.,seal)/.057)
        bow=.022+.015*(index*107%19)/18.
        slope=1.+fx*u+fy*v
        light=slope*(1.-.16*border)*(1.-.058*np.exp(-(v-.48)**2/.015))
        glow=44.+10.*border+7.*np.sin((index+5.)*.69)+6.*u+5.*v
        nx=-u*(1.-3.75*v*v)*bow*2.6+u*border*.066
        ny=-v*(1.-3.75*u*u)*bow*2.6+v*border*.064
        base_y=index//grid*tile
        base_x=index%grid*tile
        block=np.s_[base_y:base_y+tile,base_x:base_x+tile]
        albedo[block]=np.clip(light[:,:,None]*tint,0.,252.).round().astype(np.uint8)
        normal[block]=np.rint(127.5+127.5*np.stack((nx,ny,np.sqrt(1.-nx*nx-ny*ny)),axis=-1)).astype(np.uint8)
        rough[block]=np.clip(glow,28.,88.).astype(np.uint8)
    for name,pixels in (("albedo",albedo),("rough",rough),("normal",normal)):
        blob=BytesIO()
        Image.fromarray(pixels).save(blob,format="PNG",compress_level=6)
        yield "lights_"+name+".png",blob.getvalue()


def generate(folder,buildings,fields,daylight,*,verify=False):
    rows=collect(buildings,fields,daylight,verify)
    grid=math.ceil(math.sqrt(len(rows)))
    hashes={}
    if grid:
        tile=folder/"swatches"
        if not verify:
            tile.mkdir(exist_ok=True)
        for key,blob in textures(rows,grid):
            path=tile/key
            if verify:
                if blob!=path.read_bytes():
                    raise ValueError("Modified glass atlas for "+key)
            else:
                path.write_bytes(blob)
            hashes[key]=hashlib.sha256(blob).hexdigest()
    return dict(rows=rows,grid=grid,maps=hashes,
                inferred=["surface_bow","roughness","transmission","edge_shadow","hidden_interior"])
