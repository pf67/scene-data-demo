"""View-independent measurements on clipped facade grids. No source image is projected onto a mesh."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from itertools import combinations

import cv2
import numpy as np

from facade_scan import PAD, PPM, pixels, rectify
from stereo_envelope import frame


def gather(folder, survey, buildings, layout, cameras, depth_maps, loader, existing, *,
           replay=False, roofs=None, sides=None, garden=None, ends=None):
    """Allow a local check of walls that did not survive the initial narrow plane search."""
    from projection import region_mask
    from revisit_depth import extra_views
    result=defaultdict(list)
    grids={}
    for b in buildings:
        for edge,w in enumerate(b["walls"]):
            if (len(b["footprint_xz"])!=4 or w.get("role")=="party_wall" or
                    w.get("finish_source")=="reviewed" or w.get("opening_evidence")=="reviewed"):
                continue
            plane=layout.get(b["id"],{}).get("planes",{}).get(str(edge),{})
            grid=pixels(b,edge,dict(offset=plane.get("offset",0.),slope=plane.get("slope",0.)))
            if grid is not None:
                k=b["id"],edge
                grids[k]=grid,frame(b,edge)[2]
                result[k]=list(existing.get(k,()))
    def visit(cam,image,depth,exclude):
        if garden is not None:
            garden.visit(cam,image,depth)
        if ends is not None:
            ends.visit(cam,image,depth)
        if roofs is not None:
            roofs.visit(cam,image,depth)
        if sides is not None:
            sides.visit(cam,image,depth)
        for k,(grid,n) in grids.items():
            if any(q.camera==cam["cam_key"]for q in result[k]):
                continue
            patch=rectify(grid,n,cam,image,depth,exclude,{})
            if patch is not None:
                result[k].append(patch)
    for i,(camera,view) in enumerate(zip(cameras,[survey,*survey["views"]],strict=True)):
        if (camera.get("holdout") or i and (view["role"]!="fit" or view["provenance"]!="photo")):
            continue
        depth=depth_maps.get(camera["cam_key"])
        if depth is None:
            continue
        reject=region_mask(view.get("regions",[]),view["size"],
                           {"tree","car","exclude","sign","pole","window","door","shutter"})
        if view.get("roofs"):
            reject |= region_mask([{**r,"kind":"roof"} for r in view["roofs"]],view["size"],{"roof"})
        visit(camera,loader(i),depth,reject)
    records=[]
    for cam,rgb,depth,entry in extra_views(folder,survey,replay=replay):
        visit(cam,rgb,depth,None)
        records.append(entry)
    return result,records


def support_area(b,i,plane,shape):
    from facade_geometry import wall_openings
    length=frame(b,i)[3]
    height=b["height_m"]
    y,x=(np.indices(shape,dtype=np.float32)-PAD)/PPM
    grade=plane.get("grade")
    gross=(x>=0.)&(x<length)&(y>=0.)&(y<height)
    field=((x>.16)&(x<length-.16)&(y>max(.45,grade+.18 if grade is not None else .58))
           &(y<height-.24))
    for op in wall_openings(b,i,length,height):
        field &= ~((abs(x-op.x)<.5*op.width+.12)&(y>op.bottom-.14)&(y<op.bottom+op.height+.14))
    w=b["walls"][i]
    if "belt_course" in w:
        band=w["belt_course"]
        field &= (y<band["bottom"]-.12)|(y>band["top"]+.12)
    for item in [*b.get("stereo_structures",[]),*b.get("revisit_structures",[])]:
        if item['edge']!=i or item["kind"]=="ground_border":
            continue
        across=abs(x-item["x"]) < .5*item["width"]+.08
        if item["kind"] in ("balcony","porch","stairs","annex","service_return","end_deck","plant_box","lower_landing"):
            field &= ~(across & (y < item.get("top",height)+.27))
        if item["kind"]=="lower_landing":
            wing=(x>=item["start"])&(x<=item["end"])
            field &= ~(wing & (y>=item["roof_fit"]["low_m"]-.28))
            gross &= ~(wing & (y>=item["roof_fit"]["low_m"]))
        if item["kind"]=="service_return":
            left,right=sorted((item["stair_x"],item["crest"]))
            field &= ~((x>left)&(x<right)&(y<item["landing"]+.25))
    return field,gross


def clean(p, field):
    # A real unoccluded range plus a smooth patch of plaster/siding is required.
    # Do not turn an unknown depth into a colour because a nearby wall is plausible.
    ok = field & p.valid & ~p.blocked
    if p.behind is not None:
        ok &= np.abs(p.behind)<.43
    for mask in p.hints.values():
        ok &= ~mask
    gray=p.gray.astype(np.float32)
    rgb=p.color.astype(np.float32)
    red,green,blue=rgb.transpose(2,0,1)
    spread=np.ptp(rgb,axis=2)
    high=cv2.dilate(gray,np.ones((5,5),np.uint8))
    low=cv2.erode(gray,np.ones((5,5),np.uint8))
    # Reject strong frame edges, specular clipping, leaves, deep shadows and saturated paint.
    ok &= (high-low<34.) & (np.max(rgb,axis=2)<253) & (gray>=42.) & (spread<66.)
    ok &= (2*green-red-blue < 15.) & (2*green-red-blue > -32.)
    ok &= ((gray>155.)&(spread<39.) | (gray<=155.)&(blue>red+4.)&(blue-red<.72*gray))
    return ok


def adequate_resolution(p):
    """Small singular value of the local projection in pixels/metre."""
    dy,dx=np.gradient(p.uv.astype(np.float32),axis=(0,1))
    area=dx[...,0]*dy[...,1]-dx[...,1]*dy[...,0]
    total=(dx*dx+dy*dy).sum(axis=-1)
    least=.5*(total-np.sqrt(np.maximum(0.,total**2-4.*area**2)))
    return least*(PPM**2)>=25.


def paint(b,edge,patches,plane):
    """Fuse disjoint fields in wall coordinates, not whole images or repeated votes."""
    w=b["walls"][edge]
    if (not w.get("swatch","").startswith("plaster_") or w.get("finish_source")=="reviewed"
            or w.get("opening_evidence")=="reviewed" or w.get("role")=="party_wall"):
        return None
    unique={p.camera:p for p in patches if p.facing>=.38}
    if len(unique)<2:
        return None
    first=next(iter(unique.values()))
    field,gross=support_area(b,edge,plane,first.gray.shape)
    cells=int(field.sum())
    shell=int(gross.sum())
    if cells<200 or cells<.10*shell:
        return None
    trusted={}
    for k,p in unique.items():
        valid=clean(p,field)&adequate_resolution(p)
        if valid.sum()>=80:
            trusted[k]=valid
    if len(trusted)<2:
        return None
    # Each cell needs two agreeing real photographs. Prefer sharper, better-facing pairs.
    best=np.zeros(field.shape,dtype=np.float32)
    pigment=np.zeros((*field.shape,3),np.float32)
    pairs=np.full(field.shape,-1,np.int16)
    votes=[]
    for i,j in combinations(sorted(trusted),2):
        a,c=unique[i],unique[j]
        gap=float(np.linalg.norm(a.eye-c.eye))
        if gap<.55:
            continue
        y,x=np.nonzero(trusted[i]&trusted[j])
        if len(x)<64:
            continue
        av=a.color[y,x].astype(np.float32)
        cv=c.color[y,x].astype(np.float32)
        delta=np.max(np.abs(av-cv),axis=1)
        common=delta<=23.
        if common.sum()<64:
            continue
        weight=min(a.quality,c.quality)*(1.-delta/40.)
        pick=common&(weight>best[y,x])
        if not pick.any():
            continue
        q=y[pick],x[pick]
        pairs[q]=len(votes)
        votes.append((i,j,gap))
        pigment[q]=((av+cv)*.5)[pick]
        best[q]=weight[pick]
    if len(votes)<1:
        return None
    # Compare only observations from the same exposure population. Blue sky
    # bounce and direct sun have different colours and must not be averaged.
    choices=[]
    light=pigment.mean(axis=2)
    for kind,gate in (("sunlit",light>=160.),("shade",(light>48.)&(light<155.))):
        valid=gate&(pairs>=0)
        if valid.sum()<144:
            continue
        lum=light[valid]
        peak=int(np.convolve(np.bincount(lum.astype(int),minlength=256),np.ones(35),mode="same").argmax())
        eligible=valid&(abs(light-peak)<=21.)
        if not eligible.any():
            continue
        rgb=np.median(pigment[eligible],axis=0)
        keep=valid&(np.max(abs(pigment-rgb),axis=2)<=24.)
        keep=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        _,island,stats,_=cv2.connectedComponentsWithStats(keep,connectivity=8)
        ids=np.flatnonzero(stats[:,4]>=max(25.,.0025*cells))
        keep=np.isin(island,ids[ids!=0])
        # Preserve unassigned holes and drop any camera with too little unique support.
        keep &= valid
        live=np.flatnonzero(np.bincount(pairs[keep],minlength=len(votes))>0)
        witnesses=[]
        for _ in range(len(trusted)+1):
            witnesses=[]
            drop=set()
            for cam in sorted({k for v in live for k in votes[v][:2]}):
                mask=keep&np.isin(pairs,[v for v in live if cam in votes[v][:2]])
                uv=np.unique(np.rint(unique[cam].uv[mask]).astype(np.int32),axis=0)
                if len(uv)<100 or np.ptp(uv,axis=0).min()<6:
                    drop.add(cam)
                    continue
                witnesses.append(dict(camera=cam,distinct=len(uv),cells=int(mask.sum()),
                                      bounds_px=np.percentile(uv,[5.,95.],axis=0).round(1).ravel().tolist()))
            if not drop:
                break
            live=[v for v in live if not set(votes[v][:2]).intersection(drop)]
            keep &= np.isin(pairs,live)
        count=int(keep.sum())
        if len(witnesses)<2 or count<max(160,.22*cells,.065*shell):
            continue
        y,x=np.nonzero(keep)
        if np.ptp(x)/PPM<.45*frame(b,edge)[3] or np.ptp(y)/PPM<.60:
            continue
        samples=pigment[keep]
        median=np.median(samples,axis=0)
        if np.median(np.max(abs(samples-median),axis=1))>12.:
            continue
        # A revisit counts as new support only where no pair of base views
        # independently recovers the same cell.
        covered=keep&np.isin(pairs,[v for v in live if not any(k.startswith('revisit_') for k in votes[v][:2])])
        for i,j in combinations(sorted(k for k in trusted if not k.startswith("revisit_")),2):
            a,c=unique[i],unique[j]
            if np.linalg.norm(a.eye-c.eye)<.55:
                continue
            mask=keep & trusted[i] & trusted[j] & ~covered
            if not mask.any():
                continue
            av=a.color[mask].astype(np.float32)
            cv=c.color[mask].astype(np.float32)
            covered[mask]=(np.max(abs(av-cv),axis=1)<=23.)&(np.max(abs((av+cv)*.5-median),axis=1)<=24.)
        row=dict(method="view_consensus",kind=kind,median_rgb=median.astype(float).round(2).tolist(),
                 gross_cells=shell,field_cells=cells,support_cells=count,
                 full_fraction=round(count/shell,6),field_fraction=round(count/cells,6),
                 gap_m=round(max(votes[i][2]for i in live),3),witnesses=witnesses,
                 revisit_cells=int((keep&~covered).sum()),
                 mask_sha256=hashlib.sha256(np.packbits(keep).tobytes()).hexdigest())
        choices.append(row)
    return max(choices,key=lambda q:q["support_cells"]) if choices else None


def attach(folder,survey,buildings,layout,cameras,depths,loader,existing,detail):
    from roof_courses import PitchSurvey
    from side_survey import SideSurvey, register
    pitches=PitchSurvey(buildings,survey,include_hips=True)
    sides=SideSurvey(buildings,survey,layout,profiles=True,connections=True)
    from lawn_finish import Garden
    garden=Garden(buildings) if survey.get("revisits") else None
    from end_aprons import Ends
    ends=Ends(buildings,layout,measure_shade=True) if garden is not None else None
    fields,rows=gather(folder,survey,buildings,layout,cameras,depths,loader,existing,
                       replay=any(b.get("terminal_parent") for b in buildings),
                       roofs=pitches,sides=sides,garden=garden,ends=ends)
    if garden is not None:
        detail["garden_cover"]=garden.finish()
        detail["end_aprons"]=ends.finish(buildings,fields)
    found=sides.finish(fields)
    register(buildings,found)
    if sides.garages.grids:
        from garage_frames import register as sectional_doors
        detail["setback_panels"]=sides.garages.read()
        sectional_doors(buildings,detail["setback_panels"])
    detail["revisited_buildings"]=sorted(found)
    if rows:
        detail["connections"]=dict(
            joints=sum("roof_joint" in r for features in found.values() for r in features),
            yard_cells=sum(len(r.get("cover",{}).get("cells",[])) for features in found.values() for r in features))
        from revisit_frames import refine
        detail["revisit_frames"]=refine(buildings,layout,fields)
        from occluded_heads import register as fill_heads
        detail["occluded_heads"]=fill_heads(buildings,fields)
        from screening import register as screening
        detail["screen_plants"]=screening(buildings,ends)
        from yard_profiles import align_templates
        detail["yard_profiles"]=align_templates(buildings)
    # Cutouts, attachments and upper lights all affect the area of clean paint.
    from field_paint import attach as measure_pigment
    measure_pigment(buildings,layout,existing)
    fits=pitches.finish()
    detail["hip_course_sources"]={bid:record["hip_sources"] for bid,record in fits.items()
                                  if record.get("hip_sources")}
    for b in buildings:
        if b["id"] in fits:
            b["roof_material_fit"]=fits[b["id"]]
    detail["roof_courses"]=sorted(fits)
    if rows:
        detail["revisits"]=rows
    for b in buildings:
        bid=b["id"]
        planes=layout.get(bid,{}).get("planes",{})
        for i,w in enumerate(b["walls"]):
            patch=fields.get((bid,i),())
            if len(patch)<2:
                continue
            fresh=paint(b,i,patch,planes.get(str(i),{}))
            old=w.get("field_paint")
            if fresh and (old is None or fresh["full_fraction"]>old["full_fraction"]):
                w["field_paint"]=fresh
    if rows:
        from finish_fragments import fragments
        from glass_samples import register as register_glass
        detail["surface_fragments"]=fragments(buildings,layout,fields)
        detail["measured_lights"]=register_glass(buildings,fields)
        from siding_rhythm import register as register_ribs
        detail["panel_ribs"]=register_ribs(buildings,layout,fields)
        from rail_finish import swatches
        detail["rail_finish"]=sides.timber
        detail["timber_maps"]=swatches(folder,sides.timber)
    return fields
