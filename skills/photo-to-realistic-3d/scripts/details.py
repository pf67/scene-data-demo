"""Extract per-wall evidence from registered, unoccluded regions and lay out solid details."""
from __future__ import annotations
import math
from dataclasses import asdict
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely import STRtree
from projection import project, roof_planes, region_mask
from facade_geometry import wall_openings


def panel_check(item, survey, rgb):
    """Do not mistake metal sheds and entire corrugated roofs for separate solar arrays."""
    poly = Polygon(item["polygon"])
    if item.get("score", 0.) < .38:
        return "low_confidence"
    # Most roof/solar conflicts result from the same surface being labelled twice.
    for roof in survey["roofs"]:
        q = Polygon(roof["polygon"])
        if q.intersects(poly) and q.intersection(poly).area > .66*q.area:
            return "whole_roof"
    x0, y0, x1, y1 = map(int, poly.bounds)
    patch = rgb[y0:y1+1, x0:x1+1]
    if min(patch.shape[:2]) < 8 or poly.area < 80:
        return "unresolved"
    ring = np.rint(np.asarray(item["polygon"])-[x0, y0]).astype(np.int32)
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(mask, [ring], 1)
    pixels = patch[mask > 0].astype(float)
    median = np.median(pixels, axis=0)
    if median.mean() > 132 or median[2]-median[0] < -6 or np.ptp(median) > 55:
        return "implausible_glass"
    # Require a frame or cell grid in two directions, not one set of sheet-metal ribs.
    grey = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    gradient = cv2.Canny(grey, 25, 76)
    gradient[cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0] = 0
    lines = cv2.HoughLinesP(gradient, 1, np.pi/90., 6, minLineLength=max(5, min(mask.shape)*.24),
                            maxLineGap=2)
    if lines is not None:
        segments = lines.reshape(-1, 4)
        vec = (segments[:, :2]-segments[:, 2:]).astype(float)
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1.)
        if len(vec) >= 3 and np.any(np.abs(vec@vec.T) < .60):
            return None
    return "unresolved_grid"


def screen_regions(survey, rgb):
    """Only trusted candidates may vote for geometry or erase paint samples."""
    rejected, keep = [], []
    for item in survey["regions"]:
        reason = None
        if item["kind"] == "solar_panel" and (survey["source"] == "machine" or "score" in item):
            reason = panel_check(item, survey, rgb)
        if reason:
            rejected.append(dict(id=item["id"], kind=item["kind"], reason=reason))
        else:
            keep.append(item)
    return {**survey, "regions": keep}, rejected


def image_masks(survey, cars):
    size = survey["size"]
    regions = survey["regions"]
    exclude = region_mask(regions,size,{"window","door","tree","road","sign","solar_panel","exclude","shutter","pole","car"})
    for car in cars:
        if car.get("source_box"):
            x0,y0,x1,y1 = np.rint(car["source_box"]).astype(int)
            cv2.rectangle(exclude,(x0,y0),(x1,y1),1,-1)
    roofs = region_mask([{**r,"kind":"roof"} for r in survey["roofs"]],size,{"roof"})
    walls = region_mask(regions,size,{"wall"})
    return dict(exclude=exclude,roof=roofs,wall=walls)


def wall_projection(b, index, cam):
    t = np.array(b["points_3d"],float)
    i,j = index,(index+1)%4
    top = t[[i,j]]
    bot = top.copy()
    bot[:,1] = 0
    p = np.vstack([bot,top[::-1]])
    center = p.mean(axis=0)
    n = np.array(b["walls"][i]["outward_xz"])
    ray = -np.asarray(cam["r_cw"]).T@cam["t_cw"]-center
    facing = float(ray[[0,2]]@n / max(.01,np.linalg.norm(ray)))
    uv,z = project(p,cam)
    if facing<.32 or z.min()<2 or abs(cv2.contourArea(uv.astype(np.float32)))<64:
        return None
    return uv,p


def wall_frame(uv, p, cam, rgb, depth, masks):
    # Mid-wall surface probes. Roof masks, foreground objects and opening regions never vote for paint.
    sx,sy = np.meshgrid(np.linspace(.07,.93,26),np.linspace(.12,.86,13))
    pts=p[0]+sx[...,None]*(p[1]-p[0])+sy[...,None]*(p[3]-p[0])
    coords,z=project(pts,cam)
    x,y=np.rint(coords).astype(int).transpose(2,0,1)
    inside=(x>=1)&(x<rgb.shape[1]-1)&(y>=1)&(y<rgb.shape[0]-1)
    x,y=x[inside],y[inside]
    if len(x)<45:
        return {}
    keep=(masks["exclude"][y,x]==0)&(masks["roof"][y,x]==0)
    wall=masks["wall"][y,x]>0
    if wall.sum() >= .30 * len(x):
        keep &= wall
    d=depth[y,x]-z[inside]
    keep &= np.abs(d)<1.25
    if keep.sum()<max(30,.2*len(x)):
        return {}
    px=rgb[y[keep],x[keep]].astype(float)
    light=px.mean(axis=1)
    ok=(light>53)&(light<237)&(2*px[:,1]-px[:,0]-px[:,2]<13)
    if ok.sum()<30:
        return {}
    px=px[ok]
    # Exclude window shadows and retain a stable wall material cluster.
    target=np.percentile(px.mean(axis=1),64)
    px=px[np.abs(px.mean(axis=1)-target)<25]
    if len(px)<max(20,.12*len(x)):
        return {}
    col=np.median(px,axis=0)
    # Do not let deep, blue ambient shadows turn plaster blue.
    if col[2]-col[0]>9 and col.mean()<145:
        col=col.mean()+.38*(col-col.mean())
    return dict(observed_rgb=col.round(2).tolist(),wall_probe_count=len(px))


def overlay_apertures(b, ei, face, uv, length, height, rgb, found):
    """Use real openings for bay centers and widths. Retain level bands shared by all walls."""
    wall=b["walls"][ei]
    width=max(32,min(960,round(length*22)))
    rows=max(28,round(height*22))
    matrix=cv2.getPerspectiveTransform(uv.astype('float32'),np.float32([[0,rows],[width,rows],[width,0],[0,0]]))
    profile=wall_openings(b,ei,length,height)
    if not profile:
        return []
    edits=[]
    detected=[]
    for kind,poly,key in found:
        pts=np.array(poly.exterior.coords,dtype='float32').reshape(-1,1,2)
        q=cv2.perspectiveTransform(pts,matrix).reshape(-1,2)
        low,high=q.min(0),q.max(0)
        x=float((high[0]+low[0])*.5*length/width)
        y=float((1.-(high[1]+low[1])*.5/rows)*height)
        span=float((high[0]-low[0])*length/width)
        if kind=='sign' and 1.5<y<height-.25 and span>.7 and .45<x<length-.45:
            wall['observed_sign'] = dict(x=x,y=y,width=min(span,2.*min(x,length-x)-.1),id=key)
        if kind not in ('window','door') or not .35<span<3.4 or not .2<y<height-.1:
            continue
        detected.append((x,y,span,kind,key))
    # When no instance label is available use only strong, locally resolved side edges.
    patch = cv2.warpPerspective(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),matrix,(width,rows),
                                flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    out=[]
    for hole in profile:
        rec=asdict(hole)
        if hole.kind not in ("window","door"):
            out.append(rec)
            continue
        center=hole.bottom+.5*hole.height
        match=[(abs(hole.x-x)+abs(center-y),x,w,key) for x,y,w,t,key in detected
               if abs(hole.x-x)<1.05 and abs(center-y)<.92 and hole.kind==t
               and all(e["evidence"] != key for e in edits)]
        shift=0.
        reason=None
        if match:
            _,new_x,new_w,reason=min(match)
            shift=float(np.clip(new_x-hole.x,-.65,.65))
            rec['width']=round(float(np.clip(new_w,.68*hole.width,1.23*hole.width)),3)
        elif hole.kind=='window' and wall.get('wall_probe_count',0)>=40:
            left=round((hole.x-hole.width/2)*width/length)
            right=round((hole.x+hole.width/2)*width/length)
            a=round((1-(hole.bottom+hole.height*.85)/height)*rows)
            z=round((1-(hole.bottom+hole.height*.15)/height)*rows)
            if right-left>9 and z-a>=8:
                line=np.median(patch[a:z],axis=0)
                candidates=[]
                for j in range(-9,10):
                    l,r=left+j,right+j
                    if l<6 or r>=width-6:
                        continue
                    shade=np.median(line[l+2:r-2])
                    diff=min(np.median(line[l-6:l-1]),np.median(line[r+1:r+6]))-shade
                    candidates.append((diff-abs(j)*.75,j))
                if candidates and max(candidates)[0]>30:
                    shift=max(candidates)[1]*length/width
                    reason="image_edges"
        if reason:
            rec["x"]=round(float(hole.x+shift),3)
            edits.append(dict(kind=hole.kind,before=hole.x,x=rec["x"],evidence=reason))
        out.append(rec)
    if edits:
        wall['apertures']=out
        try:
            wall_openings(b,ei,length,height)
        except ValueError:
            wall.pop('apertures')
            return []
        wall["opening_evidence"]=edits
    return edits


def roof_panel(b, poly, cam):
    for plane in roof_planes(b):
        src,z=project(plane,cam)
        if z.min()<1 or len(plane)!=4:
            continue
        roof=Polygon(src).buffer(0)
        if roof.intersection(poly).area<.8*poly.area:
            continue
        a=plane[1]-plane[0]
        d=plane[-1]-plane[0]
        n=np.cross(a,d)
        if n[1]<0:
            n*=-1
        n/=np.linalg.norm(n)
        mat=cv2.getPerspectiveTransform(src.astype('float32'),np.float32([[0,0],[1,0],[1,1],[0,1]]))
        fractions=cv2.perspectiveTransform(np.float32(poly.exterior.coords).reshape(-1,1,2),mat).reshape(-1,2)
        lo,hi=np.clip(fractions.min(0),.04,.96),np.clip(fractions.max(0),.04,.96)
        physical=(hi-lo)*np.array([np.linalg.norm(a),np.linalg.norm(d)])
        if min(physical)<.45 or max(physical)>18:
            continue
        return [list(plane[0]+u*a+v*d+n*.10) for u,v in [(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])]]
    return None


def apply(buildings, links, survey, cam, rgb, depth, masks, profile):
    from reconstruct_from_photo import classify_wall_from_rgb
    regions=[(s['kind'],Polygon(s['polygon']),s['id']) for s in survey["regions"] if
             s['kind'] in ('window','door','sign','solar_panel') and s.get("score",1.)>=.34]
    index=STRtree([q[1] for q in regions])
    panels=[q for q in regions if q[0]=="solar_panel"]
    matched=set()
    summary=dict(walls_sampled=0,manual_walls=0,localized_openings=0,solar_arrays=0,signs=0)
    for b in buildings:
        row=links.get(b['id'],{})
        edited={w['edge']:w for w in row.get("facades",[])}
        for i,w in enumerate(b["walls"]):
            override=edited.get(i,{})
            if w["role"]=="party_wall":
                if override.get('openings'):
                    raise ValueError(f"Cannot cut an opening on shared wall {b['id']}:{i}")
                continue
            height=b['points_3d'][0][1]
            length=float(np.linalg.norm(np.subtract(b["footprint_xz"][i],b["footprint_xz"][(i+1)%4])))
            frame=wall_projection(b,i,cam)
            w["finish_source"]="building"
            if frame:
                uv,p=frame
                obs=wall_frame(uv,p,cam,rgb,depth,masks)
                if obs:
                    w.update(obs)
                    summary['walls_sampled']+=1
                    sw=classify_wall_from_rgb(obs['observed_rgb'])
                    if sw!="plaster_grey" or b["wall_swatch"]=="plaster_grey":
                        w['swatch']=sw
                    w["finish_source"]="local_samples"
                shape=Polygon(uv).buffer(0)
                found=[]
                for j in index.query(shape):
                    kind,poly,key=regions[j]
                    if key in matched or kind=="solar_panel":
                        continue
                    if shape.intersection(poly).area>=.78*poly.area:
                        found.append(regions[j])
                if 'openings' not in override and profile!="conservative":
                    observed=overlay_apertures(b,i,shape,uv,length,height,rgb,found)
                    summary["localized_openings"]+=len(observed)
                    matched.update(h['evidence'] for h in observed if h['evidence']!="image_edges")
                    if "observed_sign" in w:
                        matched.add(w['observed_sign']['id'])
                        summary['signs']+=1
            if 'swatch' in override or 'wall_swatch' in row:
                w['swatch']=override.get('swatch',row.get('wall_swatch'))
                w['finish_source']="reviewed"
                w.pop("observed_rgb",None)
            if 'openings' in override:
                # Preserve measured sills. GLB acceptance groups overlapping vertical intervals.
                w['apertures']=[dict(kind=o['kind'], x=o['x'],bottom=o['sill'],width=o['width'],height=o['height'],
                                     depth={"door":.19,"window":.145,"shutter":.15}[o['kind']]) for o in override['openings']]
                w['opening_evidence']="reviewed"
                wall_openings(b,i,length,height)
                summary["manual_walls"]+=1
        for _,poly,key in panels:
            if key in matched:
                continue
            corners=roof_panel(b,poly,cam)
            if corners is not None:
                matched.add(key)
                b.setdefault("solar_arrays",[]).append(dict(id=key,corners=corners))
                summary["solar_arrays"]+=1
    summary['unmatched_regions']=[key for _,_,key in regions if key not in matched]
    return summary
