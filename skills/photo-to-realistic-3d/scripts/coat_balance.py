"""Relative reflectance of light rendered walls under sun and blue skylight.

The two robust references describe this capture, not a known exposure or a
light meter. Preserve the provenance of borrowed finishes. A palette transfer
never creates a new area of local observation.
"""
from __future__ import annotations
import numpy as np


def observations(buildings):
    for b in buildings:
        for edge,wall in enumerate(b["walls"]):
            p=wall.get("field_paint")
            if (not p or wall.get("finish_source")=="reviewed" or
                    wall.get("opening_evidence")=="reviewed" or
                    not wall["swatch"].startswith("plaster_") or wall["role"]=="party_wall"):
                continue
            color=np.array(p["median_rgb"],float)
            if (p["kind"]=="sunlit" and 186.<color.mean()<252. and np.ptp(color)<36.
                    or p["kind"]=="shade" and 55.<color.mean()<139. and 0<color[2]-color[0]<61.):
                yield b["id"],edge,p["kind"],color


def calibrate(buildings,*,light_finish=False):
    anchors=list(observations(buildings))
    refs={}
    for kind in ("sunlit","shade"):
        group=[(k,c)for k,_,q,c in anchors if q==kind]
        if len({k for k,_ in group})<2:
            return None
        # Every property has one vote, regardless of area or camera count.
        values=np.array([np.median([v for name,v in group if name==key],axis=0)
                         for key in sorted({k for k,_ in group})])
        refs[kind]=np.median(values,axis=0)
    if not 1.5<refs["sunlit"].mean()/refs["shade"].mean()<4.9:
        return None
    rows=[]
    for b in buildings:
        bid=b["id"]
        supported={}
        for key,i,kind,c in anchors:
            if key!=bid:
                continue
            # Anchor diffuse light siding below white. Compress high-frequency
            # exposure variation in the shade so it cannot become a baked shadow.
            ref=refs[kind]
            if kind=="sunlit":
                scale=float(np.clip((233. if light_finish else 219.)/ref.mean(),.78,1.05))
                target=c*scale
            else:
                ratio=c/ref
                neutral=float(np.median(ratio))
                target=(214. if light_finish else 202.)*np.clip(neutral,.70,1.20)**.54
                target=target*(1.+.32*np.clip(ratio/neutral-1.,-.28,.28))
            supported[i]=np.clip(target,150.,244. if light_finish else 231.)
        if not supported:
            continue
        for i,w in enumerate(b["walls"]):
            if (w["role"]=="party_wall" or w.get("finish_source")=="reviewed" or
                    w.get("opening_evidence")=="reviewed" or not w["swatch"].startswith("plaster_")):
                continue
            if i in supported:
                color=supported[i]
                src=[i]
                mode="measured"
            else:
                donor=[j for j in supported if b["walls"][j]["swatch"]==w["swatch"]]
                if not donor:
                    # A lit facade and a shaded one can both be a light finish.
                    # Only infer this for an automatic default without a competing
                    # local observation, or a corroborated neutral family hint.
                    if w.get("finish_source")!="building" or w.get("field_paint"):
                        continue
                    donor=list(supported)
                color=np.median([supported[j]for j in donor],axis=0)
                src=donor
                mode="same_building"
            rows.append(dict(building=bid,edge=i,from_edges=src,source=mode,
                target_rgb=color.round(2).tolist()))
    return dict(method="paired_daylight",assumed="diffuse white reference under unknown exposure",
                references={k:v.round(2).tolist() for k,v in refs.items()},assignments=rows)


def transfers(buildings,layout):
    """Only a measured extension with compatible geometry can borrow roof courses."""
    by_id={b["id"]:b for b in buildings}
    result={}
    for b in buildings:
        bid=b["id"]
        wing=layout.get(bid,{}).get("wing_growth")
        if not wing or b.get("roof_material_fit") or b.get("roof_swatch")!="slate_roof":
            continue
        adj=by_id[wing["neighbour"]]
        fit=adj.get("roof_material_fit")
        if not fit or adj.get("roof_swatch")!=b["roof_swatch"] or not fit.get("median_rgb"):
            continue
        base=np.asarray(b["observed_roof_rgb"],float)
        nearby=np.asarray(fit["median_rgb"],float)
        if (not 80.<base.mean()<181. or np.ptp(base)>38.
                or np.abs(base-base.mean()-(nearby-nearby.mean())).max()>15.
                or np.abs(nearby.mean()-base.mean())>46.):
            continue
        result[bid]=dict(method="adjoining_wing",donor=adj["id"],pitch_m=fit["pitch_m"],
                median_rgb=(.56*nearby+.44*base).round(2).tolist(),inferred=True)
    return result

