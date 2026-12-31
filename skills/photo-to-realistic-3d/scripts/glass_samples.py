"""Recover coarse pane tones from independent measurements, without imprinting a reflection."""
from __future__ import annotations

from itertools import combinations
import numpy as np

from facade_scan import PAD,PPM
from revisit_frames import transoms,upright_divisions


def tone(samples):
    """Reject transient highlights and strong view-dependent colour changes."""
    if len(samples)<2:
        return None
    choices=[]
    for seed in samples:
        accepted=[p for p in samples if max(abs(p["color"]-seed["color"]))<26.]
        if len(accepted)<2 or len(accepted)<.53*len(samples):
            continue
        gap=max(np.linalg.norm(a["eye"]-b["eye"]) for a,b in combinations(accepted,2))
        if gap<.65:
            continue
        observed=np.stack([p["color"]for p in accepted])
        median=np.median(observed,axis=0)
        mad=float(np.median(abs(observed-median).max(axis=1)))
        if mad>13.:
            continue
        choices.append(((len(accepted),-mad,gap),accepted,median))
    if not choices:
        return None
    (_,_,gap),chosen,median=max(choices,key=lambda t:t[0])
    # Compare with siding photographed under the same illumination. Values
    # describe apparent lightness, not measured transmission or indoor decor.
    reflect=np.median([p["ratio"]for p in chosen])
    norm=np.median([p["relative"] for p in chosen],axis=0)
    if reflect<.35:
        material="Ink"
    elif reflect<.54:
        material="Deep"
    elif norm[1]>norm[0]+.085 and norm[1]>=norm[2]-.04:
        material="Jade"
    elif reflect<.71:
        material="Smoke"
    elif reflect<.86:
        material="Mist"
    else:
        material="Pearl"
    return dict(material=material,ref_ratio=round(float(reflect),3),
                median_rgb=median.round(1).tolist(),gap_m=round(float(gap),3),
                witnesses=[dict(camera=p["camera"],pixels=p["distinct"],
                                rgb=p["color"].round(1).tolist())for p in chosen])


def extract(op,patches,light,columns,*,head=False):
    out=[]
    low,high=(.54,.89) if head else (.18,.78)
    y0=PAD+round((op["bottom"]+low*op["height"])*PPM)
    y1=PAD+round((op["bottom"]+high*op["height"])*PPM)
    pitch=op["width"]/columns
    start=op["x"]-.5*op["width"]
    for j in range(columns):
        xa=PAD+round((start+pitch*(j+.22))*PPM)
        xb=PAD+round((start+pitch*(j+.78))*PPM)
        if xb-xa<5 or y1-y0<8:
            return []
        readings=[]
        for p in patches:
            if p.facing<.44 or p.quality<6.8 or p.behind is None:
                continue
            sl=np.s_[y0:y1,xa:xb]
            valid=p.valid[sl]&~p.blocked[sl]&(abs(p.behind[sl])<.48)
            if valid.size<38 or valid.mean()<.46:
                continue
            pixels=p.color[sl][valid]
            count=len(np.unique(np.rint(p.uv[sl][valid]),axis=0))
            if count<24 or np.mean(pixels.max(axis=1)>251)>.27:
                continue
            rgb=np.median(pixels,axis=0)
            if np.ptp(rgb)>95. or np.ptp(np.percentile(pixels.mean(axis=1),[19,81]))>71.:
                continue
            readings.append(dict(camera=p.camera,color=rgb,ratio=rgb.mean()/light.mean(),
                            relative=rgb/np.maximum(35.,light),distinct=count,eye=p.eye))
        pane=tone(readings)
        if not pane:
            return []
        out.append(pane)
    return out


def locate(b,i,patches):
    w=b["walls"][i]
    light=w.get("field_paint")
    if (not light or w.get("opening_evidence")=="reviewed" or w.get("finish_source")=="reviewed"
            or w.get("registered_openings") or w.get("role")=="party_wall"):
        return []
    patches=list({p.camera:p for p in patches}.values())
    candidates=list(w.get("stereo_openings",()))
    candidates.extend(w.get("occluded_heads",()))
    for f in b.get("revisit_structures",()):
        if f["kind"]=="lower_landing" and f["edge"]==i and f.get("low_window"):
            candidates.append(f["low_window"])
    frames=[]
    for group in candidates:
        op=group["opening"]
        if (op["kind"]!="window" or group.get("bright_panes") or op not in w.get("apertures",())):
            continue
        head=group.get("evidence")=="repeated_head"
        uprights=None if head else upright_divisions(op,patches)
        cols=group.get("divisions") or (uprights or {}).get("panes") or (2 if group.get("panes") else 1)
        if cols==1 and op["width"]>1.68:
            continue
        valid={row["camera"] for row in group["observations"]} if head else set()
        sources=[p for p in patches if p.camera in valid] if head else patches
        panes=extract(op,sources,np.array(light["median_rgb"],float),cols,head=head)
        if len(panes)!=cols:
            continue
        frames.append(dict(opening=op,pane_tones=panes,columns=cols,lines=uprights,
                           transoms=[] if head else transoms(op,patches),inferred=["transmission","seals","interior"]))
        if head:
            frames[-1].update(sampled="upper_strip",inferred=["sill","lower_glass","transmission","seals","interior"])
    return frames


def register(buildings,fields,*,verify=False):
    summary=[]
    for b in buildings:
        for i,w in enumerate(b["walls"]):
            groups=locate(b,i,fields.get((b["id"],i),()))
            if verify and w.get("measured_lights",[])!=groups:
                raise ValueError("Pane tones differ from the calibrated observations")
            if groups and not verify:
                w["measured_lights"]=groups
            for g in groups:
                summary.append(dict(building=b["id"],edge=i,opening=g["opening"],
                    tones=[q["material"] for q in g["pane_tones"]],panes=g["columns"],
                    transoms=len(g["transoms"])))
    return summary
