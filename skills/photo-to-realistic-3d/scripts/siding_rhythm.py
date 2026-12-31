"""Find repeated cladding joints in metric wall space, rejecting isolated trim edges."""
from __future__ import annotations

import cv2
import numpy as np

from facade_scan import PAD, PPM
from stereo_envelope import frame
from wall_fusion import clean, support_area


def profile(patch,mask,axis):
    """Look for variations that are coherent across (not along) the panel seams."""
    if patch.facing<.30 or patch.uv is None or min(patch.gray.shape)<72:
        return
    dim=1 if axis=="vertical" else 0
    delta=np.linalg.norm(np.gradient(patch.uv.astype(np.float32),axis=dim),axis=-1)
    if mask.sum()<450:
        return
    resolution=float(np.median(delta[mask])*PPM)
    if resolution<11.:
        return
    values=patch.gray if dim==0 else patch.gray.T
    safe=cv2.erode((mask if dim==0 else mask.T).astype(np.uint8),np.ones((5,3),np.uint8)).astype(bool)
    n=safe.sum(axis=1)
    if safe.sum()<315 or np.count_nonzero(n>7)<27:
        return
    y=values.astype(np.float32)
    residual=np.clip(y-cv2.GaussianBlur(y,(5,11),1.,sigmaY=1.73),-8,8)
    seq=np.sum(safe*residual,axis=1)/np.sqrt(np.maximum(10,n))
    length=256 if len(seq)<=256 else 2**int(np.ceil(np.log2(len(seq))))
    spectrum=np.abs(np.fft.rfft(seq,length))
    freqs=np.fft.rfftfreq(length,d=1./PPM)
    band=(freqs>2.5)&(freqs<min(8.45,resolution*.44))
    if band.sum()<10:
        return
    peak=np.flatnonzero(band)[np.argmax(spectrum[band])]
    ratio=float(spectrum[peak]/max(np.mean(spectrum[band]),1e-5))
    pitch=1./freqs[peak]
    if not .124<pitch<.325 or ratio<2.5 or pitch*resolution<2.35:
        return
    return dict(camera=patch.camera,pitch=round(float(pitch),5),strength=round(ratio,3),
                pixels=int(safe.sum()),resolution=round(resolution,2)),seq


def spacing(views):
    """A single image or a peak with no repeated rows cannot establish a finish."""
    if len(views)<3:
        return
    votes=list(views.values())
    coherent=max(([p for p in votes if abs(p[0]["pitch"]/t[0]["pitch"]-1)<.035]for t in votes),
                 key=lambda group:(len(group),sum(x[0]["strength"] for x in group)))
    if len(coherent)<3 or max(q[0]["strength"]for q in coherent)<3.1:
        return
    pitch=float(np.median([q[0]["pitch"]for q in coherent]))
    eyes=np.asarray([q[2] for q in coherent])
    baseline=float(np.max(np.linalg.norm(eyes[:,None,:]-eyes,axis=-1)))
    if baseline<2.8:
        return
    offsets=[]
    for vote,seq,eye in coherent:
        harmonic=np.sum(seq*np.exp(-2j*np.pi*(np.arange(len(seq))-PAD)/(PPM*pitch)))
        offsets.append(-np.conjugate(harmonic)/max(.00001,abs(harmonic)))
    center=np.mean(offsets)
    phase=float((np.angle(center)/(2*np.pi))%1.*pitch)
    return dict(pitch_m=round(pitch,5),offset_m=round(phase,5),coherence=round(float(abs(center)),4),
                baseline_m=round(baseline,3),observations=[p[0]for p in coherent])


def measure(b,i,plane,patches):
    w=b["walls"][i]
    if (len(patches)<3 or w.get("role")=="party_wall" or i==b.get("return_edge")
            or not w.get("field_paint") or w.get("opening_evidence")=="reviewed"
            or w.get("finish_source")=="reviewed" or w.get("swatch","").startswith("red_brick")):
        return
    ref,_=support_area(b,i,plane,patches[0].gray.shape)
    candidates=[]
    for p in patches:
        mask=clean(p,ref)
        if mask.sum()>=450:
            candidates.append((p,mask))
    if len(candidates)<3:
        return
    length=frame(b,i)[3]
    choices=[]
    slices=[(0,ref.shape[1])]
    if length>14.:
        slices.extend((start,start+175)for start in range(0,ref.shape[1]-96,145))
    for lo,hi in slices:
        for axis in ("horizontal","vertical"):
            votes={}
            for p,mask in candidates:
                active=mask.copy()
                active[:,:lo]=False
                active[:,hi:]=False
                prof=profile(p,active,axis)
                if prof:
                    votes[p.camera]=(*prof,p.eye)
            match=spacing(votes)
            if not match:
                continue
            quality=np.mean([v["strength"] for v in match["observations"]])
            if quality<2.78 or match["coherence"]<.56 and quality<4.2:
                continue
            start=max(0.,(lo-PAD)/PPM)
            end=min(length,(hi-PAD)/PPM)
            choices.append((quality,dict(axis=axis,start=round(start,3),end=round(end,3),**match)))
    if not choices:
        return
    # A short local signal must not cover a long wall. Merge only contiguous
    # estimates in phase. Never tile trim over a window or across the step.
    choices.sort(key=lambda item:-(item[1]["end"]-item[1]["start"])*min(6.,item[0]))
    peak,record=choices[0]
    for score,other in choices[1:]:
        if (other["axis"]!=record["axis"] or abs(other["pitch_m"]/record["pitch_m"]-1.)>.04 or
                other["end"]<record["start"] or other["start"]>record["end"] or
                abs(np.sin(np.pi*(other["offset_m"]-record["offset_m"])/record["pitch_m"]))>.70):
            continue
        if other["start"]<record["start"] or other["end"]>record["end"]:
            record.setdefault("adjacent",[]).append(other)
            record.update(start=min(record["start"],other["start"]),end=max(record["end"],other["end"]))
    return dict(kind="panel_ribs",edge=i,**record,
                inferred=["profile","material","depth","individual_starts","extrapolation_between_observations"])


def register(buildings,layout,fields,*,verify=False):
    result=[]
    for b in buildings:
        bid=b["id"]
        for i,w in enumerate(b["walls"]):
            plane=layout.get(bid,{}).get("planes",{}).get(str(i),{})
            record=measure(b,i,plane,fields.get((bid,i),()))
            if verify and w.get("panel_ribs")!=record:
                raise ValueError("Uncorroborated regular panel relief on "+bid)
            if not record:
                continue
            if not verify:
                w["panel_ribs"]=record
            result.append(dict(building=bid,**record))
    return result
