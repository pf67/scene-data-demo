"""Recognise continuous roofing where two measured sections meet across a narrow setback."""
from __future__ import annotations
from itertools import combinations

import numpy as np

from stereo_envelope import frame


def joint(b, screen, buildings, observations):
    if not screen or screen.get("kind")!="party_screen":
        return None
    neighbor = next((p for p in buildings if p["id"]==screen["neighbor"]),None)
    if not neighbor or neighbor.get("hip_insets_m") or neighbor.get("roof_xz") or b.get("roof_xz"):
        return None
    sign=screen["direction"]
    i=screen["edge"]
    end=(i+1 if sign>0 else i-1)%4
    if b["walls"][end]["role"]!="party_wall" or b["ridge_axis"]!=i%2:
        return None
    a,u,n,length=frame(b,i)
    origin=a+screen["corner"]*u
    inward=frame(b,end)[3]
    corners=(np.array(neighbor["footprint_xz"])-origin)@np.stack([sign*u,-n]).T
    j=int(np.argmin(np.linalg.norm(corners,axis=1)))
    k=int(np.argmin(np.linalg.norm(corners-[0.,inward],axis=1)))
    if (j-k)%4 not in (1,3):
        return None
    edge=j if (j+1)%4==k else k
    if neighbor["walls"][edge]["role"]!="party_wall" or neighbor["ridge_axis"]==edge%2:
        return None
    p,q=corners[[j,k]]
    if (not .18<min(p[0],q[0])<=max(p[0],q[0])<.99 or abs(p[1])>.31 or
            abs(q[1]-inward)>.56 or abs(p[0]-q[0])>.47 or
            not b["height_m"]+.6<neighbor["height_m"]<b["height_m"]+2.8):
        return None
    pitch=neighbor["ridge_rise"]/(.5*np.linalg.norm(q-p))
    if not .24<pitch<1.1:
        return None
    accepted=[]
    for r in observations:
        # Height is evaluated on the two competing planes independently.
        # No inference through a visible aisle or a foreground tree.
        gap=-r["x"]
        d=-r["d"]
        z=r["y"]
        zone=((gap>.036)&(gap<np.interp(d,[p[1],q[1]],[p[0],q[0]])-.032)&
              (d>.28)&(d<min(3.81,.36*inward)))
        if zone.sum()<64:
            continue
        upper=abs(z-neighbor["height_m"]-pitch*(d-p[1]))
        lower=abs(z-b["height_m"]-2.*d*b["ridge_rise"]/inward)
        support=zone&(upper<.35)
        if (support.sum()<62 or support.sum()<.62*zone.sum() or
                np.ptp(np.percentile(d[support],[6,94]))<1.62 or
                np.ptp(np.percentile(gap[support],[7,93]))<.38*p[0] or
                np.median(upper[zone])>.245 or np.median(lower[zone])<.78):
            continue
        accepted.append(dict(camera=r["cam"],points=int(support.sum()),
                gap_span=round(float(np.ptp(np.percentile(gap[support],[7,93]))),3),
                upper_error_m=round(float(np.median(upper[zone])),3),
                lower_error_m=round(float(np.median(lower[zone])),3)))
    if (len({t["camera"]for t in accepted})<4 or
            len({t["camera"].startswith("revisit_") for t in accepted})!=2):
        return None
    eyes=[r["eye"] for r in observations if any(t["camera"]==r["cam"] for t in accepted)]
    span=max(np.linalg.norm(c-d) for c,d in combinations(eyes,2))
    if span<2.:
        return None
    return dict(boundary=corners[[j,k]].round(4).tolist(),eave=neighbor["height_m"],
                rise=neighbor["ridge_rise"],witnesses=accepted,span_m=round(float(span),3),
                inferred=["seam_width","flashing","far_pitch","hidden_party_wall"])
