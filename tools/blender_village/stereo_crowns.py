"""Deterministic branching within a fitted crown envelope. No camera-facing billboards."""
from __future__ import annotations

import math
import random
import numpy as np


def crown_groups(plant):
    """Return a main enclosed crown and smaller branch-end volumes in physical space."""
    x,z=plant["xz"]
    h,r=plant["height_m"],plant["radius_m"]
    source=plant.get("occlusion_profile") or {}
    sparse=source.get("open_fraction",.44 if plant.get("canopy_palette")=="gold" else .18)
    randomizer=random.Random(f"crown/{x:.4f}/{z:.4f}")
    seasonal=plant.get("canopy_palette")=="gold"
    narrow=plant["species"]=="poplar"
    # Measured rays include holes between individual leaves. Preserve projected
    # crown area when translating that fraction into gaps between whole branches.
    openness=min(.77,max(.02,sparse*.58+(.12 if seasonal else .05)))
    def radius(theta):
        sector=int(math.floor(((theta+math.pi)%(2*math.pi))*6/math.pi))%12
        section=source.get("direction_scale",[None]*12)[sector]
        return .58+.42*float(section) if section is not None else .975
    base=.23 if narrow else .32
    length=h*(1.-base)
    core_radius=r*max(.30,.68-.43*openness)
    core_radius=min(.82*r,max(.30,core_radius))
    # A dark inner crown remains a closed volume. Outer lobes do not depend
    # on the viewer's direction. Sparse autumn crowns leave longer visible limbs.
    core=dict(center=[x,h-length*.47,z],radius=core_radius,vertical=length*(.45-.16*openness),
              angle=0.,branch=None)
    groups=[]
    phase=randomizer.random()*math.tau
    n=int(np.clip(14.+3.5*r+2.*length-11.*openness,13,43))
    for i in range(n):
        theta=phase+i*2.399963+randomizer.uniform(-.32,.32)
        t=.13+.83*(i+randomizer.uniform(.13,.87))/n
        off=radius(theta)*r
        profile=math.sin(math.pi*t)**.53
        if narrow:
            profile*=1.-t*.34
        dist=off*profile*randomizer.uniform(.52,.81)
        y=h-length+t*length
        rad=min(r*.99-dist,off*randomizer.uniform(.32,.46)*(1.-.52*openness))
        rad=max(.06,rad)
        dy=min(h-y-.012,length*randomizer.uniform(.15,.245)*(1.-.46*openness),1.82*rad)
        dx=math.cos(theta)*dist
        dz=math.sin(theta)*dist
        start=h*(base-.13)+.57*t*length
        bend=randomizer.uniform(-.22,.22)
        branch=[[x,start,z],[x+.45*dx-dz*bend,start+.51*(y-start),z+.45*dz+dx*bend],[x+dx,y,z+dz]]
        groups.append(dict(center=branch[-1],radius=rad,vertical=dy,angle=theta,branch=branch))
    return core,groups


def lobe_vertices(group,seed,large=False):
    """A closed, irregular, layered volume with one shared axis and a very small top cap."""
    rng=random.Random(seed)
    center=np.asarray(group["center"],float)
    r=group["radius"]
    y=group["vertical"]
    layers=(.16,.35,.54,.73,.89) if large else (.23,.53,.78)
    n=11 if large else 7
    vertices=[center-[0.,y,0.],center+[0.,y,0.]]
    for j,t in enumerate(layers):
        for k in range(n):
            theta=group["angle"]+(k+j*.38)*math.tau/n
            radius=r*min(.99,math.sin(t*math.pi)**.43*rng.uniform(.52,1.18))
            dy=y*(2.*t-1.+rng.uniform(-.12,.12))
            vertices.append(center+[radius*math.cos(theta),dy,radius*math.sin(theta)])
    faces=[]
    for k in range(n):
        left,right=k+2,(k+1)%n+2
        faces.append((0,left,right))
        for j in range(1,len(layers)):
            faces.append((right,left,left+n,right+n))
            left+=n
            right+=n
        faces.append((right,left,1))
    return vertices,faces
