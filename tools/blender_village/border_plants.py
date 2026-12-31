"""Branching three-dimensional foliage for small, repeatedly observed foreground volumes."""
from __future__ import annotations
import math
import random
import numpy as np


def shoots(row, add, beam):
    """Generate closed, folded leaves around scaffold branches within a measured crown."""
    rng=random.Random(f'{row["edge"]}/{row["x"]:.4f}/screen')
    x=row["x"]
    width=row["width"]
    height=row["top"]-row["grade"]
    radius=min(width*.43,row["front"]*.412)
    z=row["front"]-radius-.056
    base=row["grade"]
    root=np.array([x,base-.206,z])
    fork=np.array([x-.021,base+height*.27,z+.016])
    beam("Stalk",root,fork,.071)
    size=np.array([width*.467,height*.425,radius])
    mid=np.array([x,base+.537*height,z])
    shades=("Sage","Chlorophyll","Juniper") if row["colour"]=="green" else ("Bronze","Russet","Juniper")
    face=[(0,1,4),(1,2,4),(2,3,4),(3,0,4),(0,5,1),(1,5,2),(2,5,3),(3,5,0)]
    count=max(36,min(92,round(width*height*24)))
    def heading(a,y):
        rad=math.sqrt(max(0.,1.-y*y))
        return np.array([rad*math.cos(a),y,rad*math.sin(a)])
    for j in range(count):
        yaw=j*math.pi*(3.-math.sqrt(5.))
        rise=-.94+1.91*(j+.5)/count
        direction=heading(yaw,rise)
        tip=mid+size*direction*rng.uniform(.68,.96)
        elbow=fork+.43*(tip-fork)+np.array([rng.uniform(-.055,.055),-.045,.012])
        beam("Stalk",fork,elbow,.018)
        beam("Stalk",elbow,tip,.009)
        for k in range(23):
            a=yaw+k*2.4+rng.uniform(-.17,.17)
            y=rng.uniform(-.73,.91)
            d=heading(a,y)
            centre=tip+size*d*rng.uniform(.04,.246)
            centre[2]=max(.104,min(row["front"]-.044,centre[2]))
            centre[1]=min(row["top"]-.04,max(base+.04,centre[1]))
            along=heading(a,.52*y+.27)
            side=np.array([-math.sin(a),0.,math.cos(a)])
            up=np.cross(side,along)
            r=rng.uniform(.039,.079)
            t=centre+.059*r*up
            leaf=[centre-r*along,centre-.12*r*along+r*.57*side+r*.17*up,centre+r*along,
                  centre-.21*r*along-.49*r*side+r*.08*up,t+.042*r*up,t-.093*r*up]
            color=shades[(j+k)%3] if rng.random()<.27 else rng.choice(shades[:2])
            add(color,leaf,face)
