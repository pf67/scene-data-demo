"""Sparse geometric leaf litter on supported warm ground cells.

The survey constrains the area and density, not the position of a fallen leaf.
Use the actual exported ground surface for support, including the local slopes.
"""
from __future__ import annotations
import math
import random


def positions(data):
    rng=random.Random(44801)
    x0,z0=data["base"]
    remaining=5000
    for x,z,h,r,g,b,warm,contrast,views in data["cells"]:
        if len(views)<3 or warm<=.1 or contrast<7 or g<b+9:
            continue
        count=min(remaining,round(min(13.,warm*10.+contrast*.07)))
        for _ in range(count):
            xx=x0+x+rng.uniform(.09,.91)
            zz=z0+z+rng.uniform(.09,.91)
            az=rng.random()*2.*math.pi
            radius=rng.uniform(.032,.079)
            tone=rng.choices(("Ochre","Russet","Umber","Straw"),weights=(4.,2.,3.,2.))[0]
            yield tone,xx,zz,az,radius
        remaining-=count
        if remaining<=0:
            break


def litter(data,ground,collection,material,finalize):
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    colors={"Ochre":(.385,.196,.057),"Russet":(.227,.075,.019),
            "Umber":(.106,.065,.027),"Straw":(.48,.32,.118)}
    mesh=ground.data
    bvh=BVHTree.FromPolygons([v.co for v in mesh.vertices],[list(p.vertices) for p in mesh.polygons])
    parts={}
    for tone,x,z,yaw,length in positions(data):
        hit,n,_,_=bvh.ray_cast((x,-z,5.),(0.,0.,-1.),7.)
        if hit is None or n.z<.96:
            continue
        direction=Vector((math.cos(yaw),math.sin(yaw),0.))
        direction=(direction-n*direction.dot(n)).normalized()
        side=n.cross(direction)
        # The centre crease sits on the ground. The lobes curl at the edges.
        coords=[(-1.,0.,.092),(-.43,.45,.11),(.23,.64,.17),(.33,.26,.08),
                (1.,.0,.18),(.27,-.25,.065),(.20,-.53,.15),(-.5,-.41,.11)]
        if tone not in parts:
            parts[tone]=bmesh.new()
        bm=parts[tone]
        middle=bm.verts.new(hit+.0008*n)
        rim=[bm.verts.new(hit+length*(t*direction+k*side+h*n)) for t,k,h in coords]
        for j,v in enumerate(rim):
            bm.faces.new([middle,v,rim[j-1]])
    for name,bm in parts.items():
        mat=material("Litter_"+name,base_color=(*colors[name],1.),roughness=.81,
                     specular=.23,double_sided=True)
        finalize("Detail_LeafLitter_"+name,bm,mat,collection,force_up_normals=True)
