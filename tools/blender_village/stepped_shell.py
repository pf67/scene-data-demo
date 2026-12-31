"""A watertight two-level roof with a hipped lower end, shared by exporter and verifier."""
from __future__ import annotations

import numpy as np


def step_for(b):
    return next((f["roof_fit"] for f in b.get("revisit_structures",()) if f["kind"]=="lower_landing"),None)


def geometry(b):
    """All facets share boundary vertices, including the lower and upper soffits.

    The 80 mm flashing return creates four continuous connecting faces. It avoids
    coincident soffit faces or a pinched edge where a wall meets the lower roof.
    """
    fit=step_for(b)
    i=fit["edge"]
    seq=[(i+k)%4 for k in (0,1,2,3) if fit["sign"]<0] or [(i+1-k)%4 for k in range(4)]
    inner=np.array(b["points_3d"],dtype=float)
    outer=inner.copy()
    outer[:,::2]=b["roof_xz"]
    high=float(b["height_m"])
    low=float(fit["low_m"])
    direction=inner[seq[1]]-inner[seq[0]]
    length=np.linalg.norm(direction)
    direction/=length
    if not (2.05<low<high-.45 and 3.2<fit["break_m"]<length-2.8):
        raise ValueError("Unusable roof transition")
    def track(ring,first,last):
        a,c=ring[seq[first]],ring[seq[last]]
        denom=(c-a)@direction
        u=(a-inner[seq[0]])@direction
        pts=np.array([a,a+(c-a)*((fit["break_m"]-.04-u)/denom),
                      a+(c-a)*((fit["break_m"]+.04-u)/denom),c])
        pts[:2,1]=low
        return pts
    # Each rail runs in order, from the low end, through the step, to the high end.
    p,q=track(inner,0,1),track(inner,3,2)
    a,c=track(outer,0,1),track(outer,3,2)
    ridge=(a+c)*.5
    ridge[:,1]+=b["ridge_rise"]
    axis=ridge[1]-ridge[0]
    if np.linalg.norm(axis)<fit["hip_m"]+.28:
        raise ValueError("Hip overrun at roof junction")
    ridge[0]+=axis/np.linalg.norm(axis)*fit["hip_m"]
    end_edge=(i+3 if fit["sign"]<0 else i+1)%4
    across=(i+2)%4
    walls={i:p,across:q,end_edge:np.array([p[0],q[0]]),(end_edge+2)%4:np.array([p[3],q[3]])}
    for k,rim in walls.items():
        if np.linalg.norm(rim[-1,::2]-inner[k,::2]) < np.linalg.norm(rim[0,::2]-inner[k,::2]):
            walls[k]=rim[::-1]
    ridge_dir=b["ridge_axis"]
    sl0=0 if i==ridge_dir else 1
    end_low=0 if end_edge==(ridge_dir+3)%4 else 1
    surfaces=[]
    def add(role,name,vs):
        surfaces.append((role,name,np.array(vs)))
    for j in range(3):
        for rail,tops,sl in ((a,p,sl0),(c,q,1-sl0)):
            add("soffit","bottom",[tops[j],rail[j],rail[j+1],tops[j+1]])
            if j==1:
                add("flashing","wall_"+str(end_edge),[rail[j],rail[j+1],ridge[j+1],ridge[j]])
            else:
                add("pitch","roof_"+str(sl),[rail[j],rail[j+1],ridge[j+1],ridge[j]])
    for k in (0,3):
        add("soffit","bottom",[p[k],a[k],c[k],q[k]])
    add("hip","roof_"+str(sl0),[a[0],c[0],ridge[0]])
    add("gable","gable_"+str(1-end_low),[a[3],c[3],ridge[3]])
    return dict(walls=walls,surfaces=surfaces,rails={i:a,across:c},end=end_edge,
                ridge=ridge,hip_corners=np.array([a[0],c[0]]))


def wall_profile(b,edge,geo):
    points=np.array(b["points_3d"])
    base=points[edge].copy()
    u=points[(edge+1)%4]-base
    length=np.linalg.norm(u)
    u/=length
    return [(0.,0.),(length,0.)]+[(float((p-base)@u),float(p[1])) for p in geo["walls"][edge][::-1]]


def keep_opening(b,edge,o,geo):
    profile=wall_profile(b,edge,geo)
    for shift in (-1.,1.):
        x=o.x+shift*(.5*o.width+.14)
        top=np.interp(x,*np.array(profile[2:][::-1]).T)
        if o.bottom+o.height>top-.15:
            return False
    return True


def fascia(b,geo):
    """Follow the complete outline with one continuous overhang, including both steps."""
    i=step_for(b)["edge"]
    a,c=geo["rails"][i],geo["rails"][(i+2)%4]
    end=geo["end"]
    high=(end+2)%4
    axis=a[-1]-a[0]
    axis[1]=0.
    axis/=np.linalg.norm(axis)
    across=c[0]-a[0]
    across/=np.linalg.norm(across)
    width=np.asarray(b.get("eave_factors",[1.]*4),float)*.29
    def outside(rail,normal,edge):
        delta=width[edge]*(normal-np.array([0.,.39,0.]))
        result=rail+delta
        result[0]-=axis*width[end]
        result[3]+=axis*width[high]
        return result
    left,right=outside(a,-across,i),outside(c,across,(i+2)%4)
    top=geo["ridge"][-1]
    inner=np.vstack([a,top,c[::-1]])
    outer=np.vstack([left,top+axis*width[high],right[::-1]])
    return inner,outer


def default_row(b,edge,items,geo):
    """Borrow the directly measured lower-storey band for templated windows only."""
    from dataclasses import replace
    fit=step_for(b)
    wall=b["walls"][fit["edge"]]
    measured=[g["opening"] for g in wall.get("stereo_openings",())
              if g["opening"]["kind"]=="window" and
              g["opening"]["bottom"]+g["opening"]["height"]<b["height_m"]*.58]
    band=None
    if len(measured)>=2:
        low,high=np.median([[o["bottom"],o["bottom"]+o["height"]]for o in measured],axis=0)
        if (high-low>=.65 and high<fit["low_m"]-.18 and
                np.ptp([o["bottom"]for o in measured])<.45):
            band=round(float(low),3),round(float(high-low),3)
    result=[]
    for op in items:
        if band and op.kind=="window" and op.bottom+op.height<b["height_m"]*.58:
            op=replace(op,bottom=band[0],height=band[1])
        if keep_opening(b,edge,op,geo):
            result.append(op)
    return result


def check(geo,mesh):
    """Confirm entire roof facets in GLB space, including the end and the vertical junction."""
    from scipy.spatial import cKDTree
    corners=[p for w in geo["walls"].values() for p in w]
    tree=cKDTree(mesh.reshape(-1,3))
    if tree.query(corners)[0].max()>.003:
        raise ValueError("Missing wall steps in exported building")
    for role,_,face in geo["surfaces"]:
        hit=np.linalg.norm(mesh[:,:,None,:]-face[None,None,:,:],axis=-1)
        candidates=mesh[np.max(np.min(hit,axis=2),axis=1)<.003]
        if len(candidates)!=len(face)-2 or (tree.query(face)[0]>.003).any():
            raise ValueError("Missing face in stepped roof: "+role)
        def area(tris):
            return np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1).sum()*.5
        fan=np.array([[face[0],face[k-1],face[k]] for k in range(2,len(face))])
        if abs(area(candidates)-area(fan))>max(.003,.0006*area(fan)):
            raise ValueError("Incorrect extent on stepped "+role)


def replace_template(mesh,b,geo,faces,uv_layer,world_to_blender):
    """Retain the calibrated atlas (roof coordinates follow plan, walls follow elevation)."""
    import bmesh
    from mathutils import Vector
    charts={}
    roofs=gables=0
    for face,pts,role,_,usage,_,edge in faces:
        if role=="bottom" and usage=="soffit":
            continue
        if role=="roof":
            name="roof_"+str(roofs)
            roofs+=1
        elif role=="wall" and usage=="gable_end":
            name="gable_"+str(gables)
            gables+=1
        else:
            name="bottom" if role=="bottom" else "wall_"+str(edge)
        uv=np.array([min(face.loops,key=lambda k:(k.vert.co-Vector(world_to_blender(p))).length_squared)
                     [uv_layer].uv[:] for p in pts])
        charts[name]=(np.array(pts,dtype=float),uv)
    changed=bmesh.new()
    tex=changed.loops.layers.uv.new("UVMap")
    verts={}
    def vertex(p):
        key=tuple(np.round(p,6))
        if key not in verts:
            verts[key]=changed.verts.new(world_to_blender(p))
        return verts[key]
    def face_of(name,pts,role):
        src,uv=charts[name]
        if role in ("hip","flashing"):
            # Reuse a compact, in-bounds material patch. No stretched camera image.
            lo,hi=uv.min(0),uv.max(0)
            if role=="hip":
                center=.5*(pts[0]+pts[1])
                size=(hi-lo)*np.array([min(.88,np.linalg.norm(pts[1]-pts[0])/np.linalg.norm(src[1]-src[0])),.9])
                mapped=(hi+lo)*.5+np.array([[-.5,.5],[.5,.5],[0.,-.5]])*size
            else:
                mapped=lo+np.array([[.13,.55],[.13,.35],[.65,.35],[.65,.55]])*(hi-lo)
        else:
            # Project pitched panels by x/z so the lower roof is translated, not stretched.
            attrs=(0,2) if role in ("pitch","soffit","ground") else (0,1,2)
            ref=src[:,attrs]
            matrix=np.column_stack([ref-ref[0],np.ones(len(src))])
            coeff=np.linalg.lstsq(matrix,uv,rcond=None)[0]
            dest=np.column_stack([pts[:,attrs]-ref[0],np.ones(len(pts))])
            mapped=np.clip(dest@coeff,uv.min(0),uv.max(0))
        v=[vertex(p) for p in pts]
        f=changed.faces.new(v)
        by_vert=dict(zip(v,mapped,strict=True))
        for loop in f.loops:
            loop[tex].uv=by_vert[loop.vert]
    bottom=np.array(b["points_3d"],dtype=float)
    bottom[:,1]=0
    face_of("bottom",bottom[::-1],"ground")
    for i,tops in geo["walls"].items():
        face_of("wall_"+str(i),np.vstack([bottom[i],bottom[(i+1)%4],tops[::-1]]),"wall")
    for role,name,pts in geo["surfaces"]:
        face_of(name,pts,role)
    bmesh.ops.recalc_face_normals(changed,faces=changed.faces)
    if any(not e.is_manifold for e in changed.edges):
        raise ValueError("Unsealed step transition")
    mesh.free()
    return changed
