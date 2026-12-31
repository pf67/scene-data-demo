"""Pure metric volumes shared by the Blender constructor and the GLB audit.

Local axes are along the eave, up, and out from the wall. The measured
envelopes are fitted upstream. Hardware, rail pitch and seam details are priors.
"""
from __future__ import annotations

import math
import numpy as np

BOX=((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))


def basis(b,feature):
    i=feature["edge"]
    p=np.asarray(b.get("roof_xz",b["footprint_xz"]) if feature["kind"] in
                 ("cross_gable","roof_service","ridge_fittings") else b["footprint_xz"],float)
    u=p[(i+1)%4]-p[i]
    u/=np.linalg.norm(u)
    n=np.array([-u[1],u[0]])
    if (p[i]-p.mean(0))@n<0.:
        n=-n
    origin=np.array([p[i,0],0.,p[i,1]])
    return origin,np.array([[u[0],0.,u[1]],[0.,1.,0.],[n[0],0.,n[1]]])


def components(building):
    yield from building.get("stereo_structures",())
    yield from building.get("screen_plants",())
    if building.get("end_transition"):
        yield building["end_transition"]
    if building.get("tail_joint"):
        yield building["tail_joint"]
    if building.get("return_joint"):
        yield building["return_joint"]
        yield building["side_peak"]
    yield from building.get("roof_material_fit",{}).get("rows",())
    yield from (f for f in building.get("revisit_structures",()) if f["kind"]!="ground_border")
    for edge,wall in enumerate(building.get("walls",())):
        if wall.get("textured_base"):
            yield wall["textured_base"]
        if wall.get("panel_ribs"):
            yield wall["panel_ribs"]
        for j,group in enumerate(wall.get("measured_lights",())):
            entry=dict(kind="sampled_glass",edge=edge,frame=group)
            if wall.get("glass_slots"):
                entry["slot"]=wall["glass_slots"][j]
            yield entry
        for group in wall.get("revisit_openings",()):
            yield dict(kind="revisit_frame",edge=edge,frame=group)
        if "belt_course" in wall:
            yield wall["belt_course"]


def side_terrain(building,yards=()):
    """Taper the measured stair foot to the flat site at a closed boundary."""
    if building.get("garage_return"):
        # A measured strip in front of the doors sets the threshold. Taper
        # towards the unobserved road connection without raising the entire lot.
        origin,axes=basis(building,{"kind":"garage_apron","edge":2})
        p=np.array(building["footprint_xz"])
        length=np.linalg.norm(p[3]-p[2])
        grade=building["garage_return"]["grade"]
        points=[]
        for x in np.linspace(-1.90,length+1.90,round((length+3.8)/.39)+1):
            for d in np.linspace(-2.5,7.5,26):
                a=min(1.,(x+1.90)/1.85,(length+1.90-x)/1.85,(d+2.50)/1.8,(7.5-d)/5.1)
                h=-.02+grade*a*a*(3.-2.*a)
                points.append((np.array([x,h,d])@axes+origin).round(5).tolist())
        yield dict(points=points)
    if building.get("end_apron"):
        from site_grades import end_points
        yield dict(points=end_points(building))
    for f in building.get("revisit_structures",()):
        if f["kind"]=="ground_border" and not f["use_terrace_grade"]:
            if f.get("profile"):
                from site_grades import yard_points,blend_point_sets
                yield blend_point_sets(yards,dict(points=yard_points(building,f)))
                continue
            first=f["first"]+1.52
            last=f["first"]+(len(f["distances"])-1)*f["step"]+.95
            if last-first<4.5:
                continue
            origin,axes=basis(building,f)
            low=building["walls"][f["edge"]].get("apertures",[])
            points=[]
            for x in np.linspace(first,last,round((last-first)/.54)+1):
                level=f["base"]+x*f["slope"]
                # Keep existing thresholds and real lower windows clear.
                for op in low:
                    dx=max(0.,abs(x-op["x"])-op["width"]*.5-.23)
                    if dx<1.6:
                        level=min(level,op["bottom"]-.085+.45*dx)
                for d in np.linspace(-1.6,max(f["distances"])+3.1,21):
                    dist=min(1.,(x-first)/1.80,(last-x)/2.,(d+1.6)/1.8,
                             (max(f["distances"])+3.1-d)/3.7)
                    blend=dist*dist*(3.-2.*dist)
                    h=-.02+max(0.,level+.02-.024*max(0.,d-1.3))*blend
                    points.append((np.array([x,h,d])@axes+origin).round(5).tolist())
            yield dict(points=points)
            continue
        if f["kind"]!="service_return":
            continue
        origin,axes=basis(building,f)
        toe=f["stair_x"]
        height=f["grade"]
        grade=[]
        for k in range(-6,12):
            x=toe+f["direction"]*k*.45
            for j in range(-3,11):
                d=j*.45
                amount=min(1.,(6+k)/5.,(11-k)/6.,(j+3)/3.,(10-j)/6.)
                amount=amount*amount*(3.-2.*amount)
                h=-.02+(height+.02)*amount
                grade.append((np.array([x,h,d])@axes+origin).round(5).tolist())
        yield dict(points=grade)


def solids(b,f):
    """Produce closed convex parts so geometry survives export without image planes."""
    origin,axes=basis(b,f)
    all_parts=[]
    def add(mat,points,faces=BOX):
        if mat=="Slate" and b.get("roof_material_fit"):
            mat="Layered"
        coords=np.asarray(points,float)@axes+origin
        all_parts.append((mat,coords,faces))
    def box(mat,x,y,z,w,h,d):
        if min(w,h,d)<=.001:
            raise ValueError("Invalid measured solid")
        add(mat,[(x+i*w*.5,y+j*h*.5,z+k*d*.5) for j in (-1,1)
                 for i,k in ((-1,-1),(1,-1),(1,1),(-1,1))])
    def rail(mat,start,end,thickness):
        a,c=np.array(start),np.array(end)
        u=c-a
        u=u/np.linalg.norm(u)
        side=np.cross(u,[0.,1.,0.])
        side=side/np.linalg.norm(side)
        up=np.cross(side,u)
        add(mat,[p+thickness*.5*(i*side+j*up) for j in (-1,1)
                 for p,i in ((a,-1),(c,-1),(c,1),(a,1))])
    def trim_ring(x,z,y,r,h):
        # Low, capped vent collar.
        count=16
        q=[(x+r*math.cos(2*math.pi*k/count),y+level*h,z+r*math.sin(2*math.pi*k/count))
           for level in (0,1) for k in range(count)]
        panels=[tuple(range(count))[::-1],tuple(range(count,2*count))]
        for k in range(count):
            j=(k+1)%count
            panels.append((k,j,j+count,k+count))
        add("Vent",q,panels)

    if f["kind"]=="screen_plant":
        from border_plants import shoots
        shoots(f,add,rail)
        return all_parts
    if f["kind"]=="textured_base":
        import random
        rng=random.Random(7173+f["edge"])
        width=b["walls"][f["edge"]]["length_m"]
        stop=f["top"]-.055
        # The cap line is measured. Individual stones follow an estimated
        # running bond, on top of a solid continuous mortar bed.
        box("Mortar",width*.5,stop*.5,.017,width-.05,stop,.057)
        box("Sill",width*.5,stop+.041,.054,width+.043,.089,.148)
        rows=max(4,round(stop/.189))
        pitch=stop/rows
        for j in range(rows):
            k=.034
            while k<width-.113:
                free=width-.034-k
                step=min(free,rng.uniform(.218,.654))
                if free-step<.158:
                    step=free
                thick=rng.uniform(.029,.051)
                color=rng.choices(("Flint","Sill","Sandstone"),weights=(1.,3.,2.))[0]
                box(color,k+.5*step,(j+.5)*pitch,.043+.5*thick,
                    step-.012,pitch-.012,thick)
                k+=step
        return all_parts
    if f["kind"]=="panel_ribs":
        from facade_geometry import wall_openings
        width=np.linalg.norm(np.subtract(b["footprint_xz"][(f["edge"]+1)%4],b["footprint_xz"][f["edge"]]))
        pitch=f["pitch_m"]
        vertical=f["axis"]=="vertical"
        height=b["height_m"]
        left,right=max(.084,f["start"]),min(width-.084,f["end"])
        foot=.238
        head=height-.18
        avoid=[(q.x-q.width*.5-.115,q.x+q.width*.5+.115,q.bottom-.14,q.bottom+q.height+.115)
               for q in wall_openings(b,f["edge"],width,height)]
        belt=b["walls"][f["edge"]].get("belt_course")
        if belt:
            avoid.append((left-.01,right+.01,belt["bottom"]-.045,belt["top"]+.045))
        for extra in b.get("revisit_structures",[]):
            if extra["edge"]==f["edge"] and extra["kind"]=="lower_landing":
                avoid.append((extra["start"],extra["end"],extra["roof_fit"]["low_m"]-.18,height))
        # Real trim beads catch the light at oblique angles. Leave the
        # measured wall and its continuous PBR response between the seams.
        for pos in np.arange(f["offset_m"],width if vertical else height,pitch):
            if not ((left<pos<right) if vertical else (foot<pos<head)):
                continue
            pieces=[(foot,head) if vertical else (left,right)]
            for l,r,bottom,top in avoid:
                if not ((l<pos<r) if vertical else (bottom<pos<top)):
                    continue
                a,z=(bottom,top) if vertical else (l,r)
                pieces=[part for lo,hi in pieces for part in ((lo,min(a,hi)),(max(z,lo),hi))
                        if part[1]-part[0]>.072]
            for lo,hi in pieces:
                mid=.5*(lo+hi)
                if vertical:
                    box("Panel",pos,mid,.0045,.019,hi-lo,.015)
                else:
                    box("Cladding",mid,pos,.0025,hi-lo,.015,.012)
        return all_parts
    if f["kind"] in ("end_transition","tail_joint","garage_joint"):
        # Keep the measured heights of adjacent roofs. Split along the same
        # diagonal for both layers so each return is watertight even on a twist.
        sections=f["sections"]
        side_faces=[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)]
        for a,r in zip(sections,sections[1:]):
            for j in range(len(a)-1):
                for tri in ([a[j],r[j],a[j+1]],[a[j+1],r[j],r[j+1]]):
                    top=[(p["x"],p["h"],-p["d"]) for p in tri]
                    base=[(x,-.026,z) for x,h,z in top]
                    lower=[(x,h-.098,z) for x,h,z in top]
                    add("Cladding",base+lower,side_faces)
                    add("Layered",lower+top,side_faces)
            for j,material,width in ((0,"Trim",.128),(-1,"Trim",.128),(2,"Seam",.096)):
                rail(material,*( (p["x"],p["h"]-.043+(.065 if j==2 else 0.),-p["d"])
                               for p in (a[j],r[j]) ),width)
        return all_parts
    if f["kind"] in ("revisit_frame","sampled_glass"):
        group=f["frame"]
        op=group["opening"]
        x,w,h=op["x"],op["width"],op["height"]
        z=-op["depth"]+.027
        center=op["bottom"]+h*.5
        cols=group.get("columns") or (group.get("uprights") or {}).get("panes",2 if group.get("panes") else 1)
        # Split lights at the observed horizontal members. Every pane and
        # each section of aluminium trim is a separate closed solid.
        levels=[0.]+[t["level"] for t in group.get("transoms",())]+[h]
        for k in range(cols):
            xx=x+(k+.5-.5*cols)*w/cols
            pane=group["pane_tones"][k]["material"] if "pane_tones" in group else group["glazing_class"]
            if "slot" in f:
                pane="Tint"
            for low,high in zip(levels,levels[1:]):
                box(pane,xx,op["bottom"]+(low+high)*.5,z,w/cols-.029,high-low-.029,.047)
                if "pane_tones" in group:
                    # Rubber beads and actual sash thickness catch grazing light.
                    yy=op["bottom"]+(low+high)*.5
                    for side in (-1,1):
                        box("Rubber",xx+side*(.5*w/cols-.035),yy,z+.026,.016,high-low-.048,.019)
                        box("Rubber",xx,yy+side*(.5*(high-low)-.035),z+.026,w/cols-.049,.016,.019)
            if k:
                box("Trim",xx-.5*w/cols,center,z+.046,.049,h-.027,.072)
        for level in levels[1:-1]:
            box("Trim",x,op["bottom"]+level,z+.052,w-.04,.047,.063)
        for sign in (-1,1):
            box("Trim",x+sign*(w*.5-.021),center,z+.028,.042,h-.005,.089)
            box("Trim",x,center+sign*(h*.5-.028),z+.038,w,.056,.094)
        if op["kind"]=="door":
            box("Seam",x+w*.36,op["bottom"]+.99,z+.097,.028,.331,.058)
            box("Panel",x,op["bottom"]+.104,z+.036,w-.04,.14,.035)
            box("Panel",x,op["bottom"]-.048,.12,w+.089,.086,.458)
        else:
            box("Trim",x,op["bottom"]-.035,.022,w+.106,.07,.162)
        return all_parts
    if f["kind"]=="ridge_fittings":
        roof=np.asarray(b.get("roof_xz",b["footprint_xz"]))
        edge=f["edge"]
        half=np.linalg.norm(roof[(edge-1)%4]-roof[edge])*.5
        rise=b["ridge_rise"]
        hyp=math.hypot(half,rise)
        pitch=rise/half
        for part in f["fittings"]:
            x=part["x"]
            z=-half*(1.-part["drop"]/hyp)
            y=b["height_m"]-z*pitch
            # Closed flashing and a collared neck following the measured pitch.
            for material,span,base,top in (("Seam",.437,-.026,.015),("Cap",.256,.005,.163)):
                points=[(x+i*span*.5,y+level-(0. if material=='Cap' and level==top else k*span*.5*pitch),z+k*span*.5)
                        for level in (base,top) for i,k in ((-1,-1),(1,-1),(1,1),(-1,1))]
                add(material,points)
            box("Vent",x,y+.15,z,.288,.073,.28)
            box("Cap",x,y+.202,z,.349,.055,.347)
            box("Panel",x,y+.232,z,.297,.014,.298)
        return all_parts
    x,w,d=f["x"],f["width"],f["depth"]
    lo,hi=x-w*.5,x+w*.5
    kind=f["kind"]
    if kind=="belt_course":
        # The image rows establish the height and span, the relief is inferred.
        y=f["bottom"]
        h=f["top"]-y
        box("Trim",x,y+.5*h,d*.5-.008,w,h,d)
        for level in (y,y+h):
            box("Trim",x,level,d*.5,w+.02,.042,d+.027)
    elif kind=="cross_gable":
        y=b["height_m"]
        rise=f["rise"]
        lip=min(.33,.26*b.get("eave_factors",[1.]*4)[f["edge"]])
        base_y=y
        if "face_plane" in f:
            # A recessed face meets the rising main roof above the eaves.
            # Retain the observed apex height and the hidden ridge connection.
            lip=-f["face_plane"]["inward_m"]
            base_y+=f["face_plane"]["rise_at_base_m"]
        toe0=(lo,base_y-.035,lip)
        toe1=(hi,base_y-.035,lip)
        apex=(x,y+rise,lip)
        inside=(x,y+rise-.025,-d-.08)
        # Two triangular slopes meet the original roof. The fourth face is
        # the hidden underside of the closed wedge.
        add("Gable",[toe0,toe1,apex,inside],[(0,1,2),(0,3,1),(1,3,2),(2,3,0)])
        # A high cross-gable can straddle the low pitch at a split end.
        # Close its exposed underside down to that roof, retaining the surveyed apex.
        for obj in b.get("revisit_structures",()):
            if obj["kind"]!="lower_landing":
                continue
            fit=obj["roof_fit"]
            base,frame_axes=basis(b,obj)
            along=frame_axes[0]
            delta=y-fit["low_m"]
            plan=np.array([toe0,toe1,inside],float)
            distance=(plan@axes+origin-base)@along
            length=float(np.linalg.norm(np.asarray(b["footprint_xz"])[fit["edge"]]-
                                        np.asarray(b["footprint_xz"])[(fit["edge"]+1)%4]))
            if fit["sign"]>0:
                distance=length-distance
            if np.min(distance)<fit["break_m"]:
                plane=plan+[0.,-.008,-.017]
                seat=plane-[0.,delta+.115,0.]
                add("Cladding",np.vstack([seat,plane]),[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)])
        for toe in (toe0,toe1):
            p=np.array([toe,apex,inside])
            q=np.vstack([p,p+[0.,.057,0.]])
            add("Slate",q,[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)])
            rail("Trim",toe,apex,.083 if f.get("small") else .135)
            rail("Seam",toe,inside,.057)
        rail("Slate",apex,inside,.096)
        box("Trim",x,base_y-.023,lip,w+.08,.095,.125)
    elif kind=="roof_service":
        roof=np.asarray(b.get("roof_xz",b["footprint_xz"]))
        i=f["edge"]
        half=.5*np.linalg.norm(roof[i]-roof[(i-1)%4])
        z=-half
        ridge=b["height_m"]+b["ridge_rise"]
        top=f["top"]
        base=ridge-b["ridge_rise"]*d/(2*half)-.08
        box("Seam",x,ridge+.006,z,w,.082,d)
        for direction in (-1,1):
            az=z+direction*(d*.5-.055)
            box("Panel",x,(top+base)*.5,az,w,top-base,.11)
            box("Seam",x,top+.022,az,w+.06,.06,.155)
            # End walls meet the sloped roof even when the end is hipped.
            end=x+direction*(.5*w-.055)
            length=np.linalg.norm(roof[(i+1)%4]-roof[i])
            cut=b.get("hip_insets_m",(0.,0.))[int(direction>0)]
            reach=end if direction<0 else length-end
            floor=min(base,b["height_m"]+b["ridge_rise"]*min(1.,reach/max(.02,cut))-.08)
            box("Panel",end,(top+floor)*.5,z,.105,top-floor,d-.22)
            box("Seam",end,top+.021,z,.152,.055,d-.18)
        for unit in f["units"]:
            ux,uw=unit["x"],unit["width"]
            uy=max(unit["top"],ridge+.19)
            dh=uy-ridge-.029
            width=min(1.68,d*.54)
            box("Metal",ux,ridge+.029+dh*.5,z,uw,dh,width)
            box("Trim",ux,uy+.018,z,uw+.035,.048,width+.04)
            count=max(1,round(uw/1.46))
            for i in range(count):
                xx=ux+(i+.5-count*.5)*uw/count
                trim_ring(xx,z,uy+.042,min(.29,uw*.33/count),.062)
    elif kind=="annex":
        # A low detached or projecting enclosure, with a shallow pitched cap.
        z=f["setback"]+d*.5
        y=f["top"]
        rise=min(.33,.09*w)
        base=y-rise
        box("Panel",x,base*.5,z,w,base,d)
        ring=[(lo,base-.02),(hi,base-.02),(x,y)]
        add("Metal",[(xx,yy,zz) for zz in (z-.5*d-.052,z+.5*d+.052) for xx,yy in ring],
            [(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)])
        for direction in (-1,1):
            box("Trim",x+direction*(w*.5-.015),base-.036,z,.111,.112,d+.13)
            box("Trim",x+direction*(w*.5-.045),base*.5,z+d*.5,.091,base,.055)
        for t in np.linspace(lo+.21,hi-.21,max(2,int(w/.23))):
            box("Metal",float(t),base*.5,z+d*.5+.01,.022,base-.11,.023)
    elif kind=="plant_box":
        # Compact exterior housing. The survey supports a box, not a make,
        # fan design or interior. Build the decorative grille as real solids.
        top=f["top"]
        base=f["grade"]
        z=f["setback"]+.50*d
        box("Panel",x,base*.5+.022,z,w+.081,base+.086,d+.066)
        box("Equipment",x,(top+base-.023)*.5,z,w,top-base-.067,d)
        for px in (x-w*.5+.028,x+w*.5-.028):
            box("Panel",px,.5*(base+top),z+d*.5,.056,top-base-.042,.033)
        for level in np.linspace(base+.101,top-.104,11):
            box("Vent",x,level,z+d*.5+.003,w-.137,.013,.012)
        box("Panel",x,top-.039,z,w+.027,.062,d+.027)
        radius=.35*min(d,w)
        # A faceted disc with a square grille and collar. Wedges use only
        # triangle/quad faces so the export verifier can test every surface.
        for k in range(16):
            angles=np.linspace(2*math.pi*k/16,2*math.pi*(k+1)/16,2)
            ring=[(x+radius*math.cos(a),z+radius*math.sin(a))for a in angles]
            add("Vent",[(xx,top+dy,zz)for dy in (-.008,.006)for xx,zz in [(x,z),*ring]],
                [(0,1,2),(3,5,4),(0,3,4,1),(1,4,5,2),(2,5,3,0)])
        for offset in np.linspace(-.88,.88,8):
            box("Seam",x+offset*radius,top+.013,z,.012,.013,2*radius*math.sqrt(1.-offset**2))
    elif kind=="party_screen":
        # Measured dividing plane between the recessed wing and a taller deck.
        # Keep the original shells separate. Shallow returns close the visible
        # seam, while each landing gets its own edge and moulding.
        top=f["top"]
        sign=f["direction"]
        box("Panel",x,top*.5-.015,d*.5-.042,w,top+.03,d+.084)
        box("Trim",x,top+.006,d*.5-.034,w+.053,.066,d+.156)
        box("Trim",x,top*.5,d-.012,w+.024,top,.069)
        corner=f["corner"]
        joint=corner+sign*f["gap"]*.5
        box("Cladding",joint,top*.5-.025,-.043,f["gap"]-.055,top,.09)
        if f.get("roof_joint"):
            # The envelope solver reserves a narrow clearance between fitted
            # properties. A raised, observed join is a separate sealed solid.
            # Keep the two original shells and their wall records unchanged.
            joint=f["roof_joint"]
            p0,p1=np.asarray(joint["boundary"])
            mid=(p0+p1)*.5
            H=joint["eave"]
            crest=H+joint["rise"]
            for outer in (p0,p1):
                if min(outer[0],mid[0])<=.12:
                    raise ValueError("No physical room for a roof return")
                def sections(z0,z1,extra=.0):
                    vertices=[]
                    for m,h in ((outer,z0),(mid,z1)):
                        reach,inward=m
                        for xx in (-extra,reach+extra):
                            vertices.append((corner+sign*xx,h,-inward))
                    return [vertices[j] for j in (0,1,3,2)]
                add("Cladding",sections(-.023,-.023)+sections(H-.084,crest-.084))
                add("Layered",sections(H-.088,crest-.088,.014)+sections(H+.012,crest+.012,.014))
                rail("Seam",(corner,H+.04,-outer[1]),(corner,crest+.04,-mid[1]),.062)
                rail("Trim",(corner,H-.067,-outer[1]),(corner+sign*outer[0],H-.067,-outer[1]),.122)
            rail("Layered",(corner,crest+.033,-mid[1]),(corner+sign*mid[0],crest+.033,-mid[1]),.135)
        for k,y in ((-1,f["low"]),(1,f["high"])):
            edge=corner+sign*(f["gap"]+.05 if k==1 else -.11)
            length=abs(edge-x)
            box("Deck",(edge+x)*.5,y-.117,1.044,length,.189,2.085)
        for step in np.arange(f["low"]+.09,top-.07,.156):
            for k in (-1,1):
                box("Panel",x+k*w*.5,step,d*.5,.009,.014,d-.055)
    elif kind=="service_return":
        top=f["top"]
        sign=f["direction"]
        # A continuous low projection behind the separately observed sheds.
        # The upper dark strip and the vertical front are fitted separately.
        box("Cladding",x,(top-.116)*.5-.01,d*.5,w,top-.096,d)
        box("Cap",x,top-.055,d*.5,w+.045,.11,d+.068)
        box("Trim",x,top-.158,d+.021,w+.042,.102,.073)
        box("Trim",x,top-.58,d+.019,w+.016,.080,.049)
        for px in (lo+.058,hi-.058):
            box("Trim",px,.5*top-.09,d+.032,.122,top-.175,.079)
        for px in np.linspace(lo+.31,hi-.31,round(w/.38)):
            box("Cladding",px,.5*top-.094,d+.006,.02,top-.21,.014)
        # True recessed, grouped upper lights with narrow framing. The body
        # is not interpreted as a set of ground-level garage doors.
        groups=(f.get("upper_groups") or {}).get("groups",[])
        for g in groups:
            op=g["opening"]
            for j in (-1,0,1):
                px=op["x"]+j*op["width"]/3.
                box("Loft",px,op["bottom"]+op["height"]*.5,-.108,
                    op["width"]/3.-.045,op["height"]-.033,.042)
            for j in (-1,1):
                px=op["x"]+j*(op["width"]*.5+.064)
                h=op["bottom"]+op["height"]-top+.067
                box("Trim",px,top+h*.5,.042,.06,h,.081)
        a=f["stair_x"]
        end=f["crest"]
        cap=x-sign*.5*w
        level=f["landing"]
        count=f["steps"]
        rise=(level-f["grade"])/count
        tread=abs(end-a)/(count-1)
        wide=min(1.48,d-.17)
        box("Cap",(end+cap)*.5,level-.091,wide*.5,abs(end-cap),.182,wide)
        for j in range(count-1):
            px=a+sign*(j+.5)*tread
            box("Cap",px,f["grade"]+(j+1)*rise-.033,wide*.5,tread+.018,.066,wide)
        for z in (.14,wide-.092):
            rail("Cap",(a,f["grade"]-.03,z),(end,level-.116,z),.154)
            box("Cap",end,level*.5-.061,z,.115,level-.093,.108)
        # Narrow side guard, tread spacing, posts and material identity are priors.
        rail("Cap",(a,f["grade"]+.933,wide-.065),(end,level+.89,wide-.065),.061)
        box("Cap",(end+cap)*.5,level+.89,wide-.065,abs(end-cap),.061,.061)
        for j in np.linspace(0.,1.,6):
            h=(1.-j)*f["grade"]+j*level
            box("Cap",a*(1.-j)+end*j,h+.398,wide-.065,.061,1.047,.061)
        box("Cap",cap-sign*.035,level+.424,wide-.065,.061,.963,.061)
    elif kind in ("porch","lower_landing"):
        top=f["top"]
        height=f["rail"]
        side=f["stair_side"]
        outer=lo if side<0 else hi
        # One assembly of joists, floorboards and continuous fascia. Keep the
        # measured outside corners in Deck for the independent projection test.
        box("Deck",x,top-.117,d*.5,w,.166,d)
        count=round(d/.142)
        for k in range(count):
            box("Board",x,top-.017,d*(k+.5)/count,w-.012,.034,d/count-.006)
        for px in np.linspace(lo+.07,hi-.07,max(3,round(w/1.9)+1)):
            box("Deck",px,(top+height-.04)*.5-.012,d-.082,.109,top+height-.016,.109)
            box("Board",px,top+height+.008,d-.082,.155,.041,.155)
        for h in (.14,height-.035):
            box("Deck",x,top+h,d-.081,w,.07,.117)
        gap=min(1.08,d*.49)
        for k in (-1,1):
            px=x+k*(.5*w-.066)
            end=d-.082-(gap if k==side else 0.)
            for z in (.094,end):
                if k!=side and z==end:
                    continue
                box("Deck",px,(top+height)*.5-.012,z,.112,top+height+.024,.112)
                box("Board",px,top+height+.012,z,.152,.036,.154)
            for h in (.14,height-.035):
                box("Deck",px,top+h,(end+.094)*.5,.108,.07,end-.094)
            for z in np.linspace(.19,end-.103,max(4,round((end-.16)/.136))):
                box("Deck",px,top+.5*(height+.073),z,.044,height-.19,.039)
        for xx in np.linspace(lo+.172,hi-.172,round((w-.196)/.136)):
            box("Deck",xx,top+.5*(height+.073),d-.074,.039,height-.19,.046)
        # The outer return descends toward the lower grade. Treads and
        # hardware are inferred. The stair occupies a reserved, surveyed area.
        steps=f["steps"]
        rise=(top-f["grade"])/steps
        tread=f["run"]/(steps-1)
        zc=d-.082-.5*gap
        for j in range(1,steps):
            px=outer+side*tread*(j-.5)
            level=top-rise*j
            box("Board",px,level-.025,zc,tread+.022,.05,gap+.077)
            box("Deck",px-.40*side*tread,level+.5*rise,zc,.038,rise,gap)
        for z in (zc-gap*.5,zc+gap*.5):
            toe=outer+side*(f["run"]-.061)
            box("Deck",toe,(f["grade"]+height+rise)*.5-.012,z,.10,f["grade"]+height+rise+.024,.102)
            for h,girth in ((-.135,.139),(height-.045,.084)):
                rail("Deck",(outer-.05*side,top+h,z),(toe,f["grade"]+rise+h,z),girth)
            for j in range(1,2*steps-2):
                px=outer+side*tread*j*.5
                box("Deck",px,top-rise*j*.5+.47*height,z,.038,height,.042)
        if kind=="lower_landing":
            # A low return meets a higher neighbour. The screen continues
            # below the measured upper partition down to the local grade.
            panel=f["neighbor_depth"]
            box("Trim",f["split"],f["neighbor_top"]*.5,panel*.5,.135,f["neighbor_top"],panel)
            box("Trim",f["split"],f["divider_top"]*.5,panel,.17,f["divider_top"],.074)
            return all_parts
        # Three solid sliding lights behind the reveal. A staggered track and
        # projecting handle cast their own shadows even when textures are off.
        op=f["access"]["opening"]
        y=op["bottom"]
        width=op["width"]
        ph=op["height"]
        pitch=width/3
        cx=op["x"]
        for j in (-1,0,1):
            px=cx+j*pitch
            plane=-op["depth"]+.027+(.039 if j==0 else 0.)
            box("Pane" if j else "Slider",px,y+.5*ph,plane,pitch-.035,ph-.07,.033)
            for k in (-1,1):
                box("Trim",px+k*(pitch*.5-.015),y+ph*.5,plane+.021,.032,ph,.074)
                box("Trim",px,y+ph*.5+k*(ph*.5-.030),plane+.022,pitch,.06,.082)
        box("Seam",cx+pitch*.5-.058,y+ph*.47,-.032,.028,.292,.075)
        box("Trim",cx,y-.013,-.05,width+.045,.026,.222)
    elif kind in ("balcony","end_deck"):
        top=f["top"]
        box("Deck",x,top-.10,d*.5,w,.20,d)
        if f.get("terminal"):
            # The board rhythm and rail hardware are inferred. Split the
            # deck and its perimeter into solid boards, trim and post bases.
            count=max(4,round(d/.146))
            for j in range(count):
                box("Board",x,top+.008,d*(j+.5)/count,w-.018,.022,d/count-.008)
            box("Board",x,top-.075,d+.005,w+.024,.146,.036)
            for xf in (lo+.09,hi-.09):
                box("Trim",xf,.11,d-.11,.232,.22,.232)
        if f.get("divider"):
            screen=f["divider"]
            hh,dd,xx=screen["top"],screen["depth"],screen["x"]
            box("Panel",xx,hh*.5-.015,dd*.5-.046,.144,hh+.03,dd+.10)
            box("Trim",xx,hh+.005,dd*.5-.04,.198,.055,dd+.15)
            box("Trim",xx,hh*.5,dd-.032,.179,hh,.08)
        # Posts physically support the deck. Handrails follow its outside edges.
        spans=max(1,round(w/3.3))
        posts=[p["x"] for p in f.get("rail_fit",{}).get("posts",())]
        for xx in posts or np.linspace(lo+.09,hi-.09,spans+1):
            box("Trim",xx,(top+.92)*.5,d-.11,.145,top+.92,.145)
        if posts:
            box("Deck", x, top-.24, d-.11, w-.04, .13, .18)
            for xx in posts:
                box("Trim", xx, .08, d-.11, .24, .16, .22)
        for screen in f.get("partitions",()):
            end=screen["top"]
            box("Trim", screen["x"], (top+end)*.5, d*.5, .135, end-top, d)
            box("Trim", screen["x"], end-.025, d*.5, .186, .05, d+.045)
        for yy in (top+.16,top+.96):
            box("Deck",x,yy,d-.10,w,.076,.116)
            for xx in (lo+.075,hi-.075):
                box("Deck",xx,yy,d*.5,.11,.074,d-.12)
        for xx in np.linspace(lo+.16,hi-.16,max(3,int(w/.145))):
            box("Deck",xx,top+.556,d-.10,.04,.8,.048)
        for xx in (lo+.076,hi-.076):
            for zz in np.linspace(.14,d-.23,max(3,int(d/.145))):
                box("Deck",xx,top+.556,zz,.045,.8,.041)
    elif kind=="stairs":
        top=f["top"]
        landing=f["landing"]
        count=max(3,round(top/.184))
        tread=(d-landing)/count
        rise=top/count
        box("Deck",x,top-.105,landing*.5,w,.21,landing)
        for j in range(count):
            box("Deck",x,top-(j+.5)*rise,landing+(j+.5)*tread,w,rise+.012,tread+.009)
        for xx in (lo+.056,hi-.056):
            box("Trim",xx,top*.5,landing-.105,.132,top,.13)
            rail("Deck",(xx,top-.13,landing),(xx,.075,d-.12),.152)
            rail("Trim",(xx,top+.93,landing),(xx,.93,d),.085)
            box("Trim",xx,top+.93,landing*.5,.065,.072,landing)
            for zz in np.linspace(.18,d,max(6,int(d/.27))):
                dd=max(0.,zz-landing)
                box("Trim",xx,top+.435-top*dd/(d-landing),zz,.044,1.01,.044)
    else:
        raise ValueError("Unknown measured structure: "+kind)
    return all_parts
