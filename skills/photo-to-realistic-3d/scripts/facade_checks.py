"""Replay only the named fit observations and verify the actual exported roof planes."""
from __future__ import annotations

from collections import Counter
import itertools

import cv2
import numpy as np

from facade_scan import (PPM, PAD, agree, as_opening, belt_course, coating_hint,
                         observations, paired_panes, score_box, upper_strip)
from projection import roof_planes
from stereo_envelope import frame


def bound_camera_pairs(rows, patches):
    """One vote per real camera, with a physical baseline and an independently measured range."""
    if len(rows)<2 or len({w["camera"] for w in rows})!=len(rows):
        raise ValueError("An opening requires two different photographs")
    if any(r["camera"] not in patches for r in rows):
        raise ValueError("An opening refers to a test, missing or unsupported camera")
    eyes = [patches[r["camera"]].eye for r in rows]
    distance = max(np.linalg.norm(a-b) for a,b in itertools.combinations(eyes,2))
    if distance<.55 or not np.isfinite(distance):
        raise ValueError("The opening has no usable stereo baseline")
    return round(float(distance),3)


def verify_witnesses(group, patches, grade, length, height, *, pane=False):
    if "panes" in group:
        if pane or len(group["panes"])!=2:
            raise ValueError("Invalid nested pane group")
        for q in group["panes"]:
            verify_witnesses(q,patches,grade,length,height,pane=True)
        joined = paired_panes(*group["panes"])
        if (not joined or any(joined[k]!=group[k] for k in joined) or
                as_opening(joined,length,height,grade)!=group["opening"]):
            raise ValueError("The pane group differs from its supporting frames")
        bound_camera_pairs(group["witnesses"],patches)
        return
    rows = group["witnesses"]
    if bound_camera_pairs(rows,patches)!=group["gap_m"]:
        raise ValueError("Misreported camera separation")
    for row in rows:
        x,y,w,h = row["box"]
        rect = tuple(round(q*PPM)+PAD for q in (x-w/2,y,x+w/2,y+h))
        p = patches[row["camera"]]
        if (not 4<=rect[0]<rect[2]<p.gray.shape[1]-4 or
                not 4<=rect[1]<rect[3]<p.gray.shape[0]-4 or
                score_box(p,rect,grade,length,height)!=row or not agree(rows[0],row)):
            raise ValueError("The measured opening does not replay on its source photograph")
    median = np.median([w["box"] for w in rows],axis=0).round(3).tolist()
    if (("recess_m" in group)!=("recess_m" in rows[0]) or "recess_m" in group and
            round(float(np.median([w["recess_m"] for w in rows])),3)!=group["recess_m"]):
        raise ValueError("Unsupported bay depth")
    if (median!=group["box"] or group["kind"]!=rows[0]["kind"] or
            not pane and as_opening(group,length,height,grade)!=group["opening"]):
        raise ValueError("The model differs from the measured frame")


def verify_roof(b,entry,mesh):
    """A ridge endpoint in the report alone does not make a hip in the GLB."""
    from scipy.spatial import cKDTree
    hip = entry["hip"]
    paired = entry.get("paired")
    ext=entry.get("extension")
    if ext and (ext["cells"]<31 or ext["after"]<ext["before"]+.079 or len(ext["evidence"])<2 or
                not np.allclose(ext["corners"],b.get("roof_xz",b["footprint_xz"]),atol=.001)):
        raise ValueError("Insufficient support for a footprint extension")
    if not hip and not entry["wall_insets_m"] and not paired and not ext:
        return
    if paired:
        if (paired["test_cells"]<30 or paired["before_m"]<=paired["after_m"] or
                not np.allclose(paired["corners"],b.get("roof_xz",b["footprint_xz"]),atol=.001)):
            raise ValueError("Wall reconstruction changed after the opposed plane fit")
    if hip:
        if (hip["insets_m"]!=b.get("hip_insets_m") or b["height_m"]!=hip["height_m"] or
                b.get("ridge_axis")!=hip["axis"] or b["ridge_rise"]!=hip["ridge_rise"] or
                hip["after_m"]>=hip["before_m"] or hip["test_cells"]<16):
            raise ValueError("Unsupported roof geometry")
    from stepped_shell import check, geometry, step_for
    if step_for(b):
        if hip:
            raise ValueError("Cannot combine two competing hip fits")
        check(geometry(b),mesh)
        planes=[]
    else:
        planes = roof_planes(b)
        tree = cKDTree(mesh.reshape(-1,3))
        if np.max(tree.query(np.vstack(planes+[np.array(b["points_3d"])]))[0])>.003:
            raise ValueError("An eave or ridge is missing from the exported model")
    for face in planes[2:]:
        # Only hip end triangles are verified here. Winding can change during export.
        actual = np.min(np.max(np.min(
            np.linalg.norm(mesh[:,:,None,:]-face[None,None,:,:],axis=-1),axis=1),axis=1))
        if actual>.003:
            raise ValueError("Missing sloping end on "+b["id"])
    if entry["wall_insets_m"]:
        inner,outer = np.array(b["footprint_xz"]),np.array(b["roof_xz"])
        for i in range(4):
            n = frame(b,i)[2]
            diff = (outer[[i,(i+1)%4]]-inner[[i,(i+1)%4]])@n
            if np.max(np.abs(diff-entry["wall_insets_m"][str(i)]))>.003:
                raise ValueError("Wall setback differs from the measured eaves")


def verify_caps(spec,layout):
    """Require a real slope, matching four-sided envelope and independent seam observations."""
    buildings={b["id"]:b for b in spec["buildings"]}
    results=[]
    pairs=spec["metric_capture"]["stereo"]["pairs"]
    for row in spec["layout_fit"].get("adjoined_hips",[]):
        key=row["building"]
        edge=row["edge"]
        hip=layout[key]["hip"]
        observations=row["evidence"]
        votes={r["pair_index"] for r in observations}
        part=buildings[key]
        before=np.array(row["previous"],float)
        a,_,normal,_=frame({"footprint_xz":before},edge)
        dist=(np.array(row["fragment"])-a)@normal
        if (row["absorbed"] in buildings or len(votes)<2 or len(votes)!=len(observations) or
                min(votes)<0 or max(votes)>=len(pairs) or
                any(r["strips"]<6 or not 64<=r["samples"]<=pairs[r["pair_index"]]["kept"]
                    for r in observations) or not .12<=row["gap_m"]<=1.85 or
                abs(dist.min()-row["gap_m"])>.001 or abs(dist.max()-row["extension_m"])>.001 or
                not hip or hip["axis"]!=1-edge%2 or hip["support"][int(edge in (1,2))]<24 or
                row["slope_cells"]<55 or not max(230,.76*row["sampled"])<=row["on_slope"]<=row["sampled"] or
                str(edge) not in layout[key]["planes"] or row["wall"]["cells"]<32):
            raise ValueError("Unsupported merge across an apparent roof gap")
        before[[edge,(edge+1)%4]]+=normal*dist.max()
        if (not np.allclose(before,row["corners"],atol=.001) or
                not np.allclose(part["roof_xz"],before,atol=.001)):
            raise ValueError("Extended roof and exported roof differ")
        results.append(dict(building=key,absorbed=row["absorbed"],edge=edge,baselines=len(votes),
                            gap_m=row["gap_m"],slope_cells=row["slope_cells"]))
    return results


def verify_structures(spec,meshes):
    """Check every generated volume and require independent stereo pair membership."""
    from scipy.spatial import cKDTree
    import sys
    from preflight import runtime
    sys.path.insert(0,str(runtime()/"tools/blender_village"))
    try:
        from structure_solids import components, solids, side_terrain
    finally:
        sys.path.pop(0)
    counts,vertices,quads = Counter(),{},Counter()
    records = []
    pairs=spec["metric_capture"]["stereo"]["pairs"]
    if len({tuple(sorted(p["pair"])) for p in pairs})!=len(pairs):
        raise ValueError("Duplicate stereo measurements")
    for b in spec["buildings"]:
        for surface in side_terrain(b,spec["detail_evidence"].get("yard_grades",[])):
            ground=cKDTree(meshes["village_ground"].reshape(-1,3))
            if ground.query(surface["points"])[0].max()>.003:
                raise ValueError("Missing terrain at the lower step")
        for row in components(b):
            counts[row["kind"]]+=1
            for material,points,polys in solids(b,row):
                name="Measured_"+material
                vertices.setdefault(name,[]).append(points)
                quads[name]+=sum(len(p)-2 for p in polys)
            if row.get("revisit") or row["kind"]=="garage_joint":
                if not b.get("garage_return") or row not in (b.get("return_joint"),b.get("side_peak")):
                    raise ValueError("Unverified transverse component")
                continue
            if row["kind"]=="tail_joint":
                if row!=b.get("tail_joint") or not b.get("terminal_parent"):
                    raise ValueError("Unbound supplemental roof joint")
                continue
            if row["kind"]=="end_transition":
                if row!=b.get("end_transition"):
                    raise ValueError("Unbound roof connection")
                continue
            if row["kind"]=="screen_plant":
                if row not in b.get("screen_plants",[]):
                    raise ValueError("Detached foliage in front of measured openings")
                continue
            if row["kind"]=="textured_base":
                if row!=b["walls"][row["edge"]].get("textured_base"):
                    raise ValueError("Unbound lower finish")
                continue
            if row["kind"]=="panel_ribs":
                if row!=b["walls"][row["edge"]].get("panel_ribs") or not solids(b,row):
                    raise ValueError("Detached or empty cladding section")
                continue
            if row["kind"]=="belt_course":
                if row!=b["walls"][row["edge"]].get("belt_course"):
                    raise ValueError("Unbound exterior trim")
                continue
            if row in b.get("revisit_structures",()):
                continue
            if row["kind"]=="sampled_glass":
                if row["frame"] not in b["walls"][row["edge"]].get("measured_lights",()):
                    raise ValueError("Detached glazing measurement")
                continue
            if row["kind"]=="revisit_frame":
                if row["frame"] not in b["walls"][row["edge"]].get("revisit_openings",()):
                    raise ValueError("Missing recessed windows from the supplement")
                continue
            if row["kind"]=="ridge_fittings":
                if row not in b.get("roof_material_fit",{}).get("rows",()):
                    raise ValueError("Roof fittings missing calibrated elevations")
                continue
            support = row["evidence"]
            if "face_plane" in row:
                from gable_plane import verify as verify_plane
                verify_plane(b, row, pairs)
            if row["kind"]=="balcony" and ("partitions" in row or "rail_fit" in row):
                from deck_probe import check as check_deck
                border = spec["metric_capture"]["stereo"].get("block",{}).get("perimeter_samples",0)
                check_deck(row,b["walls"][row["edge"]],b["height_m"],pairs,border)
            ids = {s["pair_index"] for s in support}
            if (len(ids)<2 or min(ids)<0 or max(ids)>=len(pairs) or len(ids)!=len(support) or
                    any(n["samples"]<6 or n["samples"]>pairs[n["pair_index"]]["kept"] for n in support)):
                raise ValueError("Insufficient pair support for "+row["kind"])
            records.append((b["id"],row["edge"],row["kind"]))
    if sorted(records)!=sorted((s["building"],s["edge"],s["kind"])
            for s in spec["detail_evidence"].get("structure_fits",[]) if "skipped" not in s):
        raise ValueError("Changed secondary structure list")
    for name,parts in vertices.items():
        if name not in meshes or len(meshes[name])!=quads[name]:
            raise ValueError("Missing measured faces: "+name)
        cloud = cKDTree(meshes[name].reshape(-1,3))
        distance = cloud.query(np.vstack(parts))[0]
        if np.max(distance)>.003:
            raise ValueError("Missing measured component vertices: "+name)
    return dict(features=dict(counts),solids=sum(map(len,vertices.values())),triangles=sum(quads.values()))


def verify_basins(spec,meshes,allowed):
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    from photo3d_geometry import shell_metrics
    rows=spec["detail_evidence"].get("basins",[])
    result=[]
    for i,basin in enumerate(rows):
        photos=basin["photos"]
        pairs={q["pair_index"] for q in basin["evidence"]}
        if (len(photos)<2 or set(photos)-set(allowed) or len(pairs)<2 or min(pairs)<0 or
                max(pairs)>=len(spec["metric_capture"]["stereo"]["pairs"]) or basin["overlap"]<.51):
            raise ValueError("Missing independent camera support for basin")
        ring=Polygon(basin["rim"])
        if (not ring.is_valid or abs(ring.area-basin["area_m2"])>.02 or
                not .61<basin["depth_m"]<3.56 or not ring.contains(Polygon(basin["floor_xz"]))):
            raise ValueError("Invalid below-grade profile")
        for part in ("Lining","Coping"):
            tri=meshes[f"Measured_Basin_{part}_{i}"]
            bad,flat,volume,_=shell_metrics(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
            if bad or flat or volume<=.001:
                raise ValueError("Open or inverted basin shell: "+part)
            tree=cKDTree(tri.reshape(-1,3))
            levels=(("floor_xz",-basin["depth_m"]),("rim",.006)) if part=="Lining" else (
                    ("outer_xz",.089),("rim",.089))
            for label,h in levels:
                target=np.array([[x,h,z] for x,z in basin[label]])
                if tree.query(target)[0].max()>.003:
                    raise ValueError("Basin contour not present in export")
        opening=ring.buffer(-.025)
        if any(Polygon(t[:,::2]).intersection(opening).area>.0001 for t in meshes["village_ground"]):
            raise ValueError("Terrain covers a measured depression")
        result.append(dict(area_m2=basin["area_m2"],depth_m=basin["depth_m"],cameras=sorted(photos)))
    return result


def audit(folder,settings,spec,survey,meshes,surfaces=None):
    import sys
    from preflight import runtime
    original=list(sys.path)
    try:
        sys.path.insert(0,str(runtime()/"tools/blender_village"))
        return _audit(folder,settings,spec,survey,meshes,surfaces)
    finally:
        sys.path[:]=original


def _audit(folder,settings,spec,survey,meshes,surfaces):
    layout = spec["layout_fit"].get("stereo_envelope")
    required = settings.get("stereo_detail")=="required"
    if layout is None:
        if required:
            raise ValueError("Missing required stereo reconstruction")
        return None
    if "calibration" not in survey or settings.get("stereo_detail")=="off":
        raise ValueError("Unregistered measurement of an envelope")
    cameras = spec["cameras"]
    allowed = {"ref":survey["source_sha256"]}
    for i,v in enumerate(survey["views"]):
        if v["role"]=="fit" and v["provenance"]=="photo":
            allowed[f"survey_{i:02d}"] = v["sha256"]
    if len(set(allowed.values()))!=len(allowed):
        raise ValueError("Duplicate images cannot corroborate each other")
    def load(i):
        file = folder/("ref_clean.png" if i==0 else survey["views"][i-1]["file"])
        return cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
    with np.load(folder/"surface_masks.npz",allow_pickle=False) as archive:
        maps = {k:archive[k] for k in allowed if k in archive and k!="ref"}
        if "ref_stereo" in archive:
            maps["ref"] = archive["ref_stereo"]
        seen = observations(spec["buildings"],layout,cameras,survey,maps,load)
    detail = {(r["building"],r["edge"]):r for r in spec["detail_evidence"]["stereo_facades"]}
    if "ambient_probes" in spec["detail_evidence"]:
        from ambient_probes import probes
        if probes(spec["buildings"],layout,cameras,survey,seen)!=spec["detail_evidence"]["ambient_probes"]:
            raise ValueError("Ambient light probes differ from the calibrated fit photographs")
    from wall_fusion import gather, paint
    consensus=any(w.get("field_paint",{}).get("method")=="view_consensus"
                  for b in spec["buildings"] for w in b["walls"])
    records=[]
    from roof_courses import PitchSurvey
    caps=spec["detail_evidence"].get("hip_course_sources")
    pitches=PitchSurvey(spec["buildings"],survey,include_hips=caps is not None
                        ) if "roof_courses" in spec["detail_evidence"] else None
    from side_survey import SideSurvey,check as check_sides
    profiles="yard_profiles" in spec["detail_evidence"]
    connections=spec["detail_evidence"].get("connections")
    sides=SideSurvey(spec["buildings"],survey,layout,profiles=profiles,connections=connections is not None
                     ) if "revisited_buildings" in spec["detail_evidence"] else None
    from lawn_finish import Garden
    garden=Garden(spec["buildings"]) if "garden_cover" in spec["detail_evidence"] else None
    from end_aprons import Ends
    ends=Ends(spec["buildings"],layout,measure_shade=caps is not None
              ) if "end_aprons" in spec["detail_evidence"] else None
    if consensus or survey.get("revisits") or pitches is not None or sides is not None:
        fields,records=gather(folder,survey,spec["buildings"],layout,cameras,maps,load,seen,
                              replay=True,roofs=pitches,sides=sides,garden=garden,ends=ends)
    if ends is not None:
        if not survey.get("revisits") or ends.finish(spec["buildings"],fields,verify=True)!=spec["detail_evidence"]["end_aprons"]:
            raise ValueError("Changed end landing or garage evidence")
    elif any(b.get("end_apron") or any(w.get("textured_base") for w in b["walls"]) for b in spec["buildings"]):
        raise ValueError("Unreported ground geometry or stonework")
    cover=spec["detail_evidence"].get("garden_cover")
    if garden is not None and (not survey.get("revisits") or garden.finish()!=cover):
        raise ValueError("Ground cover evidence changed after measurement")
    found=sides.finish(fields) if sides is not None else {}
    if sorted(found)!=spec["detail_evidence"].get("revisited_buildings",[]):
        raise ValueError("Changed revisit list")
    check_sides(spec["buildings"],found)
    panels=spec["detail_evidence"].get("setback_panels")
    if panels is not None:
        from garage_frames import register as check_panels
        if not sides or not sides.garages.grids or sides.garages.read()!=panels:
            raise ValueError("Sectional apertures cannot be verified from the garage images")
        check_panels(spec["buildings"],panels,verify=True)
    elif any(b.get("garage_return") or any(w.get("stepped_panels") for w in b["walls"])
             for b in spec["buildings"]):
        raise ValueError("Unreported transverse garage")
    if connections is not None:
        from rail_finish import swatches
        if (not sides or sides.timber!=spec["detail_evidence"].get("rail_finish") or
                swatches(folder,sides.timber,verify=True)!=spec["detail_evidence"].get("timber_maps")):
            raise ValueError("The timber finish cannot be reproduced")
        expected=dict(joints=sum("roof_joint" in row for rows in found.values() for row in rows),
                      yard_cells=sum(len(row.get("cover",{}).get("cells",[]))
                                     for rows in found.values() for row in rows))
        if not profiles or connections!=expected:
            raise ValueError("Joint or terrain evidence changed after estimation")
    new_frames=[]
    if "revisit_frames" in spec["detail_evidence"]:
        from revisit_frames import refine
        new_frames=refine(spec["buildings"],layout,fields,verify=True)
        if new_frames!=spec["detail_evidence"]["revisit_frames"]:
            raise ValueError("Changed secondary frame list")
    elif any(w.get("revisit_openings")for b in spec["buildings"]for w in b["walls"]):
        raise ValueError("Extra frame missing its revisit record")
    if "occluded_heads" in spec["detail_evidence"]:
        from occluded_heads import register as check_heads
        if check_heads(spec["buildings"],fields,verify=True)!=spec["detail_evidence"]["occluded_heads"]:
            raise ValueError("Changed list of windows observed above occlusions")
    elif any(w.get("occluded_heads") for b in spec["buildings"] for w in b["walls"]):
        raise ValueError("Unreported observations above occlusions")
    if "screen_plants" in spec["detail_evidence"]:
        from screening import register as verify_plants
        if ends is None or verify_plants(spec["buildings"],ends,verify=True)!=spec["detail_evidence"]["screen_plants"]:
            raise ValueError("Changed foreground plant evidence")
    elif any(b.get("screen_plants") for b in spec["buildings"]):
        raise ValueError("Unreported foreground plants")
    if profiles:
        from yard_profiles import align_templates
        if align_templates(spec["buildings"],verify=True)!=spec["detail_evidence"]["yard_profiles"]:
            raise ValueError("Changed sill or grade evidence")
    if "panel_ribs" in spec["detail_evidence"]:
        from siding_rhythm import register as check_ribs
        if check_ribs(spec["buildings"],layout,fields,verify=True)!=spec["detail_evidence"]["panel_ribs"]:
            raise ValueError("Changed cladding pitch or orientation")
    elif any(w.get("panel_ribs")for b in spec["buildings"]for w in b["walls"]):
        raise ValueError("Unreported cladding")
    pitch_fits=pitches.finish() if pitches is not None else {}
    if caps is not None and caps!={bid:q["hip_sources"]for bid,q in pitch_fits.items()if q.get("hip_sources")}:
        raise ValueError("Roof end survey differs from observed course spacing")
    stored={b["id"]:b["roof_material_fit"] for b in spec["buildings"] if "roof_material_fit" in b}
    daylight={}
    carried={}
    physical="surface_fragments" in spec["detail_evidence"]
    if physical:
        from finish_fragments import fragments
        from glass_samples import register as register_glass
        if (not survey.get("revisits") or
                fragments(spec["buildings"],layout,fields,verify=True)!=spec["detail_evidence"]["surface_fragments"] or
                register_glass(spec["buildings"],fields,verify=True)!=spec["detail_evidence"].get("measured_lights")):
            raise ValueError("Changed material samples")
        if "glass_response" in spec["detail_evidence"]:
            from pane_finish import generate as glazing_atlas
            evidence=spec["detail_evidence"]
            layer=glazing_atlas(folder,spec["buildings"],fields,evidence["paired_daylight"],verify=True)
            if layer!=evidence["glass_response"]:
                raise ValueError("Glass response disagrees with the supplied views")
        elif any(w.get("glass_slots") for b in spec["buildings"] for w in b["walls"]):
            raise ValueError("Unregistered glass atlas")
    elif any(w.get("small_fragment") or w.get("measured_lights")
             for b in spec["buildings"] for w in b["walls"]):
        raise ValueError("Unverified material additions")
    if spec.get("photo3d_version",0)>=9:
        from coat_balance import calibrate, transfers
        fit=calibrate(spec["buildings"],light_finish=physical)
        if fit!=spec["detail_evidence"]["paired_daylight"]:
            raise ValueError("Unverified daylight calibration")
        daylight={(r["building"],r["edge"]):r for r in (fit or {}).get("assignments",())}
        carried=transfers(spec["buildings"],layout)
        if (carried!=spec["detail_evidence"]["roof_transfers"] or
                carried!={b["id"]:b["roof_transfer"] for b in spec["buildings"] if "roof_transfer" in b}):
            raise ValueError("Roof transfer must use an adjacent calibrated donor")
    if surfaces:
        applied=set()
        for f in surfaces["faces"]:
            if f["surface"]=="roof" and f["material"]=="slate_roof":
                reference=stored.get(f["building"],carried.get(f["building"],{}))
                if (f.get("course_pitch_m")!=reference.get("pitch_m") or
                        f.get("borrowed_courses")!=reference.get("donor")):
                    raise ValueError("Roof course spacing was not supplied to the exported surface")
            if "reflectance" in f:
                key=(f["building"],f["edge"])
                rgb=dict(f["reflectance"])
                gain=np.asarray(rgb.pop("gain"),float)
                if (f["surface"]!="facade" or rgb!=daylight.get(key) or key in applied or
                        gain.shape!=(3,) or not ((gain>=.80)&(gain<=1.60)).all()):
                    raise ValueError("Invalid measured wall response")
                applied.add(key)
        if applied!=set(daylight):
            raise ValueError("Wall calibration missing from exported atlas")
    if stored!=pitch_fits or sorted(stored)!=spec["detail_evidence"].get("roof_courses",[]):
        raise ValueError("Roof finish or raised arrays do not match source photographs")
    if records!=spec["detail_evidence"].get("revisits",[]):
        raise ValueError("Revisit registration, photo or depth differs from the captured measurements")
    wings,terraces=[],[]
    yards={(r["building"],r["edge"]):r for r in spec["detail_evidence"].get("yard_grades",[])}
    if len(yards)!=len(spec["detail_evidence"].get("yard_grades",[])):
        raise ValueError("Duplicate apron")
    pairs=spec["metric_capture"]["stereo"]["pairs"]
    counts, verified, roof_rows, partial, hints_used, landed = Counter(), [], [], [], [], []
    from field_paint import estimate as measure_pigment
    recovered={}
    for chart in (surfaces or {}).get("faces",[]):
        if chart.get("registered_paint"):
            key=(chart["building"],chart["edge"])
            if key in recovered or chart["surface"]!="facade" or chart["outcome"]!="local":
                raise ValueError("Invalid wall colour assignment")
            recovered[key]=chart
    pigment_checks=[]
    divided_lights=[]
    repeated_lights=[]
    for b in spec["buildings"]:
        bid = b["id"]
        if bid in layout:
            entry = layout[bid]
            verify_roof(b,entry,meshes[bid])
            if entry.get("wing_growth"):
                from wing_extension import verify as verify_wing
                verify_wing(b,entry,pairs,spec["buildings"])
                wings.append(dict(building=bid,**entry["wing_growth"]))
            if entry["hip"] or entry["wall_insets_m"] or entry.get("paired") or entry.get("extension"):
                roof_rows.append(dict(building=bid,hip=entry["hip"],wall_insets_m=entry["wall_insets_m"],
                                      paired=entry.get("paired")))
                if entry.get("extension"):
                    roof_rows[-1]["extension"]=entry["extension"]
        for i,w in enumerate(b["walls"]):
            key = (bid,i)
            chart=recovered.pop(key,None)
            if w.get("field_paint",{}).get("method")=="view_consensus":
                plane=layout.get(bid,{}).get("planes",{}).get(str(i),{})
                row=paint(b,i,fields.get(key,[]),plane)
                if not row or row!=w["field_paint"]:
                    raise ValueError("Facade consensus cannot be reproduced from the photographs")
            elif chart:
                plane=layout[bid]["planes"][str(i)]
                row=measure_pigment(b,i,seen.get(key,[]),plane)
            elif w.get("field_paint") and key in daylight:
                plane=layout[bid]["planes"][str(i)]
                if measure_pigment(b,i,seen.get(key,[]),plane)!=w["field_paint"]:
                    raise ValueError("Unverified daylight source")
            if chart:
                if (not row or row!=w.get("field_paint") or row!=chart["registered_paint"] or
                        chart["weight"]!=row["full_fraction"] or
                        chart["sources"]!={q["camera"]:q["distinct"] for q in row["witnesses"]}):
                    raise ValueError("The field paint cannot be replayed from the supplied photographs")
                pigment_checks.append(dict(building=bid,edge=i,**row))
            linked=[q for q in b.get("stereo_structures",[]) if q["kind"]=="porch" and q["edge"]==i]
            if linked!=([w["porch"]] if "porch" in w else []):
                raise ValueError("Unlinked terrace or access")
            if linked:
                from low_terrace import validate as verify_porch
                verify_porch(b,i,w,seen.get(key,[]),layout[bid],pairs)
                from yard_grade import verify as verify_grade
                if key not in yards:
                    raise ValueError("Missing ground beneath terrace")
                verify_grade(b,dict(w["porch"],yard=yards.pop(key)),pairs,meshes["village_ground"],
                             buildings=spec["buildings"] if profiles else ())
                terraces.append(dict(building=bid,**w["porch"]))
            if w.get("opening_evidence")=="reviewed":
                if (w.get("stereo_openings") or w.get("partial_openings") or w.get("belt_course")
                        or w.get("repeated_openings")):
                    raise ValueError("A manual opening was counted as automatic")
                continue
            groups = w.get("stereo_openings",[])
            if groups!=detail.get(key,{}).get("measured",[]):
                raise ValueError("Opening count changed on "+bid)
            patches = {p.camera:p for p in seen.get(key,[])}
            belt=w.get("belt_course")
            if belt!=detail.get(key,{}).get("belt_course"):
                raise ValueError("Changed belt course")
            if belt:
                grade=layout[bid]["planes"][str(i)]["grade"]
                trim=belt_course(list(patches.values()),frame(b,i)[3],b["height_m"],grade)
                if (not trim or dict(trim,edge=i)!=belt or w.get("apertures")!=[] or
                        belt.get("depth_source")!="inferred"):
                    raise ValueError("Unsupported horizontal siding")
            if w.get("coating_hint"):
                plane=layout[bid]["planes"][str(i)]
                pigment=coating_hint(list(patches.values()),w,plane,frame(b,i)[3],b["height_m"])
                if pigment!=w["coating_hint"] or not pigment or w["swatch"]!=pigment["swatch"]:
                    raise ValueError("Unsupported material hint")
                hints_used.append(dict(building=bid,edge=i,**pigment))
            for door in w.get("service_layout",{}).get("landing_access",[]):
                if door not in w["apertures"] or not any(q["kind"]=="stairs" and q["edge"]==i
                        and abs(q["top"]+.035-door["bottom"])<.002 and q["x"]==door["x"]
                        for q in b.get("stereo_structures",[])):
                    raise ValueError("The inferred door has no matching landing")
                landed.append(dict(building=bid,edge=i,opening=door))
            hints = w.get("partial_openings",[])
            if hints!=detail.get(key,{}).get("partial",[]):
                raise ValueError("Changed partial opening record")
            if hints:
                grade=layout[bid]["planes"][str(i)]["grade"]
                proposed=upper_strip(list(patches.values()),groups,frame(b,i)[3],b["height_m"],grade)
                for q in hints:
                    retired=any(q["opening"] in changed["retired"] for changed in w.get("revisit_openings",()))
                    if (q not in proposed or retired==(q["opening"] in w["apertures"]) or
                            q["height_source"]!="inferred" or any(g["opening"]==q["opening"] for g in groups)):
                        raise ValueError("Partial evidence cannot confirm a complete measured window")
                    if not retired:
                        partial.append(dict(building=bid,edge=i,**q))
            for a in detail.get(key,{}).get("removed",[]):
                if a["reason"]=="continuous_siding" and not belt:
                    raise ValueError("Removed opening without a verified band")
                if a["reason"]=="blank":
                    from facade_scan import flat_paint
                    if not a.get("cameras") or flat_paint(list(patches.values()),a["opening"])!=a["cameras"]:
                        raise ValueError("Unsubstantiated blank wall")
            repeated=w.get("repeated_openings",[])
            if repeated!=detail.get(key,{}).get("repeated",[]):
                raise ValueError("Changed repeated openings")
            if repeated or any("divisions" in g and not g.get("bright_panes") for g in groups):
                from mullions import replay
                grade=layout[bid]["planes"][str(i)]["grade"]
                length,height=frame(b,i)[3],b["height_m"]
                direct,predictions=replay(list(patches.values()),length,height,grade)
                if repeated and len(direct)!=sum(g.get("divisions")==3 for g in groups):
                    raise ValueError("Missing source stacks for an inferred opening")
                for record in repeated:
                    if (record not in predictions or record["opening"] not in w["apertures"] or
                            any(g["opening"]==record["opening"] for g in groups)):
                        raise ValueError("Repeated opening is unverified or counted as measured")
                    repeated_lights.append(dict(building=bid,edge=i,**record))
            bright=[]
            if any(g.get("bright_panes") for g in groups):
                from bright_panes import bright_triples
                grade=layout[bid]["planes"][str(i)]["grade"]
                length,height=frame(b,i)[3],b["height_m"]
                if b["stories"] != 1 or w.get("registered_openings"):
                    raise ValueError("Unsupported bright window source")
                bright=bright_triples(list(patches.values()),grade,length,height)
            gates=[]
            if any(g.get("paired_jambs") for g in groups):
                from garage_pairs import recover_gates
                grade=layout[bid]["planes"][str(i)]["grade"]
                length,height=frame(b,i)[3],b["height_m"]
                gates=recover_gates(list(patches.values()),grade,length,height)
            for g in groups:
                grade=layout[bid]["planes"][str(i)]["grade"]
                if g.get("paired_jambs"):
                    if (not any(dict(q,opening=as_opening(q,length,height,grade))==g for q in gates)
                            or bound_camera_pairs(g["witnesses"],patches)!=g["gap_m"]):
                        raise ValueError("Paired garage frames differ from the calibrated photographs")
                elif g.get("bright_panes"):
                    if (not any(dict(q,opening=as_opening(q,length,height,grade))==g for q in bright)
                            or bound_camera_pairs(g["witnesses"],patches)!=g["gap_m"]):
                        raise ValueError("Bright panes differ from their measured views")
                    divided_lights.append(dict(building=bid,edge=i,opening=g["opening"],divisions=3,
                                               bright_panes=True))
                elif "divisions" in g:
                    if (not any(dict(q,opening=as_opening(q,length,height,grade))==g for q in direct)
                            or bound_camera_pairs(g["witnesses"],patches)!=g["gap_m"]):
                        raise ValueError("Mullions and sight lines differ from the calibrated photographs")
                    divided_lights.append(dict(building=bid,edge=i,opening=g["opening"],divisions=g["divisions"]))
                else:
                    verify_witnesses(g,patches,grade,frame(b,i)[3],b["height_m"])
                op = g["opening"]
                if op not in w["apertures"]:
                    raise ValueError("A confirmed opening was lost before export")
                if op["kind"]=="shutter":
                    dark=op["x"] in w.get("dark_bays",[])
                    if dark!=("recess_m" in g) or dark==(op["x"] in w.get("sectional_centers",[])):
                        raise ValueError("Conflicting garage classifications")
                    if dark and not any("recess_m" not in row and row["opening"]["kind"]=="shutter"
                                        for row in groups):
                        raise ValueError("No corroborating adjacent gate for the recessed bay")
                counts["dark_bay" if "recess_m" in g else op["kind"]] += 1
                verified.append(dict(building=bid,edge=i,opening=op,cameras=[q["camera"] for q in g["witnesses"]]))
    if required and not verified:
        raise ValueError("No corroborated openings remain")
    if recovered:
        raise ValueError("Pigment assigned to a missing wall")
    report=dict(kinds=dict(counts),openings=verified,roof_checks=roof_rows,structures=verify_structures(spec,meshes),
                wall_planes=sum(len(row["planes"]) for row in layout.values()),
                scope="fit photographs and exported geometry, no claim about unobserved surfaces")
    if yards:
        raise ValueError("Orphaned apron")
    if wings!=spec["layout_fit"].get("wing_growth",[]):
        raise ValueError("Changed wing list")
    if wings:
        report["wing_growth"]=wings
    if caps:
        report["hip_course_sources"]=caps
    from terminal_returns import check as check_terminals
    check_terminals(folder,spec,survey,meshes)
    if spec["layout_fit"].get("terminal_returns"):
        report["terminal_returns"]=spec["layout_fit"]["terminal_returns"]
    if panels:
        report["setback_panels"]=panels
    # An older run can have an empty list of links but no ground survey.
    # Keep the optional Ends sampler separate from this list.
    end_links=spec["layout_fit"].get("end_transitions",[])
    if end_links or any("end_transition" in b or "return_edge" in b for b in spec["buildings"]):
        from end_returns import verify as verify_ends
        verify_ends(spec["buildings"],layout,end_links,pairs,cameras,maps)
        report["end_transitions"]=end_links
    if terraces:
        report["terraces"]=terraces
    if found:
        report["revisit_structures"]=found
    if new_frames:
        report["revisit_openings"]=new_frames
    if "panel_ribs" in spec["detail_evidence"]:
        report["panel_ribs"]=spec["detail_evidence"]["panel_ribs"]
    if cover:
        report["garden_cover"]=dict(cell_m=cover["cell_m"],cells=len(cover["cells"]),
             dry_cells=sum(cell[6]>.10 for cell in cover["cells"]),inferred=cover["inferred"])
    if ends is not None:
        report["end_aprons"]=spec["detail_evidence"]["end_aprons"]
    if spec["detail_evidence"].get("screen_plants"):
        report["screen_plants"]=spec["detail_evidence"]["screen_plants"]
    if records:
        report["revisit_photographs"]=len(records)
    if pitch_fits:
        report["roof_courses"]=[dict(building=k,step_m=r["pitch_m"],cameras=len(r["courses"]),
            fittings=sum(len(f["fittings"]) for f in r["rows"]))for k,r in pitch_fits.items()]
    if daylight:
        report["reflectance_sources"]=dict(Counter(r["source"] for r in daylight.values()))
    for key in ("surface_fragments","measured_lights","yard_profiles","connections","rail_finish","timber_maps","occluded_heads"):
        if spec["detail_evidence"].get(key):
            report[key]=spec["detail_evidence"][key]
    if carried:
        report["inferred_roof_courses"]=carried
    if partial:
        report["partial_windows"]=partial
    if divided_lights:
        report["divided_windows"]=divided_lights
    if "Detail_Window_LightPanes" in meshes or any(q.get("bright_panes") for q in divided_lights):
        from bright_panes import verify_pane_boxes
        report["bright_pane_solids"]=verify_pane_boxes(spec["buildings"],meshes)
    if repeated_lights:
        report["inferred_repeated_windows"]=repeated_lights
    if landed:
        report["inferred_stair_doors"]=landed
    if hints_used:
        report["finish_family_only"]=hints_used
    if pigment_checks:
        report["registered_paint"]=pigment_checks
    if spec["layout_fit"].get("adjoined_hips"):
        report["adjoined_hips"]=verify_caps(spec,layout)
    if spec["layout_fit"].get("aligned_rows") or any(b.get("aligned_group") for b in spec["buildings"]):
        from aligned_rows import verify as verify_rows
        report["aligned_rows"]=verify_rows(spec)
    if spec["detail_evidence"].get("basins"):
        report["basins"]=verify_basins(spec,meshes,allowed)
    if spec["detail_evidence"].get("through_walls"):
        from courtyard_visibility import verify
        report["clear_sightlines"]=verify(spec["courtyard_walls"],spec["detail_evidence"]["through_walls"],
                                           cameras,maps)
    return report
