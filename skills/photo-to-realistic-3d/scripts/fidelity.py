"""Measure geometric agreement and angular evidence separately from automatic mesh acceptance."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.optimize import linear_sum_assignment

from projection import iou, project


def read(path):
    return json.loads(path.read_text("utf-8"))


def actual_roofs(spec, meshes):
    """Project upward-facing roof triangles, excluding party walls, window returns and gable ends."""
    roofs = {}
    for b in spec["buildings"]:
        tri = meshes[b["id"]]
        eave = b["points_3d"][0][1]
        for f in b.get("revisit_structures",()):
            if f["kind"]=="lower_landing":
                eave=min(eave,f["roof_fit"]["low_m"])
        n = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        roof = (tri[:,:,1].min(axis=1)>=eave-.0001) & (n[:,1]>.1*np.linalg.norm(n,axis=1))
        planes = tri[roof]
        if not len(planes):
            raise ValueError(f"No actual roof for {b['id']}")
        xy,z=project(planes,spec['cameras'][0])
        pieces=[Polygon(p) for p,depth in zip(xy,z) if depth.min()>.1]
        roofs[b["id"]]=unary_union(pieces)
    return roofs


def measured_details(spec, meshes):
    """Check edited reveals and panel thickness against vertices of the exported GLB."""
    from scipy.spatial import cKDTree
    defects = []
    tested = Counter()
    trees = {}

    def require(name, coordinates, key):
        if name not in meshes:
            defects.append(key)
            return
        if name not in trees:
            trees[name] = cKDTree(meshes[name].reshape(-1, 3))
        if trees[name].query(np.asarray(coordinates))[0].max() > .003:
            defects.append(key)

    for b in spec["buildings"]:
        bid = b["id"]
        base = np.asarray(b["points_3d"], float).copy()
        base[:, 1] = 0.
        for i, wall in enumerate(b["walls"]):
            if not wall.get("apertures") and not wall.get("observed_sign"):
                continue
            start = base[i]
            along = base[(i+1) % len(base)]-start
            along /= np.linalg.norm(along)
            n = np.array([-along[2], 0., along[0]])
            if n@(start-base.mean(0)) < 0:
                n *= -1
            for j, opening in enumerate(wall.get("apertures", [])):
                tested["apertures"] += 1
                # Each pocket must have both a rim and its matching inner return.
                corners = [start+along*(opening["x"]+sign*opening["width"]*.5)+
                           [0., opening["bottom"]+height, 0.]-n*depth
                           for sign in (-1,1) for height in (0., opening["height"])
                           for depth in (0., opening["depth"])]
                require(bid, corners, f"{bid}/edge-{i}/opening-{j}")
                if opening["x"] in wall.get("dark_bays",()) and opening["kind"]=="shutter":
                    tested["dark_bays"] += 1
                    rear = [start+along*(opening["x"]+sx*(opening["width"]-.02)*.5)+
                            [0.,opening["bottom"]+.5*opening["height"]+sy*(opening["height"]-.02)*.5,0.]
                            -n*(opening["depth"]-.027+dz) for sx in (-1,1) for sy in (-1,1)
                            for dz in (-.0275,.0275)]
                    require("Detail_Recess_Limits",rear,f"{bid}/edge-{i}/bay-{j}")
                if opening.get("kind") == "shutter" and opening["x"] in wall.get("sectional_centers", ()):
                    tested["sectional_doors"] += 1
                    step = (opening["height"]-.032)/4
                    for band in range(4):
                        panel = [start + along*(opening["x"]+side*(opening["width"]-.044)*.5)
                                 + [0.,opening["bottom"]+.016+(band+.5)*step+end*(step-.014)*.5,0.]
                                 - n*(opening["depth"]-depth)
                                 for side in (-1,1) for end in (-1,1) for depth in (.019,.053)]
                        require("Detail_Garage_Panels",panel,f"{bid}/edge-{i}/door-{j}/band-{band}")
                    seal = [start + along*(opening["x"]+side*(opening["width"]-.016)*.5)
                            + [0., opening["bottom"]+.5*opening["height"]+end*(opening["height"]-.012)*.5, 0.]
                            - n*(opening["depth"]-depth)
                            for side in (-1,1) for end in (-1,1) for depth in (.002,.018)]
                    require("Detail_Garage_Seals",seal,f"{bid}/edge-{i}/door-{j}/seal")
            if wall.get("observed_sign"):
                tested["signs"] += 1
                sign = wall["observed_sign"]
                corners = [start+along*(sign["x"]+sign["width"]*a)+n*b+[0., sign["y"]+v, 0.]
                           for a in (-.5, .5) for b in (.08, .18) for v in (-.26, .26)]
                require("Detail_ShopSign_Red", corners, f"{bid}/edge-{i}/sign")
        for array in b.get("solar_arrays", []):
            tested["panels"] += 1
            q = np.asarray(array["corners"], float)
            n = np.cross(q[1]-q[0], q[3]-q[0])
            n /= np.linalg.norm(n)
            if n[1] < 0.:
                n *= -1
            require("Detail_Solar_Collectors", np.vstack([q, q-n*.075]), bid+"/array-"+array["id"])
    return dict(checked=dict(tested), defects=defects, tolerance_m=.003)


def score_roofs(shapes, marks):
    from shapely import STRtree
    keys=list(shapes)
    areas=[Polygon(m["polygon"]) for m in marks]
    tree=STRtree([shapes[k] for k in keys])
    scores=np.zeros((len(areas),len(keys)))
    for i,shape in enumerate(areas):
        for j in tree.query(shape):
            scores[i,j]=iou(shape,shapes[keys[j]])
    reserved=set()
    for i,row in enumerate(marks):
        if "building" in row:
            j=keys.index(row["building"])
            if j in reserved:
                raise ValueError("Duplicate forced association")
            reserved.add(j)
            matched=scores[i,j]
            scores[i,:]=0.
            scores[:,j]=0.
            scores[i,j]=matched
    ii,jj=linear_sum_assignment(-scores)
    matches={int(i):int(j) for i,j in zip(ii,jj) if scores[i,j]>.01}
    rows=[]
    for i,row in enumerate(marks):
        j=matches.get(i)
        if "building" in row:
            j=keys.index(row["building"])
        rows.append(dict(id=row["id"],building=keys[j] if j is not None else None,
                         iou=round(float(scores[i,j]),5) if j is not None else 0.))
    values=[r["iou"] for r in rows]
    return dict(count=len(rows),matched=sum(bool(r["building"]) for r in rows),
                median=round(float(np.median(values)),5) if rows else None,
                mean=round(float(np.mean(values)),5) if rows else None,
                above_half=sum(x>=.5 for x in values),rows=rows)


def _clip(poly,z_min=.05):
    if poly[:,2].min()>z_min:
        return poly
    result=[]
    for start,end in zip(np.roll(poly,1,axis=0),poly):
        if (start[2]>z_min)!=(end[2]>z_min):
            result.append(start+(z_min-start[2])/(end[2]-start[2])*(end-start))
        if end[2]>z_min:
            result.append(end)
    return np.asarray(result)


def visible_chart_counts(charts, frame, width=320):
    """Rasterize the nearest face of the uncut building envelopes using perspective-correct plane depths."""
    h=round(width*.625)
    eye=np.asarray(frame["eye"],float)
    forward=np.asarray(frame["target"],float)-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,1.,0.])
    right/=max(1.e-8,np.linalg.norm(right))
    rotation=np.array([right,np.cross(forward,right),forward])
    focal=width*frame["lens_mm"]/36.
    cx,cy=width/2,h/2
    x=(np.arange(width)+.5-cx)/focal
    y=(np.arange(h)+.5-cy)/focal
    depth=np.full((h,width),np.inf)
    ids=np.full((h,width),-1,np.int32)
    for idx,(xyz,n) in enumerate(charts):
        local=(xyz-eye)@rotation.T
        normal=rotation@n
        plane=float(local[0]@normal)
        if plane>=-.00001 or local[:,2].max()<=.05:
            continue
        clipped=_clip(local)
        if len(clipped)<3:
            continue
        pix=clipped[:,:2]/clipped[:,2:]*focal+[cx,cy]
        x0,y0=np.maximum(np.floor(pix.min(axis=0)).astype(int),0)
        x1,y1=np.minimum(np.ceil(pix.max(axis=0)).astype(int),[width,h])
        if x1<=x0 or y1<=y0:
            continue
        # Test edge functions at pixel centers instead of inflating every distant wall by a pixel.
        u=x[x0:x1][None,:]
        v=y[y0:y1,None]
        den=normal[0]*u+normal[1]*v+normal[2]
        z=plane/np.minimum(den,-1.e-9)
        d=depth[y0:y1,x0:x1]
        good=(den<0)&(z<d)&(z>.05)
        if not good.any():
            continue
        points=clipped[:,:2]/clipped[:,2:]
        nxt=np.roll(points,-1,axis=0)
        winding=np.sign(np.sum(points[:,0]*nxt[:,1]-points[:,1]*nxt[:,0]))
        for (a,b),(c,e) in zip(points,nxt):
            good &= winding*((c-a)*(v-b)-(e-b)*(u-a))>=-1.e-10
        d[good]=z[good]
        ids[y0:y1,x0:x1][good]=idx
    return np.bincount(ids[ids>=0],minlength=len(charts))


def angles(spec, faces, evidence, frames, width=320):
    by_index={r["index"]:r for r in evidence}
    ref=spec["cameras"][0]
    eye=-np.asarray(ref['r_cw']).T@ref['t_cw']
    charts=[]
    wall=np.zeros(len(faces),bool)
    local,shared,away,extra=(wall.copy() for _ in range(4))
    area_factor=np.ones(len(faces),float)
    for i,f in enumerate(faces):
        xyz=np.asarray(f["origin_3d"])+np.asarray(f["st_poly"])@np.asarray([f["u_span_3d"],f["v_span_3d"]])
        n=np.asarray(f["normal_world"])
        charts.append((xyz,n))
        if f['role']=='bottom':
            continue
        e=by_index[i]
        if (e['building'],e['edge'],e['surface'])!=(f['building_id'],f['edge_index'],f['wall_role']):
            raise ValueError("Surface evidence points at another face")
        if f['wall_role']!='facade':
            continue
        wall[i]=True
        local[i]=e["outcome"]=="local"
        if e.get("registered_paint"):
            q=e["registered_paint"]
            area_factor[i]=q["full_fraction"]
            if (not local[i] or not .065<=area_factor[i]<=1. or
                    round(q["support_cells"]/q["gross_cells"],6)!=area_factor[i]):
                raise ValueError("Invalid fractional wall-paint coverage")
        shared[i]=e["outcome"]=="same_building"
        extra[i]=any(k!="ref" and n>0 for k,n in e.get("sources",{}).items())
        away[i]=n@(eye-xyz.mean(axis=0))<=0.
    rows=[]
    for frame in frames[:24]:
        counts=visible_chart_counts(charts,frame,width)
        total=int(counts[wall].sum())
        def part(mask):
            return round(float(counts[mask].sum())/max(1,total),5)
        # The largest *unmeasured* wall charts actually visible from here
        # are actionable capture targets. Count neither roofs nor hidden walls.
        missing = np.flatnonzero(wall & ~local & (counts > 0))
        ordered = sorted(missing, key=lambda i: -int(counts[i]))[:6]
        targets = [dict(building=faces[i]["building_id"], edge=int(faces[i]["edge_index"]),
                        fraction=round(int(counts[i])/max(1, total), 5),
                        reason=by_index[i].get("reason", "unknown")) for i in ordered]
        def weighted(mask):
            return round(float(counts[mask]@area_factor[mask])/max(1,total),5)
        missing_area=counts[local]@(1.-area_factor[local])
        base=round(float(counts[wall&~local&~shared].sum()+missing_area)/max(1,total),5)
        rows.append(dict(degrees=frame['degrees'],pixels=total,local=weighted(local),targets=targets,
                         same_building=part(shared),base=base,
                         away_from_input=part(away),supplement=weighted(extra)))
    definition="Screen area of visible uncut main wall charts; excludes openings, props and vegetation. Local is a paint measurement, not texture fidelity."
    if (area_factor<1.).any():
        definition+=" Two-view pigment fallback is prorated by supported cells divided by gross wall cells."
    return dict(width=width,definition=definition,
                views=rows,weak_angles=[r['degrees'] for r in rows if not r['pixels'] or r['local']<.05])


def appearance(image, original):
    rendered=cv2.imread(str(image))
    source=cv2.imread(str(original))
    if rendered is None or source is None:
        raise ValueError("Missing view for comparison")
    expected=cv2.resize(source,rendered.shape[1::-1],interpolation=cv2.INTER_AREA)
    def lum(p):
        return cv2.GaussianBlur(cv2.cvtColor(p,cv2.COLOR_BGR2GRAY).astype(np.float32),(5,5),1.)
    a,b=lum(rendered),lum(expected)
    norm=lambda im:(im-im.mean())/max(float(im.std()),1.)
    return dict(luma_corr=round(float((norm(a)*norm(b)).mean()),4),
                mae_luma=round(float(np.abs(a-b).mean()),2))

def supplemental_boxes(spec, survey):
    """Bind a side-view vehicle to decoded camera input, independent of the order of fit frames."""
    digests = {f"survey_{i:02d}":v["sha256"] for i,v in enumerate(survey.get("views", []))
               if v["role"] == "fit" and v["provenance"] == "photo"}
    return [[digests[c["source_view"]], *c["view_box"]] for c in spec["parked_cars"] if c.get("source_view")]


def baseline_data(root, photo_hash):
    """Read immutable acceptance facts only. No previous mesh or layout reaches the new build."""
    from validate import check_run
    from photo3d_geometry import sha
    manifest=read(root/"run.json")
    if manifest.get("source_sha256")!=photo_hash:
        raise ValueError("Regression baseline is for a different photograph")
    audited=check_run(root)
    if audited["status"]!="pass":
        raise ValueError("Failed or modified regression baseline")
    f=root/manifest["selected"]
    spec=read(f/"village_spec.json")
    report=audited.get("fidelity",{})
    return dict(manifest_sha256=sha(root/"run.json"),reference=audited["reference"],
                local=read(f/"bake.json")["photo_facade_faces"],
                boxes=[c['source_box'] for c in spec['parked_cars'] if c.get("source_box")],
                supplemental_boxes=supplemental_boxes(spec, read(f/"survey.json") if (f/"survey.json").exists() else {}),
                tree_boxes=[t['source_box'] for t in spec["trees"] if t.get('source_box')],
                survey_sha256=manifest.get('survey_sha256'),
                roof_median=report.get("roof_evidence",{}).get("median"),
                camera=read(f/"qc/camera_check.json") if (f/"qc/camera_check.json").exists() else None)


def dropped(old, objects):
    seen={tuple(o['source_box']) for o in objects if o.get('source_box')}
    return [box for box in old if tuple(box) not in seen]


def pose_separation(a, b, center):
    """Azimuth change about the reconstructed block, independent of camera roll or crop."""
    def bearing(camera):
        eye = -np.asarray(camera["r_cw"]).T @ camera["t_cw"]
        delta = (eye - center)[[0, 2]]
        return math.atan2(delta[1], delta[0]) if np.linalg.norm(delta) >= .5 else None
    x, y = bearing(a), bearing(b)
    if x is None or y is None:
        return 0.
    return round(abs(math.degrees(math.atan2(math.sin(x-y), math.cos(x-y)))), 3)


def evidence_by_camera(spec, faces, walls, photos):
    camera = spec["cameras"][0]
    eye = -np.asarray(camera["r_cw"]).T @ camera["t_cw"]
    center = np.median([np.mean(b["points_3d"], axis=0) for b in spec["buildings"]], axis=0)
    used = [camera] + [v for v in photos.values() if not v["holdout"]]
    by_source = {}
    for k, v in photos.items():
        votes = [q for q in walls if q["outcome"] == "local" and q.get("sources", {}).get(k, 0) >= 12]
        unseen = 0
        for q in votes:
            face = faces[q["index"]]
            normal = np.asarray(face["normal_world"])
            if normal @ (eye - face["origin_3d"]) <= 0.:
                unseen += 1
        by_source[k] = dict(local_walls=len(votes), away_walls=unseen,
                            azimuth_from_reference=pose_separation(camera, v, center),
                            nearest_fit_azimuth=min(pose_separation(c, v, center) for c in used if c is not v))
    return by_source


def decide(report, goal, comparison=None):
    """Engineering thresholds are declared before a run. Only requested evidence classes may pass."""
    errors=[]
    review=[]
    roof=report['roof_evidence']
    if not roof['count']:
        review.append("no_roof_outlines")
    elif roof["median"]<.50 or roof["matched"] < .65*roof["count"]:
        review.append("weak_roof_alignment")
    if report["reference"]["luma_corr"]<.25 or report["reference"]["mae_luma"]>50:
        review.append("weak_photo_alignment")
    if not report['surface_summary']['wall_outcomes'].get("local"):
        review.append("no_local_paint")
    photos = [v for v in report["fit_views"].values() if v["provenance"] == "photo"]
    if not photos:
        review.append("no_registered_supplement")
    elif not any(v.get("azimuth_from_reference", 0) >= 30 and v.get("away_walls", 0) for v in photos):
        review.append("no_new_wall_observation")
    if any(v["provenance"]!="photo" for v in report["fit_views"].values()):
        review.append("synthetic_fit")
    independent = [v for v in report["holdouts"].values() if v["provenance"] == "photo"]
    if not independent:
        review.append("no_independent_views")
    elif any(v.get("nearest_fit_azimuth", 0) < 12 for v in independent):
        review.append("repeated_viewpoint")
    if any(v["provenance"]!="photo" for v in report["holdouts"].values()):
        review.append("synthetic_holdout")
    if any(v["luma_corr"]<.25 or v["mae_luma"]>50 for v in independent):
        review.append("weak_holdout_alignment")
    if "angular" in report and report["angular"]["weak_angles"]:
        review.append("weak_wall_angles")
    if report.get("missing_boxes") or report.get("missing_tree_boxes") or report.get("missing_supplemental_boxes"):
        errors.append("missing_protected_objects")
    if report.get("unresolved_edits"):
        errors.append("unresolved_edits")
    if report.get("export_details", {}).get("defects"):
        errors.append("missing_measured_geometry")
    if report.get("bad_projection"):
        errors.append("reference_camera_mismatch")
    if comparison:
        current,previous=report['reference'],comparison["reference"]
        if current["luma_corr"]+.015<previous["luma_corr"] or current["mae_luma"]>previous["mae_luma"]+1.0:
            errors.append("reference_regression")
        if report["surface_summary"]["wall_outcomes"].get("local",0)<comparison["local"]:
            errors.append("wall_evidence_regression")
        if (comparison.get('roof_median') is not None and comparison.get('survey_sha256')==report.get('survey_sha256')
                and (roof["median"] is None or roof["median"]+.001<comparison["roof_median"])):
            errors.append("roof_evidence_regression")
    if goal in ("reference","multiview"):
        errors.extend(s for s in review if s in ("no_roof_outlines","weak_roof_alignment",
                                                "weak_photo_alignment","no_local_paint") or goal=="multiview")
    return sorted(set(errors)),review


def check_cpu_passes(folder,settings,with_orbit):
    """Validate the per-stage backend, not just the device flag on the final orbit."""
    def check(row,n,denoise="OPENIMAGEDENOISE"):
        if row!={"engine":"CYCLES","device":"CPU","denoise":denoise,
                "gpu_denoising":False,"compositing":False,"threads":settings["threads"],"samples":n}:
            raise ValueError("Missing or inconsistent CPU render record")
    light=read(folder/"sun_fit.json")["render_policy"]
    check(light["search"],2,"OFF")
    check(light["finalists"],6)
    records=read(folder/"qc/renderer.json")
    meta=read(folder/"qc/rendered_meta.json")
    if set(records)!=set(meta) or not {"01_ref_raw.png","06_rear_180.png"}.issubset(records):
        raise ValueError("Missing CPU rendering records for comparison frames")
    for row in records.values():
        check(row,6)
    if with_orbit:
        orbit=read(folder/"orbit/views.json")
        if orbit["device"]!="CPU" or orbit["renderer"]!="CYCLES":
            raise ValueError("Expected a CPU orbit")
        check(orbit.get("render_policy"),settings["samples"])
    return dict(device="CPU",engine="CYCLES",comparison_frames=len(records),
                orbit_verified=bool(with_orbit),gpu_denoising=False)


def assess(folder, settings, spec, meshes, checked_frames):
    from photo3d_geometry import sha
    survey=read(folder/'survey.json')
    if settings.get("facade_revision") or spec.get("detail_evidence",{}).get("facade_revision"):
        from facade_revision import verify_revision
        verify_revision(spec,survey,settings)
    surfaces=read(folder/'surface_evidence.json')
    faces=read(folder/'uv_atlas_map.json')['faces']
    camera=read(folder/'qc/camera_check.json')
    views=read(folder/'qc/qc_metrics.json')
    layout=spec["layout_fit"]
    past=settings.get("baseline")
    expected=layout["protected_vehicle_boxes"]+(past["boxes"] if past else [])
    trees=layout["protected_tree_boxes"]+(past.get("tree_boxes",[]) if past else [])
    edits=[q['id'] for q in survey["roofs"] if set(q)-{"id","polygon","score"} and q["id"] in layout["unmatched"]]
    reference=appearance(folder/"qc/01_ref_raw.png",folder/"ref_clean.png")
    if reference!=views["01_ref_compare"]:
        raise ValueError("Reference measurements do not match original and rendered pixels")
    summary=surfaces['summary']
    walls=[row for row in surfaces['faces'] if row['surface']=='facade']
    if (Counter(row["outcome"] for row in walls)!=summary['wall_outcomes'] or
            summary!=read(folder/'bake.json')['surfaces']):
        raise ValueError("Inconsistent material audit")
    photos={c['cam_key']:c for c in spec["cameras"] if c.get("survey_view")}
    if len(photos)!=len(survey["views"]) or "01_ref_raw.png" not in camera:
        raise ValueError("Camera evidence is incomplete")
    if "calibration" in survey:
        from metric_pose import verify_capture
        primary = verify_capture(survey)
        capture = spec.get("metric_capture") or {}
        if (capture.get("registration") != primary["registration"] or
                not np.allclose(primary["r"],spec["cameras"][0]["r_cw"],atol=1.e-6) or
                not np.allclose(primary["t"],spec["cameras"][0]["t_cw"],atol=1.e-5)):
            raise ValueError("The calibrated reference was changed")
        support = {0}|{i+1 for i,v in enumerate(survey["views"]) if v["role"]=="fit"}
        for pair in capture["stereo"]["pairs"]:
            if not set(pair["pair"]).issubset(support):
                raise ValueError("A test view entered stereo reconstruction")
    if settings.get("audit_revision",1) >= 2:
        sun = read(folder/"sun_fit.json")
        record = sun["selected"]
        if spec.get("sky_fit")!=record.get("sky"):
            raise ValueError("Saved sky differs from the calibrated scene")
        if (record not in sun["full_resolution"] or abs(record["correlation"]-reference["luma_corr"]) > .006 or
                abs(record["mae"] - reference["mae_luma"]) > .35):
            raise ValueError("Lighting preflight and full-resolution render disagree")
    fit,holdout={},{}
    evidence = evidence_by_camera(spec, faces, walls, photos)
    for idx,view in enumerate(survey["views"]):
        key=f"survey_{idx:02d}"
        c=photos[key]
        test=view["role"]=="holdout"
        if (c["holdout"]!=test or c["allow_facade_bake"]==test or c["survey_id"]!=view["id"] or
                c.get("provenance")!=view.get("provenance") or
                c["registration"]["checks"]<3 or c["registration"]["inliers"]<6):
            raise ValueError("Invalid view membership or pose check")
        if "calibration" in survey:
            from metric_pose import checked_camera
            observed=checked_camera(view["calibration"],view["size"],idx+1,support)
            if (not np.allclose(c["r_cw"],observed["r"]) or not np.allclose(c["t_cw"],observed["t"])
                    or observed["registration"]!=c["registration"]):
                raise ValueError("Changed calibration in "+key)
        if view["file"] not in (key+".png",key+".jpg") or sha(folder/view["file"])!=view["sha256"]:
            raise ValueError("Unexpected or modified view source")
        if test and any(key in q.get('sources',{}) or any(m['camera']==key for m in q["samples"]) for q in surfaces['faces']):
            raise ValueError("Holdout leaked into surface sampling")
        path=key+"_raw.png"
        if path not in camera:
            raise ValueError("Supplementary camera was not rendered")
        values=appearance(folder/"qc"/path,folder/view["file"])
        if values!=views[key+"_compare"]:
            raise ValueError("Different supplementary comparison data")
        (holdout if test else fit)[key]=dict(provenance=view["provenance"],**values,**c["registration"],**evidence[key])
    result=dict(scope=settings["quality"],photorealism="unverified",survey_source=spec["survey_source"],
                survey_sha256=settings.get("survey_sha256"),reference=reference,fit_views=fit,holdouts=holdout,
                missing_supplemental_boxes=[r for r in (past or {}).get("supplemental_boxes",[])
                                            if r not in supplemental_boxes(spec, survey)],
                bad_projection=[k for k,v in camera.items() if not 0<=v["max_error_px"]<=.25],
                missing_boxes=dropped(expected,spec['parked_cars']),missing_tree_boxes=dropped(trees,spec["trees"]),
                unresolved_edits=edits, surface_summary=summary,details=spec["detail_evidence"],
                recovered_roofs=layout.get("recovered", []),export_details=measured_details(spec, meshes),
                merged_roofs=layout.get("joined",[]),metric_capture=spec.get("metric_capture"),
                street={k:v for k,v in spec.get("measured_street",{}).items() if k!="centers"},
                roof_comparison="same_input_constraints" if survey["roofs"] else "not_available",
                lighting=read(folder/"sun_fit.json")["selected"],
                roof_evidence=score_roofs(actual_roofs(spec,meshes),survey['roofs']))
    if settings.get("stereo_revision")==1:
        from facade_checks import audit
        checks = audit(folder,settings,spec,survey,meshes,surfaces)
        if checks is not None:
            result["stereo_detail"] = checks
    detector = survey.get("detector")
    if isinstance(detector, dict) and "roof_intake" in detector:
        from survey import validate_annotations
        intake = detector["roof_intake"]
        # Preserve a second, ungrouped reading. A possible ground object or
        # clipped edge is still listed here, even when not used as an envelope.
        original = validate_annotations(dict(survey, roofs=intake["raw"]), survey["size"])
        retained = {r["id"] for r in survey["roofs"]}
        removed = [r["part"] for r in intake["joined"]] + [r["id"] for r in intake["set_aside"]]
        if (survey["source"] != "machine" or
                any(r["parent"] not in retained for r in intake["joined"]) or
                retained.union(removed) != {r["id"] for r in original["roofs"]} or
                len(retained)+len(removed) != len(original["roofs"])):
            raise ValueError("Inconsistent original roof grouping record")
        result.update(roof_comparison="same_input_grouped_constraints",
                      raw_roof_evidence=score_roofs(actual_roofs(spec, meshes), original["roofs"]),
                      roof_grouping={k:v for k,v in intake.items() if k != "raw"})
    if settings.get("cpu_only"):
        result["cpu_rendering"]=check_cpu_passes(folder,settings,checked_frames)
    if checked_frames:
        manifest=read(folder/"orbit/views.json")
        sun=result["lighting"]
        if manifest.get("sun")!=[round(sun[k],3) for k in ("azimuth","elevation","energy")]:
            raise ValueError("Orbit sun differs from the selected physical light")
        if manifest.get("sky_fit")!=sun.get("sky"):
            raise ValueError("Orbit sky differs from the calibrated scene")
        result['angular']=angles(spec,faces,surfaces["faces"],manifest["frames"])
    issues,review=decide(result,settings["quality"],past)
    result.update(errors=issues,review=review,status="fail" if issues else "needs_evidence" if review else "measured")
    return result


def extra_files(folder, *, gallery=True):
    names=["survey.json","surface_evidence.json","uv_atlas_map.json","bake.json","qc/camera_check.json","sun_fit.json",
           "reference_depth.npy","surface_masks.npz"]
    if (folder/"qc/renderer.json").is_file():
        names.extend(["qc/renderer.json","qc/rendered_meta.json"])
    if gallery:
        names += ["buildings.html", "repair_plan.json", "index.html", "qc/01_ref_compare.png"]
    survey=read(folder/'survey.json')
    for index,row in enumerate(survey.get("revisits",())):
        if row["file"]!=f"revisit_{index:02d}.png":
            raise ValueError("Invalid revisit filename")
        names.append(row["file"])
        if index%3==0:
            names.append(f"revisit_range_{index//3:02d}.npz")
    for i,v in enumerate(survey["views"]):
        key=f"survey_{i:02d}"
        if v["file"] not in (key+".jpg",key+".png"):
            raise ValueError("Invalid supplemental filename")
        names.extend([v["file"],"qc/"+key+"_raw.png"])
    return names
