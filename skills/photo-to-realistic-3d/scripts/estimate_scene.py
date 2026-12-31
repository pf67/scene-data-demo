"""Portable estimate stage. Attach evidence before baking or constructing the terrain."""
from __future__ import annotations
import json
import os
import sys

import numpy as np

from preflight import runtime
from stages import save
from roof_context import refine_roofs
from survey import register_views


def refresh_walls(buildings, road):
    from reconstruct_from_photo import _edge_neighbor_gap, local_road_frame
    polys=[np.array(b['footprint_xz'],float) for b in buildings]
    cl=np.asarray(road['centerline_xz'],float)
    for i,(b,p) in enumerate(zip(buildings,polys)):
        center=p.mean(axis=0)
        _,sd,_,_,_=local_road_frame(center,cl)
        b['road_distance_m']=round(abs(float(sd)),2)
        for ei,wall in enumerate(b['walls']):
            a=p[ei]
            end=p[(ei+1)%4]
            u=end-a
            length=float(np.linalg.norm(u))
            normal=np.array([-u[1],u[0]])/length
            if normal@((a+end)*.5-center)<0.:
                normal*=-1
            gap=float(_edge_neighbor_gap(a,end,i,polys))
            wall.update(length_m=round(length,2),outward_xz=normal.round(4).tolist(),
                        neighbor_gap_m=round(gap,2),role='party_wall' if gap<1.15 else 'facade')


def reviewed_geometry(b,row):
    if 'height_m' in row:
        b.update(height_m=row['height_m'],height_source='reviewed')
        for pt in b['points_3d']:
            pt[1]=row['height_m']
    if 'stories' in row:
        b['stories']=row['stories']
    if 'ridge_rise' in row:
        rise=row['ridge_rise']
        b.update(ridge_rise=rise,roof_profile_source="reviewed",has_eave_overhang=rise>.05,
                 has_parapet=rise<=.05,archetype='gable_slate_tile' if rise>.05 else 'flat_parapet',
                 roof_swatch='slate_roof' if rise>.05 else 'concrete_roof')
    if 'roof_swatch' in row:
        b['roof_swatch']=row['roof_swatch']
    if 'wall_swatch' in row:
        b['wall_swatch']=b['side_wall_swatch']=row['wall_swatch']
    if 'height_m' in row or 'stories' in row:
        if b['stories']*2.3 > b['height_m']:
            raise ValueError("Specified storeys exceed available eave height on "+b['id'])


def refiner(folder, survey, strategy):
    import details
    from layout_fit import solve
    def apply(buildings,cameras,bev,road,cars,sheds,trees,estimate,pose):
        from reconstruct_from_photo import source_coverage
        coverage=source_coverage(pose,estimate["depth"],bev)
        if coverage["used"]<.65 or coverage["foreground"]<.70:
            # An unstable crop can renumber buildings. Do not apply per-building edits until it passes.
            return {"layout_fit":dict(changed={},assignment={},unmatched=[r["id"] for r in survey["roofs"]]),
                    "detail_evidence":{"skipped":"insufficient_photo_coverage"}}
        rgb=estimate['rgb_u8']
        cam=cameras[0]
        depth=np.asarray(estimate["depth"]*pose["scale_factor"],np.float32)
        context=refine_roofs(dict(buildings=buildings,cameras=cameras),folder/'ref_clean.png')
        layout_strategy = strategy.removeprefix("finishes_")
        from stereo_roofs import patches, refine
        registered = register_views(survey,folder,cam,depth)
        from canopy import foliage_evidence, prune_unseen_crowns
        rejected_crowns = prune_unseen_crowns(trees, survey["views"], registered, bev.get("supplement_depth", {}))
        main, side_roofs = patches(survey,[cam, *registered],bev)
        links,record=solve(buildings,survey,cam,rgb,bev,road,cars,sheds,trees,layout_strategy,
                           on_match=reviewed_geometry, measured=main)
        record["finish_retry"] = strategy != layout_strategy
        screened, rejected = details.screen_regions(survey, rgb)
        masks=details.image_masks(screened,cars)
        from roof_recovery import recover, retint_roofs
        record["recovered"] = recover(buildings, links, record, survey, cam, rgb, depth, masks, bev,
                                      road, cars, sheds, trees, reviewed_geometry, measured=main)
        record["color_updates"] = retint_roofs(buildings, links, cam, rgb, masks, record["finish_retry"])
        seasonal = foliage_evidence(trees,bev,folder)
        cloud = refine(buildings,links,record,main,side_roofs,bev,road,cars,sheds,trees)
        mode = os.environ.get("PHOTO3D_STEREO_DETAIL","auto")
        envelope = None
        if mode!="off" and "calibration" in survey and cloud is not None:
            from stereo_envelope import reconstruct, site_obstacles
            from roof_fragments import rejoin
            refresh_walls(buildings,road)
            occupied=site_obstacles(road,cars,sheds,trees)
            caps=rejoin(buildings,links,record,cloud,occupied)
            if caps:
                record["adjoined_hips"]=caps
                refresh_walls(buildings,road)
            from aligned_rows import recover as align_rows
            aligned=align_rows(buildings,links,cloud,occupied,bev["bounds_xz"])
            if aligned:
                from clipped_ends import recover as recover_clipped_ends
                recover_clipped_ends(buildings, aligned, bev["bounds_xz"], cloud, occupied,
                                     folder, survey, pose["calibrated"]["stereo"]["pairs"])
                record["aligned_rows"]=aligned
                refresh_walls(buildings,road)
            envelope = reconstruct(buildings,links,cloud,occupied,cam)
            from wing_extension import restore as recover_wings
            wings=recover_wings(buildings,links,envelope,cloud,occupied)
            if wings:
                record["wing_growth"]=wings
            from end_returns import restore as recover_ends
            fit_depths=dict(ref=bev.get("primary_stereo"),**bev.get("supplement_depth",{}))
            end_links=recover_ends(buildings,links,envelope,cloud,occupied,[cam,*registered],fit_depths)
            if end_links:
                record["end_transitions"]=end_links
            if aligned and survey.get("revisits"):
                from terminal_returns import restore as after_clip
                additions=after_clip(buildings,aligned,envelope,occupied,folder,survey,
                                     links=links,fixed=site_obstacles(road,cars,sheds,[]),trees=trees)
                if additions:
                    record["terminal_returns"]=additions
            record["stereo_envelope"] = envelope
        if mode=="required" and not envelope:
            raise ValueError("Calibrated stereo fit photographs with supported wall or roof geometry are required")
        from measured_objects import measured_cars
        side_cars = measured_cars(folder, survey, registered, bev, buildings+sheds, trees, cars, road)
        record["supplemental_cars"] = [row["car"] for row in side_cars if row["status"] == "placed"]
        refresh_walls(buildings,road)
        from street_evidence import street_fields, trace_road
        street = trace_road(road, buildings, sheds, cam, rgb, depth, survey, cars)
        street_fields(bev, street)
        detail_count = 0
        if any(q["kind"]=="road" for q in survey["regions"]):
            from projection import region_mask
            import cv2
            road_pixels=region_mask(survey["regions"],survey["size"],{"road"})
            points=pose["pts_world"]
            x0,_,z0,_=bev["bounds_xz"]
            region=road_pixels[::2,::2] if road_pixels.size!=len(points) else road_pixels
            if region.size==len(points):
                clean=points[(region.ravel()>0)&pose["valid_mask_flat"]]
                xy=np.floor((clean[:,::2]-[x0,z0])/bev["res_m"]).astype(int)
                grid=np.zeros(bev["ndsm"].shape,np.uint8)
                xy=xy[(xy>=0).all(axis=1)&(xy[:,0]<grid.shape[1])&(xy[:,1]<grid.shape[0])]
                grid[xy[:,1],xy[:,0]]=1
                lane=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
                lane[(bev["ndsm"]>1.25)|bev["veg_mask"]]=0
                bev["observed_pavement"]=cv2.GaussianBlur(lane.astype(np.float32),(3,3),.68)
                detail_count=int(lane.sum())
        detail=details.apply(buildings,links,screened,cam,rgb,depth,masks,layout_strategy)
        twig_materials={}
        detail["rejected_regions"] = rejected
        detail["rejected_crowns"] = rejected_crowns
        from ground_materials import fit_paving
        detail["road_cells"] = detail_count
        detail["side_road_cells"] = fit_paving(bev, survey, registered)
        from view_details import registered_details, fit_regions
        cameras.extend(registered)
        supplemental=bev.get("supplement_depth", {})
        side, ignored = registered_details(buildings, survey, registered, supplemental)
        direct = fit_regions(buildings, {**screened,"regions":[r for r in screened["regions"] if r["kind"]=="shutter"]},
                             cam, depth)
        detail["registered_openings"] = direct + side
        if envelope is not None:
            import cv2
            from facade_scan import apply as fit_facades, observations
            def image(i):
                if i==0:
                    return rgb
                file = folder/survey["views"][i-1]["file"]
                return cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
            depths=dict(ref=bev["primary_stereo"],**supplemental)
            patches_by_wall=observations(buildings,envelope,cameras,survey,depths,image)
            from low_terrace import propose as propose_porches
            yards=propose_porches(buildings,envelope,cloud,patches_by_wall,site_obstacles(road,cars,sheds,trees))
            if yards:
                detail["yard_grades"]=yards
            measured = fit_facades(buildings,envelope,cameras,survey,depths,image,patches=patches_by_wall)
            if bev["primary_stereo"] is not None:
                masks["ref_stereo"] = bev["primary_stereo"]
            detail["stereo_facades"] = measured
            from stereo_structures import reconstruct as add_projections
            detail["structure_fits"] = add_projections(
                buildings,envelope,cloud,site_obstacles(road,cars,sheds,[]),trees)
            # A measured staircase can change the final door layout. Do this
            # after that update, while the same rectified patches are available.
            from wall_fusion import attach as measure_surfaces
            fields=measure_surfaces(folder,survey,buildings,envelope,cameras,depths,image,patches_by_wall,detail)
            if survey.get("revisits"):
                from ambient_probes import probes
                detail["ambient_probes"]=probes(buildings,envelope,cameras,survey,patches_by_wall)
            from coat_balance import calibrate, transfers
            detail["paired_daylight"]=calibrate(buildings,light_finish="surface_fragments" in detail)
            if detail.get("measured_lights"):
                from pane_finish import generate as glazing_atlas
                detail["glass_response"]=glazing_atlas(folder,buildings,fields,detail["paired_daylight"])
            del fields
            if detail.get("garden_cover"):
                bev["garden_cover"]=detail["garden_cover"]
            detail["roof_transfers"]=transfers(buildings,envelope)
            for b in buildings:
                if b["id"] in detail["roof_transfers"]:
                    b["roof_transfer"]=detail["roof_transfers"][b["id"]]
            from layered_roof import eave_swatch
            eave_swatch(buildings,folder/"swatches")
            del patches_by_wall
            from stereo_basins import measure as below_grade
            from stereo_structures import project_area
            from shapely.geometry import Polygon
            barriers = site_obstacles(road,cars,sheds,trees)
            if yards:
                from shapely.geometry import MultiPoint
                barriers.extend(MultiPoint(np.asarray(yard["points"])[:,::2]).convex_hull for yard in yards)
            for b in buildings:
                barriers.append(Polygon(b.get("roof_xz",b["footprint_xz"])))
                barriers.extend(project_area(b,row) for row in
                                [*b.get("stereo_structures",[]),*b.get("revisit_structures",[])]
                                if row["kind"] in ("annex","stairs","balcony","porch","service_return",
                                                   "party_screen","end_deck","plant_box","lower_landing"))
            detail["basins"] = below_grade(cloud,cameras,survey,image,barriers)
            from canopy import fit_occluders
            detail["crown_fits"] = fit_occluders(trees,cloud,cameras,survey,
                                                   dict(ref=bev["primary_stereo"],**supplemental))
            from twig_layers import generate
            twig_materials=generate(folder/"swatches",seasonal)
            ground=cloud["xyz"]
            bev["courtyard_probes"]=ground[(ground[:,1]>-1.55)&(ground[:,1]<2.65)]
            if mode=="required" and not any(r["measured"] for r in measured):
                raise ValueError("No independently corroborated facade openings. Supply clearer overlapping fit photos.")
        del cloud
        detail["supplemental_vehicle_records"] = side_cars
        from street_props import poles
        detail["poles"] = poles(screened["regions"],cam,buildings+sheds,road,cars,trees,bev["bounds_xz"])
        detail["unmatched_regions"] = [k for k in detail["unmatched_regions"] if
                                       k not in {e["region"] for e in direct}]
        np.savez_compressed(folder/'surface_masks.npz',**masks,**supplemental,**ignored)
        return dict(photo3d_version=9 if envelope else 7,survey_source=survey["source"],layout_fit=record,
                    metric_capture=pose.get("calibrated"),
                    canopy_materials=seasonal,twig_materials=twig_materials,
                    measured_street=street,
                    roof_context=context,detail_evidence=detail)
    return apply


def main():
    import cv2
    base=runtime()/"tools"
    sys.path[:0]=[str(base/"blender_village"),str(base/"blender_bridge")]
    import reconstruct_from_photo as engine
    cv2.setNumThreads(3)
    strategy=sys.argv[1]
    args=engine.parse_args(sys.argv[2:])
    folder=args.out_dir.resolve()
    survey=json.loads((folder/'survey.json').read_text('utf8'))
    from metric_pose import fit_pose
    from stereo_capture import fuse
    engine.reconstruct_from_photo(photo_path=args.photo.resolve(),scene_code=args.code,label=args.code,
        out_dir=folder,output_glb=folder/(args.code+'.glb'),pbr_cache=args.pbr_cache.resolve(),
        skip_blender=True,multiview_provider="none",save_depth=True,
        ignore_vehicle_cache=args.ignore_vehicle_cache,vehicle_observations=args.vehicle_observations,
        residential_storeys=args.residential_storeys,all_eligible_cars=True,focus_observations=args.focus_observations,
        refine_layout=refiner(folder,survey,strategy),
        fit_reference=fit_pose(survey) if "calibration" in survey else None,
        fuse_capture=fuse(folder,survey) if "calibration" in survey else None)
    spec=json.loads((folder/"village_spec.json").read_text("utf8"))
    evidence=json.loads((folder/"input_evidence.json").read_text("utf8"))
    evidence["fit"]=dict(source=survey["source"],strategy=strategy,assigned=len(spec["layout_fit"]["assignment"]),
                         unmatched=spec["layout_fit"]["unmatched"],changed=len(spec["layout_fit"]["changed"]),
                         recovered=len(spec["layout_fit"].get("recovered", [])),
                         details=spec["detail_evidence"],views=len(survey["views"]))
    save(folder/"input_evidence.json",evidence)


if __name__ == "__main__":
    main()
