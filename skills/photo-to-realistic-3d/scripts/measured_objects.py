"""Project independent fit masks into the surveyed block. Never use a held-out photograph."""
from __future__ import annotations

import cv2
import numpy as np


def in_reference_block(observed, xyz, margin=12.):
    """Prevent a new oblique pair from replacing the original neighbourhood with a distant one."""
    good = np.isfinite(observed).all(axis=1) & (observed[:,1] >= -3.) & (observed[:,1] <= 30.)
    if good.sum() < 100:
        raise ValueError("Not enough primary rays to locate the capture block")
    lo, hi = np.percentile(observed[good, ::2], [1., 99.], axis=0)
    keep = np.all((xyz[:, ::2] >= lo-margin) & (xyz[:, ::2] <= hi+margin), axis=1)
    return keep, dict(min_xz=(lo-margin).round(3).tolist(), max_xz=(hi+margin).round(3).tolist(),
                      kept=int(keep.sum()), outside=int((~keep).sum()), margin_m=margin)


def fit_canopies(bev, data, depths):
    """Resolve treetops misclassified as roofs from an oblique camera with matching depth."""
    from projection import region_mask
    votes = np.zeros_like(bev["ndsm"], dtype=np.uint8)
    source = {}
    rows, cols = np.where((bev["ndsm"] > 2.1) & (bev["obs_count"] > 0) & ~bev["observed_roofs"])
    if not rows.size:
        return source
    xyz = np.stack([bev[name][rows, cols] for name in ("xx", "dsm", "zz")], axis=1)
    for i, view in enumerate(data["views"]):
        key = f"survey_{i:02d}"
        if (view["role"] != "fit" or view["provenance"] != "photo" or key not in depths or
                not any(q["kind"] == "tree" for q in view.get("regions", []))):
            continue
        trees = region_mask(view["regions"], view["size"], {"tree"})
        roof = region_mask([{**r, "kind":"roof"} for r in view.get("roofs", [])], view["size"], {"roof"})
        mask = cv2.erode(trees, np.ones((3,3), np.uint8)) > 0
        mask &= roof == 0
        c = view["calibration"]
        fx, fy, cx, cy = c["intrinsics"]
        xy = xyz @ np.array(c["rotation"]).T + c["translation"]
        z = xy[:, 2]
        uv = np.rint(xy[:, :2] * [fx, fy] / np.maximum(z[:, None], .01) + [cx, cy]).astype(int)
        inside = np.flatnonzero((z > 2.) & np.all((uv >= 0) & (uv < view["size"]), axis=1))
        x, y = uv[inside].T
        valid = inside[mask[y,x] & (np.abs(depths[key][y,x] - z[inside]) < 1.25)]
        votes[rows[valid], cols[valid]] += 1
        source[key] = int(len(valid))
    if source:
        # Fill short gaps between leaves, retaining the exclusion around observed roofs.
        k = max(3, round(1.45 / bev["res_m"]) | 1)
        close = cv2.morphologyEx((votes > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k,k), np.uint8))
        supported = cv2.dilate(close, np.ones((3,3), np.uint8)) > 0
        supported &= (bev["ndsm"] > 2.1) & ~bev["observed_roofs"] & (bev["obs_count"] > 0)
        bev["veg_mask"] |= supported
        bev["grass_mask"] &= ~supported
    return source


def measured_cars(folder, survey, cameras, bev, buildings, trees, cars, road):
    """Locate extra 3D cars using fit-camera masks, metric stereo support and the existing sedan hull."""
    from shapely.geometry import Point, Polygon, box
    from vehicle_evidence import vehicles_from_boxes, vehicle_ground_mask, _footprint
    x0, x1, z0, z1 = bev["bounds_xz"]
    extent = box(x0, z0, x1, z1)
    solid = [Polygon(b["footprint_xz"]).buffer(.06) for b in buildings]
    solid += [Point(t["xz"]).buffer(.35) for t in trees]
    solid += [Polygon(_footprint(np.array(c["xz"]), c["yaw_rad"], .08)) for c in cars]
    rows, added = [], []
    for view, cam in zip(survey["views"], cameras):
        key = cam["cam_key"]
        if (view["role"] != "fit" or cam.get("holdout") or view["provenance"] != "photo" or
                key not in bev.get("supplement_depth", {})):
            continue
        labels = [r for r in view.get("regions", []) if r["kind"] == "car"]
        if not labels:
            continue
        rgb = cv2.imread(str(folder / view["file"]))[:,:,::-1]
        rotation, translation = np.asarray(cam["r_cw"]), np.asarray(cam["t_cw"])
        lens = np.array([[cam["fx"],0,cam["cx"]], [0,cam["fy"],cam["cy"]], [0,0,1.]])
        pose = dict(r_cw=rotation, eye_w=-rotation.T@translation)
        depth = bev["supplement_depth"][key]
        for label in sorted(labels, key=lambda r: -r.get("score",1.)):
            row = dict(camera=key, region=label["id"], status="unverified")
            rows.append(row)
            score = label.get("score", 1.)
            outline = Polygon(label["polygon"])
            bounds = list(outline.bounds)
            if score < .30 or bounds[0] < 2 or bounds[1] < 2 or bounds[2] >= rgb.shape[1]-2 or bounds[3] >= rgb.shape[0]-2:
                row["status"] = "weak_or_clipped"
                continue
            match, _ = vehicles_from_boxes(rgb, [dict(box=bounds,score=score)], pose, lens, [], road, 1)
            if not match:
                row["status"] = "scale_mismatch"
                continue
            car = match[0]
            mask = np.zeros(depth.shape, np.uint8)
            cv2.fillPoly(mask, [np.rint(label["polygon"]).astype(np.int32)], 1)
            y, x = np.where((mask > 0) & (depth > 0.))
            if len(x) < max(38, .32*outline.area):
                row["status"] = "depth_missing"
                continue
            rays = np.column_stack([x,y,np.ones(len(x))]) @ np.linalg.inv(lens).T
            points = (rays * depth[y,x,None] - translation) @ rotation
            median = np.median(points, axis=0)
            center = median[::2]
            row.update(support=len(x), median_y_m=round(float(median[1]),3))
            if not extent.contains(Point(center)):
                row["status"] = "outside"
                continue
            spread = np.percentile(np.linalg.norm(points[:,::2]-center, axis=1), 80)
            if (np.linalg.norm(center-car["xz"]) > 2.5 or not .35 < median[1] < 2.35 or
                    not .55 < spread < 2.65 or np.mean((points[:,1]>.18)&(points[:,1]<2.6)) < .65):
                row["status"] = "depth_mismatch"
                continue
            # A second view of the same sedan cannot create a second car.
            poly = Polygon(_footprint(center, car["yaw_rad"], .08))
            if not extent.contains(poly) or any(poly.intersects(p) for p in solid):
                row["status"] = "occupied"
                continue
            if len(cars) >= 160:
                row["status"] = "capacity"
                continue
            car.update(id=f"car_{len(cars):02d}", xz=center.round(3).tolist(), view_box=car.pop("source_box"),
                       source_view=key, source_region=label["id"])
            car.pop("ground_mask_xz", None)  # Its silhouette belongs to the side camera only.
            row.update(status="placed", car=car["id"])
            cars.append(car)
            added.append(car)
            solid.append(poly)
    if added:
        cover = vehicle_ground_mask(added, bev["bounds_xz"], bev["ndsm"].shape)
        bev["vehicle_mask"] = bev.get("vehicle_mask", False) | cover
    return rows


def valid_car_sources(spec, survey):
    """Cross-check supplementary observations without counting them as boxes in the primary photograph."""
    if not spec.get("metric_capture"):
        return False
    sources = {}
    for i, v in enumerate(survey["views"]):
        if v["role"] == "fit" and v["provenance"] == "photo":
            for q in v.get("regions", []):
                if q["kind"] == "car" and q.get("score", 1.) >= .30:
                    xy = np.asarray(q["polygon"])
                    sources[f"survey_{i:02d}", q["id"]] = [*xy.min(0), *xy.max(0)]
    records = spec["detail_evidence"]["supplemental_vehicle_records"]
    matches = [r for r in records if r["status"] == "placed"]
    vehicles = [c for c in spec["parked_cars"] if c.get("source_view")]
    if (len(matches) != len(vehicles) or
            [c["id"] for c in vehicles] != spec["layout_fit"]["supplemental_cars"]):
        return False
    for car, row in zip(vehicles, matches):
        key = (car["source_view"], car["source_region"])
        if (key not in sources or key != (row["camera"], row["region"]) or "source_box" in car or
                row["support"] < 38 or row["car"] != car["id"] or not .35 < row["median_y_m"] < 2.35 or
                not np.allclose(sources.pop(key), car["view_box"], rtol=0., atol=1.e-4)):
            return False
    return True
