"""Per-chart registration checks for V7. The independent monocular depth remains immutable."""
from __future__ import annotations
import json
from collections import Counter
import cv2
import numpy as np


class SurfaceEvidence:
    def __init__(self, spec, folder):
        self.folder = folder
        with np.load(folder / "surface_masks.npz", allow_pickle=False) as archive:
            self.masks = {k:archive[k] for k in ("exclude", "roof", "wall")}
            self.depth = {k:archive[k] for k in archive.files if k.startswith("survey_")}
            self.ignored = {k.removeprefix("exclude_"):archive[k] for k in archive.files if k.startswith("exclude_survey_")}
            self.covered = {k.removeprefix("roof_"):archive[k] for k in archive.files if k.startswith("roof_survey_")}
        survey = json.loads((folder / "survey.json").read_text("utf8"))
        self.roofs = {s["id"]:s for s in survey["roofs"]}
        self.link = spec["layout_fit"]["assignment"]
        self.moved = set(spec["layout_fit"]["changed"])
        self.conservative = spec["layout_fit"]["strategy"] == "conservative"
        self.retry = spec["layout_fit"].get("finish_retry", False)
        self.rows = []

    def supplemental_weight(self, camera, u, v, projected, is_roof=False):
        key = camera["cam_key"]
        visible = (cv2.remap(self.ignored[key], u, v, cv2.INTER_NEAREST)==0) if key in self.ignored else 1.
        if not is_roof and key in self.covered:
            visible = visible * (cv2.remap(self.covered[key],u,v,cv2.INTER_NEAREST)==0)
        if key not in self.depth:
            return visible
        measured = cv2.remap(self.depth[key], u, v, cv2.INTER_NEAREST)
        gap = np.abs(measured-projected)
        # Never transfer a closer object's colour onto a distant surface.
        return visible * np.where(measured > 0, np.clip((1.65-gap)/1.05,0.,1.), 0.)

    def begin(self, index, f):
        row = dict(index=index, building=f["building_id"], surface=f["wall_role"], edge=f["edge_index"],
                   material=f["swatch"], mode=f["bake_mode"], samples=[], outcome="base")
        self.rows.append(row)
        return row

    def depth_weight(self, row, actual, expected, u, v, valid, rgb, interior):
        """Subtract a coherent *observed* offset on a registered patch, never fill missing depth from geometry."""
        def warp(mask):
            return cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0
        good = valid & interior & np.isfinite(actual) & (actual>0.)
        mask = good & ~warp(self.masks["exclude"])
        roof = row["surface"]=="roof"
        k = row["building"]
        target = self.roofs.get(self.link.get(k))
        # A roof is never a wall sample. A registered roof can only supply its own material.
        if roof and target:
            region = np.zeros(self.masks["roof"].shape,np.uint8)
            cv2.fillPoly(region,[np.rint(target["polygon"]).astype(np.int32)],1)
            mask &= warp(region)
        elif not roof:
            mask &= ~warp(self.masks["roof"])
        delta = actual-expected
        residual = np.abs(delta)
        bias = 0.
        row["eligible"] = int(good.sum())
        row["masked"] = int((good & ~mask).sum())
        if mask.any():
            if not roof and row.get("local_probes"):
                # Count different source pixels. Magnifying a patch in UV space
                # must not turn ten shaded pixels into a paint observation.
                measured = mask & (residual < 1.25) & (rgb.mean(axis=2) > 55.)
                xy = np.column_stack([u[measured], v[measured]]).round().astype(int)
                row["distinct_probes"] = len(np.unique(xy, axis=0))
                row["finish_retry"] = self.retry
            raw = float(np.median(residual[mask]))
            row["raw_median_m"] = round(raw,4)
            # Correction is permitted only for surfaces tied to an observed polygon,
            # or for a measured facade mask covering a substantial part of the wall.
            wall_support = not roof and (mask & warp(self.masks["wall"])).sum()>=.45*mask.sum()
            if ((target and k in self.moved) or wall_support) and not self.conservative:
                clean = mask & (rgb.mean(axis=2)>50.) & (rgb.mean(axis=2)<236.)
                gated = np.column_stack([u[clean], v[clean]]).round().astype(int)
                if len(gated)>=40 and clean.sum()>=.30*interior.sum():
                    _, unique = np.unique(gated, axis=0,return_index=True)
                    if len(unique)>=36:
                        differences = delta[clean][unique]
                        shift = float(np.median(differences))
                        mad = float(np.median(np.abs(differences-shift)))
                        row["spread_m"] = round(mad,4)
                        # Do not reinterpret a foreground cluster or a complete occluder as paint.
                        limit = 3.5 if roof or wall_support else 2.5
                        support = np.mean(np.abs(differences)<1.55)
                        if .30<abs(shift)<=limit and mad<.9 and (support>=.15 or roof or wall_support):
                            bias = shift
                            residual = np.abs(delta-bias)
            row["corrected_median_m"] = round(float(np.median(residual[mask])),4)
        row["offset_m"] = round(bias,4)
        row["in_depth"] = int((mask & (residual<1.55)).sum())
        return np.where(mask,np.clip((1.55-residual)/1.05,0.,1.),0.).astype(np.float32)

    def finish(self, row, interior, alpha, local, shared, winner, cameras):
        is_roof = row["surface"]=="roof"
        support = interior & (alpha > (0. if is_roof else .28))
        row["weight"] = round(float(alpha[interior].mean()),6)
        row["outcome"] = "local" if local else "same_building" if shared else "base"
        if local:
            row["reason"] = "accepted"
            mask = row.pop("_paint_mask",support)
            if row.get("registered_paint"):
                patch=row["registered_paint"]
                row["sources"]={p["camera"]:p["distinct"] for p in patch["witnesses"]}
                row["weight"]=patch["full_fraction"]
            else:
                votes = Counter(int(i) for i in winner[mask] if i>=0)
                row["sources"] = {cameras[i]["cam_key"]:n for i,n in votes.items()}
        else:
            row.pop("_paint_mask",None)
            row.setdefault("reason", "not_visible" if not row["samples"] else
                           "roof_support" if is_roof else "depth_or_occlusion")

    def save(self):
        walls = [r for r in self.rows if r["surface"]=="facade"]
        summary = dict(walls=len(walls), wall_outcomes=dict(Counter(r["outcome"] for r in walls)),
                       wall_reasons=dict(Counter(r["reason"] for r in walls)),
                       offset_faces=sum(bool(r.get("offset_m")) for r in self.rows),
                       roof_observed=sum(r["surface"]=="roof" and r["outcome"]=="local" for r in self.rows))
        out = dict(summary=summary,faces=self.rows)
        (self.folder/"surface_evidence.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
        return summary
