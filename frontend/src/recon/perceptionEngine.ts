/** Perception bridge wrapping occlusionAnnotator.ts for fixed-step rectangular EO/IR target detection. */

import {
  buildOcclusionAnnotations,
  encodeInstanceIdRgb,
  scanInstanceIdBuffer,
  type InstancePixelStats,
  type OcclusionInputItem,
} from "../utils/occlusionAnnotator";
import type { PodDetection, TargetRegistryEntry, Vec3Tuple } from "./types";
import { clampNum } from "./types";

export { encodeInstanceIdRgb, scanInstanceIdBuffer };
export type { InstancePixelStats };

export type DetectTargetsInput = {
  occludedRgba: Uint8Array;
  unoccludedStats?: InstancePixelStats[];
  bufWidth: number;
  bufHeight: number;
  outWidth: number;
  outHeight: number;
  targets: TargetRegistryEntry[];
  uavPos: Vec3Tuple;
  lockedTargetId?: string | null;
  fallbackBoxes?: Array<{ xmin: number; ymin: number; xmax: number; ymax: number } | undefined>;
  maxOcclusionRatio?: number;
  minVisiblePixels?: number;
};

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = clampNum((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Compute observation-based detector confidence in [0.56, 0.99] from target pixel scale,
 * visibility (unoccluded ratio), and range closure.
 */
export function computeDetectionConfidence(params: {
  boxAreaOutPx: number;
  occlusionRatio: number;
  slantRangeM: number;
}): number {
  const scaleTerm = smoothstep01(14, 150, Math.sqrt(Math.max(0, params.boxAreaOutPx)));
  const visTerm = clampNum(1 - params.occlusionRatio, 0, 1);
  const rangeTerm = 1 - smoothstep01(25, 160, params.slantRangeM);
  const conf = 0.56 + 0.22 * scaleTerm + 0.14 * visTerm + 0.07 * rangeTerm;
  return Math.round(clampNum(conf, 0.56, 0.99) * 1000) / 1000;
}

/**
 * Run the scene-data-demo Instance-ID visibility & occlusion pipeline on a 16:9 pod render buffer
 * and scale pixel-tight bounding boxes to output video resolution.
 */
export function detectTargetsFromInstanceBuffer(input: DetectTargetsInput): {
  detections: PodDetection[];
  filteredOccludedCount: number;
} {
  const { targets, bufWidth, bufHeight, outWidth, outHeight } = input;
  if (!targets.length || bufWidth <= 0 || bufHeight <= 0) {
    return { detections: [], filteredOccludedCount: 0 };
  }

  const occludedStats = scanInstanceIdBuffer(input.occludedRgba, bufWidth, bufHeight, targets.length, true);
  const unoccludedStats =
    input.unoccludedStats && input.unoccludedStats.length === targets.length ? input.unoccludedStats : occludedStats;

  const targetByIndex = new Map<string, TargetRegistryEntry>();
  const occItems: OcclusionInputItem[] = targets.map((t, idx) => {
    const key = `__idx_${idx}`;
    targetByIndex.set(key, t);
    return {
      name: key,
      fallbackBBox: input.fallbackBoxes?.[idx],
    };
  });

  const maxOcclusionRatio = input.maxOcclusionRatio ?? 0.8;
  const minVisiblePixels = input.minVisiblePixels ?? 12;

  const { objects, filteredOccludedCount } = buildOcclusionAnnotations({
    items: occItems,
    occludedStats,
    unoccludedStats,
    width: bufWidth,
    height: bufHeight,
    maxOcclusionRatio,
    minVisiblePixels,
  });

  const sx = outWidth / bufWidth;
  const sy = outHeight / bufHeight;
  const detections: PodDetection[] = [];

  for (const obj of objects) {
    const target = targetByIndex.get(obj.name);
    if (!target) continue;
    const xmin = Math.round(clampNum(obj.xmin * sx, 0, outWidth));
    const ymin = Math.round(clampNum(obj.ymin * sy, 0, outHeight));
    const xmax = Math.round(clampNum(obj.xmax * sx, 0, outWidth));
    const ymax = Math.round(clampNum(obj.ymax * sy, 0, outHeight));
    if (xmax <= xmin + 1 || ymax <= ymin + 1) continue;

    const slantRangeM =
      Math.round(
        Math.hypot(
          target.center_xyz[0] - input.uavPos[0],
          target.center_xyz[1] - input.uavPos[1],
          target.center_xyz[2] - input.uavPos[2],
        ) * 10,
      ) / 10;

    const boxAreaOutPx = Math.max(1, (xmax - xmin) * (ymax - ymin));
    const confidence = computeDetectionConfidence({
      boxAreaOutPx,
      occlusionRatio: obj.occlusion_ratio,
      slantRangeM,
    });

    detections.push({
      targetId: target.id,
      callsign: target.callsign,
      assetCode: target.asset_code,
      label: target.label,
      category: target.category,
      xmin,
      ymin,
      xmax,
      ymax,
      confidence,
      slantRangeM,
      occlusionRatio: obj.occlusion_ratio,
      visiblePixels: obj.visible_pixels,
      locked: target.id === input.lockedTargetId,
    });
  }

  detections.sort((a, b) => Number(b.locked) - Number(a.locked) || b.confidence - a.confidence);
  return { detections, filteredOccludedCount };
}
