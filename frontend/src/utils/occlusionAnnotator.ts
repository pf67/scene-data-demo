/** Pure pixel-level Instance-ID scanning and occlusion-aware 2D bounding box builder. */

export type InstancePixelStats = {
  pixels: number;
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
  touchesBorder: boolean;
};

export type OcclusionAnnotatedBBox = {
  name: string;
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
  truncated: number;
  occluded: number;
  difficult: number;
  occlusion_ratio: number;
  visible_pixels: number;
  unoccluded_pixels: number;
  bbox_source: "instance_mask";
};

export type OcclusionInputItem = {
  name: string;
  fallbackBBox?: { xmin: number; ymin: number; xmax: number; ymax: number };
};

export function encodeInstanceIdRgb(id: number): [number, number, number] {
  const safeId = Math.max(1, Math.min(0xffffff, Math.trunc(id)));
  return [safeId & 255, (safeId >> 8) & 255, (safeId >> 16) & 255];
}

export function decodeInstanceIdRgb(r: number, g: number, b: number): number {
  return (r & 255) | ((g & 255) << 8) | ((b & 255) << 16);
}

export function scanInstanceIdBuffer(
  rgba: Uint8Array,
  width: number,
  height: number,
  instanceCount: number,
  flipY = true,
): InstancePixelStats[] {
  const stats: InstancePixelStats[] = Array.from({ length: instanceCount }, () => ({
    pixels: 0,
    xmin: width,
    ymin: height,
    xmax: 0,
    ymax: 0,
    touchesBorder: false,
  }));
  if (width <= 0 || height <= 0 || instanceCount <= 0) return stats;

  for (let row = 0; row < height; row += 1) {
    const y = flipY ? height - 1 - row : row;
    const rowBase = row * width * 4;
    for (let x = 0; x < width; x += 1) {
      const idx = rowBase + x * 4;
      const id = decodeInstanceIdRgb(rgba[idx] ?? 0, rgba[idx + 1] ?? 0, rgba[idx + 2] ?? 0);
      if (id < 1 || id > instanceCount) continue;
      const entry = stats[id - 1];
      entry.pixels += 1;
      if (x < entry.xmin) entry.xmin = x;
      if (x + 1 > entry.xmax) entry.xmax = x + 1;
      if (y < entry.ymin) entry.ymin = y;
      if (y + 1 > entry.ymax) entry.ymax = y + 1;
      if (x === 0 || y === 0 || x === width - 1 || y === height - 1) {
        entry.touchesBorder = true;
      }
    }
  }
  return stats;
}

export function buildOcclusionAnnotations(params: {
  items: OcclusionInputItem[];
  occludedStats: InstancePixelStats[];
  unoccludedStats: InstancePixelStats[];
  width: number;
  height: number;
  maxOcclusionRatio?: number;
  minVisiblePixels?: number;
}): { objects: OcclusionAnnotatedBBox[]; filteredOccludedCount: number } {
  const maxOcclusionRatio = params.maxOcclusionRatio ?? 0.85;
  const minVisiblePixels = params.minVisiblePixels ?? 16;
  const objects: OcclusionAnnotatedBBox[] = [];
  let filteredOccludedCount = 0;

  for (let i = 0; i < params.items.length; i += 1) {
    const item = params.items[i];
    const occ = params.occludedStats[i];
    const unocc = params.unoccludedStats[i];
    const visiblePixels = occ?.pixels ?? 0;
    const unoccludedPixels = Math.max(visiblePixels, unocc?.pixels ?? 0);

    const fb = item.fallbackBBox;
    const fallbackInFrustum = Boolean(fb && fb.xmax > fb.xmin + 1 && fb.ymax > fb.ymin + 1);
    if (visiblePixels === 0 && unoccludedPixels === 0 && !fallbackInFrustum) {
      continue;
    }
    if (visiblePixels < minVisiblePixels) {
      filteredOccludedCount += 1;
      continue;
    }

    const visibleRatio = unoccludedPixels > 0 ? Math.min(1, visiblePixels / unoccludedPixels) : 1;
    const occlusionRatio = Math.round((1 - visibleRatio) * 10000) / 10000;
    if (occlusionRatio > maxOcclusionRatio) {
      filteredOccludedCount += 1;
      continue;
    }

    const clampW = (v: number) => Math.max(0, Math.min(params.width, Math.round(v)));
    const clampH = (v: number) => Math.max(0, Math.min(params.height, Math.round(v)));
    objects.push({
      name: item.name,
      xmin: clampW(occ.xmin),
      ymin: clampH(occ.ymin),
      xmax: clampW(occ.xmax),
      ymax: clampH(occ.ymax),
      truncated: occ.touchesBorder || Boolean(unocc?.touchesBorder) ? 1 : 0,
      occluded: occlusionRatio >= 0.15 ? 1 : 0,
      difficult: occlusionRatio >= 0.6 ? 1 : 0,
      occlusion_ratio: occlusionRatio,
      visible_pixels: visiblePixels,
      unoccluded_pixels: unoccludedPixels,
      bbox_source: "instance_mask",
    });
  }

  return { objects, filteredOccludedCount };
}
