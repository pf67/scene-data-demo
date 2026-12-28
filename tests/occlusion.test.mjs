import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildOcclusionAnnotations,
  decodeInstanceIdRgb,
  encodeInstanceIdRgb,
  scanInstanceIdBuffer,
} from '../frontend/src/utils/occlusionAnnotator.ts';

function paintRect(buf, width, height, x0, y0, x1, y1, id, flipY = true) {
  const [r, g, b] = encodeInstanceIdRgb(id);
  for (let y = y0; y < y1; y += 1) {
    const row = flipY ? height - 1 - y : y;
    for (let x = x0; x < x1; x += 1) {
      const idx = (row * width + x) * 4;
      buf[idx] = r;
      buf[idx + 1] = g;
      buf[idx + 2] = b;
      buf[idx + 3] = 255;
    }
  }
}

test('Instance-ID RGB encoding/decoding roundtrips cleanly across 24-bit range', () => {
  for (const id of [1, 7, 255, 256, 4099, 65537, 0xffffff]) {
    const [r, g, b] = encodeInstanceIdRgb(id);
    assert.equal(decodeInstanceIdRgb(r, g, b), id);
  }
});

test('scanInstanceIdBuffer flips Y rows and extracts tight visible pixel bounds', () => {
  const w = 32;
  const h = 32;
  const rgba = new Uint8Array(w * h * 4);
  // Paint ID=1 cleanly inside [4, 2, 12, 10) in top-down image coords
  paintRect(rgba, w, h, 4, 2, 12, 10, 1, true);
  // Paint ID=2 touching top-left edge [0, 0, 4, 6) without overlapping ID=1
  paintRect(rgba, w, h, 0, 0, 4, 6, 2, true);

  const stats = scanInstanceIdBuffer(rgba, w, h, 2, true);
  assert.deepEqual(stats[0], {
    pixels: 64,
    xmin: 4,
    ymin: 2,
    xmax: 12,
    ymax: 10,
    touchesBorder: false,
  });
  assert.deepEqual(stats[1], {
    pixels: 24,
    xmin: 0,
    ymin: 0,
    xmax: 4,
    ymax: 6,
    touchesBorder: true,
  });
});

test('buildOcclusionAnnotations computes occlusion_ratio, truncates border boxes, and filters heavy occlusion', () => {
  const w = 100;
  const h = 100;
  const occStats = [
    { pixels: 400, xmin: 10, ymin: 10, xmax: 30, ymax: 30, touchesBorder: false }, // 0% occluded
    { pixels: 200, xmin: 50, ymin: 40, xmax: 60, ymax: 60, touchesBorder: true },  // 50% occluded & border
    { pixels: 20, xmin: 80, ymin: 80, xmax: 85, ymax: 84, touchesBorder: false },  // 95% occluded (filtered)
  ];
  const unoccStats = [
    { pixels: 400, xmin: 10, ymin: 10, xmax: 30, ymax: 30, touchesBorder: false },
    { pixels: 400, xmin: 40, ymin: 40, xmax: 60, ymax: 60, touchesBorder: true },
    { pixels: 400, xmin: 70, ymin: 70, xmax: 90, ymax: 90, touchesBorder: false },
  ];

  const { objects, filteredOccludedCount } = buildOcclusionAnnotations({
    items: [
      { name: 'Tank_clear', fallbackBBox: { xmin: 10, ymin: 10, xmax: 30, ymax: 30 } },
      { name: 'Tank_half', fallbackBBox: { xmin: 40, ymin: 40, xmax: 60, ymax: 60 } },
      { name: 'Tank_hidden', fallbackBBox: { xmin: 70, ymin: 70, xmax: 90, ymax: 90 } },
    ],
    occludedStats: occStats,
    unoccludedStats: unoccStats,
    width: w,
    height: h,
    maxOcclusionRatio: 0.85,
    minVisiblePixels: 16,
  });

  assert.equal(filteredOccludedCount, 1);
  assert.equal(objects.length, 2);
  assert.deepEqual(objects[0], {
    name: 'Tank_clear',
    xmin: 10,
    ymin: 10,
    xmax: 30,
    ymax: 30,
    truncated: 0,
    occluded: 0,
    difficult: 0,
    occlusion_ratio: 0,
    visible_pixels: 400,
    unoccluded_pixels: 400,
    bbox_source: 'instance_mask',
  });
  assert.deepEqual(objects[1], {
    name: 'Tank_half',
    xmin: 50,
    ymin: 40,
    xmax: 60,
    ymax: 60,
    truncated: 1,
    occluded: 1,
    difficult: 0,
    occlusion_ratio: 0.5,
    visible_pixels: 200,
    unoccluded_pixels: 400,
    bbox_source: 'instance_mask',
  });
});
