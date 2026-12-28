/** Component-level architectural, street-dressing, and prop builders adapted from majo-no-tabitabi. */

import { GeoBuilder, MaterialBuckets, type MaterialFamily, type RawMeshBuffers, type Vec3 } from "./geoBuilder";
import { clamp, hash01, mulberry32, noise2 } from "./noise";
import type { BuildingFootprint } from "./terrainField";

const ROOF_COLORS = [0xb95835, 0x9c462b, 0xc77d3b, 0x566474, 0x7b4553, 0x8f5b3a];
const WALL_COLORS = [0xe8dcc4, 0xdecbb0, 0xd4be9f, 0xd8cfc2, 0xe2cfb6];
const BRICK_COLORS = [0xa85b42, 0x944e39, 0xb56a4b, 0x8c5646];
const SHUTTER_COLORS = [0x58725a, 0x4f6b84, 0x8a5149, 0x4f7673, 0x8c7046];
const DOOR_COLORS = [0x6d4732, 0x4c6655, 0x4a5e78, 0x78443b, 0x5c4234];

function choose<T>(arr: readonly T[], rnd: () => number): T {
  return arr[Math.floor(rnd() * arr.length) % arr.length];
}

function toneHex(hex: number, mul: number): number {
  const r = clamp(Math.round(((hex >> 16) & 255) * mul), 0, 255);
  const g = clamp(Math.round(((hex >> 8) & 255) * mul), 0, 255);
  const b = clamp(Math.round((hex & 255) * mul), 0, 255);
  return (r << 16) | (g << 8) | b;
}

type HousePalette = {
  wallHex: number;
  wallFamily: "plaster" | "brick";
  trimHex: number;
  stoneLightHex: number;
  stoneDarkHex: number;
  timberHex: number;
  roofHex: number;
  roofFamily: "roof_tile" | "roof_slate";
  shutterHex: number;
  doorHex: number;
  glassHex: number;
  metalHex: number;
};

function makeHousePalette(seed: number, rnd: () => number, preferBrick = false): HousePalette {
  const roofHex = ROOF_COLORS[seed % ROOF_COLORS.length];
  const isSlate = roofHex === 0x566474 || roofHex === 0x7b4553;
  const wallBrick = preferBrick || rnd() < 0.24;
  return {
    wallHex: wallBrick ? choose(BRICK_COLORS, rnd) : WALL_COLORS[seed % WALL_COLORS.length],
    wallFamily: wallBrick ? "brick" : "plaster",
    trimHex: 0x9c6e4b,
    stoneLightHex: 0xcfc4b0,
    stoneDarkHex: 0x7f776c,
    timberHex: 0x5e4131,
    roofHex,
    roofFamily: isSlate ? "roof_slate" : "roof_tile",
    shutterHex: choose(SHUTTER_COLORS, rnd),
    doorHex: choose(DOOR_COLORS, rnd),
    glassHex: 0x354d5e,
    metalHex: 0x464b50,
  };
}

/** Add a stone foundation plinth descending below y=0 so sloped pads never float. */
function buildPlinth(
  B: MaterialBuckets,
  pal: HousePalette,
  w: number,
  d: number,
  plinthH: number,
  doorHalfW: number,
  rnd: () => number,
): void {
  const stDark = B.get("stone").colorHex(pal.stoneDarkHex);
  const stLight = B.get("stone").colorHex(pal.stoneLightHex);
  stDark.box(-w * 0.5 - 0.05, -1.4, -d * 0.5 - 0.05, w * 0.5 + 0.05, plinthH, d * 0.5 + 0.05, "ny");

  // Dressed ashlar blocks along plinth perimeter.
  const dep = 0.08;
  const blockH = Math.min(0.36, plinthH * 0.52);
  const runs: Array<{ axis: "x" | "z"; fixed: number; from: number; to: number }> = [
    { axis: "x", fixed: d * 0.5 + dep * 0.5, from: -w * 0.5 - 0.04, to: -doorHalfW - 0.15 },
    { axis: "x", fixed: d * 0.5 + dep * 0.5, from: doorHalfW + 0.15, to: w * 0.5 + 0.04 },
    { axis: "x", fixed: -d * 0.5 - dep * 0.5, from: -w * 0.5 - 0.04, to: w * 0.5 + 0.04 },
    { axis: "z", fixed: w * 0.5 + dep * 0.5, from: -d * 0.5, to: d * 0.5 },
    { axis: "z", fixed: -w * 0.5 - dep * 0.5, from: -d * 0.5, to: d * 0.5 },
  ];

  for (const run of runs) {
    for (let y = 0.02, row = 0; y < plinthH - 0.08; y += blockH, row += 1) {
      let cur = run.from + (row % 2 ? 0.25 : 0);
      while (cur < run.to - 0.25) {
        const len = Math.min(run.to - cur, 0.72 + rnd() * 0.45);
        const tone = toneHex(pal.stoneDarkHex, 0.94 + rnd() * 0.14);
        stDark.colorHex(tone);
        const h = blockH - 0.03;
        if (run.axis === "x") {
          stDark.bevel(cur + 0.015, y, run.fixed - dep * 0.5, cur + len - 0.015, y + h, run.fixed + dep * 0.5, 0.02, "");
        } else {
          stDark.slab(run.fixed - dep * 0.5, y, cur + 0.015, run.fixed + dep * 0.5, y + h, cur + len - 0.015, 0.02, true);
        }
        cur += len;
      }
    }
  }

  // Water-table stone cap around the plinth.
  stLight.slab(-w * 0.5 - 0.11, plinthH, -d * 0.5 - 0.11, w * 0.5 + 0.11, plinthH + 0.08, d * 0.5 + 0.11, 0.025);
}

/** Add a recessed window with stone/wood surround, chamfered sill, cross mullions, and optional shutters/flowerbox. */
function addWindow(
  B: MaterialBuckets,
  pal: HousePalette,
  cx: number,
  cy: number,
  cz: number,
  yawRad: number,
  ww: number,
  wh: number,
  opts: { shutters?: boolean; flowerBox?: boolean; surroundIsStone?: boolean },
): void {
  const local = new MaterialBuckets();
  const trimFam: MaterialFamily = opts.surroundIsStone ? "stone" : "timber";
  const trimHex = opts.surroundIsStone ? pal.stoneLightHex : pal.timberHex;
  const Trim = local.get(trimFam).colorHex(trimHex);
  const Sash = local.get("timber").colorHex(0xe8dfd0);
  const Glass = local.get("glass").colorHex(pal.glassHex);

  const f = 0.12;
  // Sill, lintel, and side jambs.
  Trim.slab(-ww * 0.5 - f - 0.04, -wh * 0.5 - 0.11, -0.02, ww * 0.5 + f + 0.04, -wh * 0.5, 0.14, 0.02, false);
  Trim.bevel(-ww * 0.5 - f, wh * 0.5, -0.02, ww * 0.5 + f, wh * 0.5 + 0.13, 0.1, 0.02, "nz");
  Trim.bevel(-ww * 0.5 - f, -wh * 0.5, -0.02, -ww * 0.5, wh * 0.5, 0.075, 0.015, "nz");
  Trim.bevel(ww * 0.5, -wh * 0.5, -0.02, ww * 0.5 + f, wh * 0.5, 0.075, 0.015, "nz");

  // Recessed glass pane + timber sash + cross bars.
  Glass.quad([-ww * 0.5, -wh * 0.5, 0.015], [ww * 0.5, -wh * 0.5, 0.015], [ww * 0.5, wh * 0.5, 0.015], [-ww * 0.5, wh * 0.5, 0.015], [0, 0, 1]);
  Sash.box(-ww * 0.5, -wh * 0.5, 0.012, -ww * 0.5 + 0.045, wh * 0.5, 0.045, "nz");
  Sash.box(ww * 0.5 - 0.045, -wh * 0.5, 0.012, ww * 0.5, wh * 0.5, 0.045, "nz");
  Sash.box(-0.022, -wh * 0.5, 0.012, 0.022, wh * 0.5, 0.045, "nz");
  Sash.box(-ww * 0.5, 0.04, 0.012, ww * 0.5, 0.085, 0.045, "nz");

  if (opts.shutters) {
    const shW = Math.min(0.42, ww * 0.44);
    const Shut = local.get("timber").colorHex(pal.shutterHex);
    const Metal = local.get("metal").colorHex(pal.metalHex);
    for (const s of [-1, 1]) {
      const x0 = s < 0 ? -ww * 0.5 - f - shW - 0.02 : ww * 0.5 + f + 0.02;
      const x1 = x0 + shW;
      Shut.bevel(x0, -wh * 0.48, 0.01, x1, wh * 0.48, 0.055, 0.01, "nz");
      Metal.box(x0 + 0.02, -wh * 0.3, 0.05, x1 - 0.02, -wh * 0.27, 0.068, "nz");
      Metal.box(x0 + 0.02, wh * 0.27, 0.05, x1 - 0.02, wh * 0.3, 0.068, "nz");
    }
  }

  if (opts.flowerBox) {
    const Box = local.get("timber").colorHex(pal.trimHex);
    const Foliage = local.get("foliage").colorHex(0x4f7841);
    Box.slab(-ww * 0.45, -wh * 0.5 - 0.29, 0.02, ww * 0.45, -wh * 0.5 - 0.11, 0.22, 0.015, false);
    Foliage.box(-ww * 0.4, -wh * 0.5 - 0.12, 0.04, ww * 0.4, -wh * 0.5 - 0.01, 0.2);
  }

  B.appendTransformed(local, cx, cy, cz, yawRad);
}

/** Add a recessed plank front door, stone step, frame, and optional lintel hood. */
function addDoor(
  B: MaterialBuckets,
  pal: HousePalette,
  cx: number,
  cy: number,
  cz: number,
  yawRad: number,
  dw: number,
  dh: number,
  hasHood: boolean,
): void {
  const local = new MaterialBuckets();
  const Stone = local.get("stone").colorHex(pal.stoneDarkHex);
  const Frame = local.get("timber").colorHex(pal.timberHex);
  const Leaf = local.get("timber").colorHex(pal.doorHex);
  const Metal = local.get("metal").colorHex(pal.metalHex);

  // Threshold steps + chamfered jambs/lintel.
  Stone.slab(-dw * 0.65, -0.05, -0.05, dw * 0.65, 0.14, 0.42, 0.025, false);
  Frame.bevel(-dw * 0.5 - 0.12, 0.14, -0.02, -dw * 0.5, dh, 0.09, 0.015, "nz");
  Frame.bevel(dw * 0.5, 0.14, -0.02, dw * 0.5 + 0.12, dh, 0.09, 0.015, "nz");
  Frame.bevel(-dw * 0.5 - 0.14, dh, -0.02, dw * 0.5 + 0.14, dh + 0.16, 0.11, 0.02, "nz");

  // Recessed panelled door + handle + kickplate.
  Leaf.box(-dw * 0.5, 0.14, 0.01, dw * 0.5, dh, 0.045, "nz");
  Metal.box(dw * 0.3, 1.02, 0.045, dw * 0.38, 1.18, 0.08, "nz");
  Metal.box(-dw * 0.46, 0.15, 0.045, dw * 0.46, 0.32, 0.055, "nz");

  if (hasHood) {
    const Roof = local.get(pal.roofFamily).colorHex(toneHex(pal.roofHex, 0.92));
    Roof.quad([-dw * 0.85, dh + 0.14, 0.62], [dw * 0.85, dh + 0.14, 0.62], [dw * 0.85, dh + 0.52, 0.02], [-dw * 0.85, dh + 0.52, 0.02], [0, 1, 0.7]);
    Roof.quad([-dw * 0.85, dh + 0.1, 0.02], [dw * 0.85, dh + 0.1, 0.02], [dw * 0.85, dh + 0.14, 0.62], [-dw * 0.85, dh + 0.14, 0.62], [0, -1, 0]);
  }

  B.appendTransformed(local, cx, cy, cz, yawRad);
}

/** Add a striped shop awning on iron brackets across the ground-floor frontage. */
function addShopAwning(B: MaterialBuckets, pal: HousePalette, w: number, fz: number, y: number, seed: number): void {
  const Cloth = B.get("cloth");
  const Iron = B.get("metal").colorHex(pal.metalHex);
  const Timber = B.get("timber").colorHex(pal.timberHex);
  const stripeA = seed % 2 === 0 ? 0xa54c3f : 0x3f5e7d;
  const stripeB = 0xe7dec9;
  const width = w * 0.82;
  const depth = 1.45;
  const drop = 0.4;
  const segs = 9;
  const sw = width / segs;

  for (let i = 0; i < segs; i += 1) {
    const x0 = -width * 0.5 + i * sw;
    const x1 = x0 + sw;
    Cloth.colorHex(i % 2 === 0 ? stripeA : stripeB);
    Cloth.quad([x0, y - drop, fz + depth], [x1, y - drop, fz + depth], [x1, y, fz + 0.02], [x0, y, fz + 0.02], [0, 1, 0.3]);
    Cloth.quad([x0, y - drop - 0.19, fz + depth], [x1, y - drop - 0.19, fz + depth], [x1, y - drop, fz + depth], [x0, y - drop, fz + depth], [0, 0, 1]);
  }
  Timber.box(-width * 0.5 - 0.04, y - 0.02, fz, width * 0.5 + 0.04, y + 0.08, fz + 0.09, "nz");
  Iron.box(-width * 0.5 - 0.02, y - drop - 0.02, fz + depth - 0.04, width * 0.5 + 0.02, y - drop + 0.03, fz + depth + 0.02);
  for (const s of [-1, 0, 1]) {
    const x = s * (width * 0.5 - 0.08);
    Iron.beam([x, y - 0.95, fz + 0.03], [x, y - drop, fz + depth - 0.04], 0.05, 0.05);
  }
}

/** Add brick chimney stack with corbelled stone cap and clay pots. */
function addChimney(B: MaterialBuckets, cx: number, cz: number, yBase: number, yTop: number, seed: number): void {
  const Brick = B.get("brick").colorHex(0x9a553e);
  const Cap = B.get("stone").colorHex(0xd6ccb6);
  const Pot = B.get("brick").colorHex(0xb46f4e);
  const s = 0.34;
  const flues = seed % 3 === 0 ? 2 : 1;
  const sx = s + (flues - 1) * 0.3;

  Brick.box(cx - sx, yBase, cz - s, cx + sx, yTop - 0.1, cz + s, "ny");
  Brick.box(cx - sx - 0.05, yTop - 0.1, cz - s - 0.05, cx + sx + 0.05, yTop + 0.04, cz + s + 0.05);
  Cap.slab(cx - sx - 0.11, yTop + 0.04, cz - s - 0.11, cx + sx + 0.11, yTop + 0.15, cz + s + 0.11, 0.025, false);

  for (let i = 0; i < flues; i += 1) {
    const px = cx + (flues === 1 ? 0 : (i === 0 ? -0.26 : 0.26));
    Pot.lathe(
      [
        [0.12, 0],
        [0.095, 0.32],
        [0.125, 0.38],
        [0.085, 0.4],
      ],
      6,
      px,
      yTop + 0.15,
      cz,
      2,
    );
  }
}

/**
 * Modelled pitched gable roof (adapted from majo-no-tabitabi/city-roofs.js):
 * stepped pan-tile courses, cover-tile rolls (or staggered slates), ridge roll, fascia, soffit,
 * rafter tails, barge boards, optional crow-stepped gable, and street dormer.
 */
function buildGableRoof(
  B: MaterialBuckets,
  pal: HousePalette,
  w: number,
  d: number,
  h: number,
  rise: number,
  alongX: boolean,
  seed: number,
  stepped: boolean,
): { ridgeTopY: number } {
  const local = new MaterialBuckets();
  const W = alongX ? d : w;
  const D = alongX ? w : d;
  const half = W * 0.5;
  const ov = 0.48;
  const gov = 0.38;
  const xe = half + ov;
  const ang = Math.atan2(rise, half);
  const ca = Math.cos(ang);
  const sa = Math.sin(ang);
  const ta = Math.tan(ang);
  const thickness = 0.18;
  const zA = -D * 0.5 - gov;
  const zB = stepped ? D * 0.5 - 0.1 : D * 0.5 + gov;

  const yU = (x: number) => h + (half - Math.abs(x)) * ta;
  const yE = yU(xe) + thickness;
  const slant = xe / ca;
  const isSlate = pal.roofFamily === "roof_slate";

  const Wall = local.get(pal.wallFamily).colorHex(pal.wallHex);
  const Pan = local.get(pal.roofFamily).colorHex(toneHex(pal.roofHex, isSlate ? 0.98 : 0.88));
  const Roll = local.get(pal.roofFamily).colorHex(toneHex(pal.roofHex, 1.07));
  const Ridge = local.get(pal.roofFamily).colorHex(toneHex(pal.roofHex, 0.82));
  const Fascia = local.get("timber").colorHex(0x7c5940);
  const Soffit = local.get("timber").colorHex(0x634632);
  const Gutter = local.get("metal").colorHex(pal.metalHex);

  // Attic gable wall triangle.
  Wall.prism(
    [
      [-half + 0.02, h - 0.02],
      [half - 0.02, h - 0.02],
      [0, h + rise - 0.02],
    ],
    -D * 0.5 + 0.02,
    D * 0.5 - 0.02,
  );

  const P = (sg: number, s: number, z: number, lift: number): Vec3 => [
    sg * (xe - s * ca) + lift * sg * sa,
    yE + s * sa + lift * ca,
    z,
  ];
  const courses = Math.max(4, Math.round(slant / 0.52));
  const lip = isSlate ? 0.032 : 0.046;

  for (const sg of [-1, 1]) {
    const n: Vec3 = [sg * sa, ca, 0];
    const dn: Vec3 = [sg * ca, -sa, 0];
    for (let i = 0; i < courses; i += 1) {
      const s0 = (i * slant) / courses;
      const s1 = ((i + 1) * slant) / courses - (i === courses - 1 ? 0.04 : 0);
      if (isSlate) {
        const sw = 0.62;
        const off = i % 2 ? sw * 0.5 : 0;
        for (let z = zA - off; z < zB; z += sw) {
          const z0 = Math.max(zA, z + 0.01);
          const z1 = Math.min(zB, z + sw - 0.01);
          if (z1 - z0 < 0.08) continue;
          const l = lip * (0.75 + 0.5 * hash01(seed + i * 7, z * 3));
          Pan.quad(P(sg, s0, z0, l), P(sg, s0, z1, l), P(sg, s1, z1, 0), P(sg, s1, z0, 0), n);
          Pan.quad(P(sg, s0, z0, i ? 0 : -0.06), P(sg, s0, z1, i ? 0 : -0.06), P(sg, s0, z1, l), P(sg, s0, z0, l), dn);
        }
      } else {
        Pan.quad(P(sg, s0, zA, lip), P(sg, s0, zB, lip), P(sg, s1, zB, 0), P(sg, s1, zA, 0), n);
        Pan.quad(P(sg, s0, zA, i ? 0 : -0.06), P(sg, s0, zB, i ? 0 : -0.06), P(sg, s0, zB, lip), P(sg, s0, zA, lip), dn);
      }
    }

    // Half-round cover tile rolls along slope.
    if (!isSlate) {
      const pitch = 0.58;
      const nr = Math.max(3, Math.floor((zB - zA - 0.1) / pitch));
      const zStart = (zA + zB) * 0.5 - ((nr - 1) * pitch) * 0.5;
      const rr = 0.085;
      const la = lip * 0.55;
      for (let j = 0; j < nr; j += 1) {
        const zc = zStart + j * pitch;
        const ring = (s: number): Array<[Vec3, Vec3]> => {
          const out: Array<[Vec3, Vec3]> = [];
          for (let k = 0; k <= 2; k += 1) {
            const th = (k * Math.PI) / 2;
            const cz = Math.cos(th);
            const cn = Math.sin(th);
            const c = P(sg, s, zc, la);
            out.push([
              [c[0] + n[0] * rr * cn, c[1] + n[1] * rr * cn, c[2] + rr * cz],
              [n[0] * cn, n[1] * cn, cz],
            ]);
          }
          return out;
        };
        const r0 = ring(-0.02);
        const r1 = ring(slant - 0.12);
        for (let k = 0; k < 2; k += 1) {
          Roll.squad(r0[k][0], r0[k + 1][0], r1[k + 1][0], r1[k][0], r0[k][1], r0[k + 1][1], r1[k + 1][1], r1[k][1]);
        }
        const cap = P(sg, -0.02, zc, la);
        for (let k = 0; k < 2; k += 1) {
          Roll.tri(cap, r0[k][0], r0[k + 1][0], dn);
        }
      }
    }

    // Fascia board + soffit + rafter tails + eaves gutter.
    const x0 = sg * xe;
    const x1 = sg * (xe + 0.05);
    Fascia.box(Math.min(x0, x1), yU(xe) - 0.09, zA, Math.max(x0, x1), yE + 0.01, zB);
    Soffit.quad([sg * xe, yU(xe), zA], [sg * xe, yU(xe), zB], [0, h + rise, zB], [0, h + rise, zA], [sg * sa, -ca, 0]);
    if (alongX) {
      const nTails = Math.max(3, Math.floor((D - 0.3) / 1.35));
      for (let k = 0; k <= nTails; k += 1) {
        const zc = -D * 0.5 + 0.15 + ((D - 0.3) * k) / nTails;
        Soffit.prism(
          [
            [sg * (half - 0.02), yU(half - 0.02)],
            [sg * (xe - 0.05), yU(xe - 0.05)],
            [sg * (xe - 0.05), yU(xe - 0.05) - 0.11],
            [sg * (half - 0.02), yU(half - 0.02) - 0.11],
          ],
          zc - 0.04,
          zc + 0.04,
        );
      }
      const gx = sg * (xe + 0.13);
      const gy = yU(xe) + 0.02;
      Gutter.tube([[gx, gy, zA + 0.06], [gx, gy, zB - 0.06]], 0.065, 6, true);
      if (sg > 0) {
        const zp = zA + 0.45;
        const wx = sg * (half + 0.1);
        Gutter.tube([[gx, gy - 0.04, zp], [gx, gy - 0.35, zp], [wx, gy - 0.65, zp], [wx, 0.25, zp]], 0.05, 5, true);
      }
    }
  }

  // Barge boards on gable ends.
  const yTop = (x: number) => yE + 0.08 / ca + (xe - Math.abs(x)) * ta;
  const hb = 0.26 / ca;
  const xb = xe + 0.04;
  for (const e of stepped ? [-1] : [-1, 1]) {
    for (const sg of [-1, 1]) {
      const poly: Array<[number, number]> = [
        [sg * xb, yTop(xb)],
        [0, yTop(0)],
        [0, yTop(0) - hb],
        [sg * xb, yTop(xb) - hb],
      ];
      const za = e > 0 ? zB + 0.004 : zA - 0.064;
      Fascia.prism(sg > 0 ? poly : poly.slice().reverse(), za, za + 0.06);
    }
  }

  // Ridge roll.
  const yR = h + rise + thickness + 0.04;
  const rr = 0.15;
  const ns = 5;
  const as = Math.min(1.3, ang + 0.25);
  const ridgeRing = (z: number): Array<[Vec3, Vec3]> => {
    const out: Array<[Vec3, Vec3]> = [];
    for (let k = 0; k <= ns; k += 1) {
      const th = -as + (k / ns) * (Math.PI + 2 * as);
      const nx = Math.cos(th);
      const ny = Math.sin(th);
      out.push([
        [nx * rr, yR + ny * rr, z],
        [nx, ny, 0],
      ]);
    }
    return out;
  };
  const rr0 = ridgeRing(zA - 0.05);
  const rr1 = ridgeRing(zB + 0.05);
  for (let k = 0; k < ns; k += 1) {
    Ridge.squad(rr1[k][0], rr1[k + 1][0], rr0[k + 1][0], rr0[k][0], rr1[k][1], rr1[k + 1][1], rr0[k + 1][1], rr0[k][1]);
  }

  // Crow-stepped street gable (signature town_canyon silhouette from majo-no-tabitabi).
  if (stepped) {
    const Cap = local.get("stone").colorHex(pal.stoneLightHex);
    const nSteps = Math.max(3, Math.round(half / 0.75));
    const sw = half / nSteps;
    const z0 = D * 0.5 - 0.36;
    const z1 = D * 0.5 + 0.06;
    for (const sg of [-1, 1]) {
      for (let i = 0; i < nSteps; i += 1) {
        const xa = half - i * sw;
        const xb2 = xa - sw;
        const top = h + ((i + 1) / nSteps) * rise + thickness + 0.34;
        const [lo, hi] = sg > 0 ? [xb2, xa] : [-xa, -xb2];
        Wall.box(lo, h - 0.04, z0, hi, top, z1, "ny");
        Cap.slab(lo - 0.05, top, z0 - 0.05, hi + 0.05, top + 0.11, z1 + 0.05, 0.025, false);
      }
    }
    Wall.box(-0.3, h + rise, z0, 0.3, h + rise + thickness + 0.78, z1, "ny");
    Cap.slab(-0.35, h + rise + thickness + 0.78, z0 - 0.05, 0.35, h + rise + thickness + 0.9, z1 + 0.05, 0.025, false);
  }

  // Optional roof dormer when eaves face the street.
  if (alongX && rise > 1.8 && seed % 2 === 0) {
    const dw = 1.05;
    const xf = xe - 0.95;
    const yb = yE + (xe - xf) * ta;
    const yw = yb + 1.15;
    const yr = yw + dw * 0.42;
    const xin = xe - (yw - yE) / ta;
    const xr = xe - (yr - yE) / ta;
    const Frame = local.get("timber").colorHex(pal.timberHex);
    const Glass = local.get("glass").colorHex(pal.glassHex);
    for (const e of [-1, 1]) {
      Wall.tri([-xf, yb - 0.08, (e * dw) / 2], [-xf, yw, (e * dw) / 2], [-xin, yw, (e * dw) / 2], [0, 0, e]);
      Roll.quad([-xf - 0.12, yw - 0.05, e * (dw * 0.5 + 0.12)], [-xf - 0.12, yr + 0.04, 0], [-xr, yr + 0.04, 0], [-xin + 0.08, yw - 0.05, e * (dw * 0.5 + 0.12)], [-0.2, 1, e]);
    }
    Wall.quad([-xf, yb - 0.08, -dw * 0.5], [-xf, yb - 0.08, dw * 0.5], [-xf, yw, dw * 0.5], [-xf, yw, -dw * 0.5], [-1, 0, 0]);
    Wall.tri([-xf, yw, -dw * 0.5], [-xf, yw, dw * 0.5], [-xf, yr, 0], [-1, 0, 0]);
    Frame.box(-xf - 0.05, yb + 0.12, -0.34, -xf + 0.05, yw - 0.1, 0.34);
    Glass.quad([-xf - 0.055, yb + 0.18, -0.28], [-xf - 0.055, yb + 0.18, 0.28], [-xf - 0.055, yw - 0.16, 0.28], [-xf - 0.055, yw - 0.16, -0.28], [-1, 0, 0]);
  }

  B.appendTransformed(local, 0, 0, 0, alongX ? Math.PI * 0.5 : 0);
  return { ridgeTopY: yR + rr };
}

/** 4-sided pyramid/hip tiled roof for tower houses and pavilions. */
function buildHipRoof(
  B: MaterialBuckets,
  pal: HousePalette,
  w: number,
  d: number,
  h: number,
  rise: number,
  ov = 0.5,
): { ridgeTopY: number } {
  const ex = w * 0.5 + ov;
  const ez = d * 0.5 + ov;
  const yE = h + 0.18 - ov * 0.45;
  const yA = h + rise + 0.2;
  const slant = Math.hypot(Math.max(ex, ez), yA - yE);
  const courses = Math.max(4, Math.round(slant / 0.55));
  const lip = 0.042;

  const Tile = B.get(pal.roofFamily).colorHex(pal.roofHex);
  const Hip = B.get(pal.roofFamily).colorHex(toneHex(pal.roofHex, 0.84));
  const Fascia = B.get("timber").colorHex(0x7c5940);
  const Soffit = B.get("timber").colorHex(0x634632);
  const Finial = B.get("metal").colorHex(0x9d7c46);

  const corners: Array<[number, number]> = [
    [-ex, ez],
    [ex, ez],
    [ex, -ez],
    [-ex, -ez],
  ];
  const apex: Vec3 = [0, yA, 0];

  for (let f = 0; f < 4; f += 1) {
    const [ax, az] = corners[f];
    const [bx, bz] = corners[(f + 1) % 4];
    const aPt: Vec3 = [ax, yE, az];
    const bPt: Vec3 = [bx, yE, bz];
    const ux = bx - ax;
    const uz = bz - az;
    const vx = -ax;
    const vy = yA - yE;
    const vz = -az;
    let nx = vy * uz;
    let ny = vz * ux - vx * uz;
    let nz = -vy * ux;
    if (ny < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    const len = Math.hypot(nx, ny, nz) || 1;
    const n: Vec3 = [nx / len, ny / len, nz / len];
    const dn: Vec3 = [n[0], -n[1] * 0.2 - 0.5, n[2]];
    const at = (p: Vec3, t: number, l: number): Vec3 => [
      p[0] + (apex[0] - p[0]) * t + n[0] * l,
      p[1] + (apex[1] - p[1]) * t + n[1] * l,
      p[2] + (apex[2] - p[2]) * t + n[2] * l,
    ];
    for (let i = 0; i < courses; i += 1) {
      const t0 = i / courses;
      const t1 = Math.min(0.99, (i + 1) / courses);
      Tile.quad(at(aPt, t0, lip), at(bPt, t0, lip), at(bPt, t1, 0), at(aPt, t1, 0), n);
      Tile.quad(at(aPt, t0, i ? 0 : -0.06), at(bPt, t0, i ? 0 : -0.06), at(bPt, t0, lip), at(aPt, t0, lip), dn);
    }

    const ox = n[0];
    const oz = n[2];
    const ol = Math.hypot(ox, oz) || 1;
    const outX = ox / ol;
    const outZ = oz / ol;
    const e0: Vec3 = [ax + outX * 0.05, yE - 0.22, az + outZ * 0.05];
    const e1: Vec3 = [bx + outX * 0.05, yE - 0.22, bz + outZ * 0.05];
    Fascia.quad(e0, e1, [e1[0], yE + 0.01, e1[2]], [e0[0], yE + 0.01, e0[2]], [outX, 0, outZ]);
    Soffit.quad([ax, yE - 0.21, az], [bx, yE - 0.21, bz], [(bx * w * 0.5) / ex, h, (bz * d * 0.5) / ez], [(ax * w * 0.5) / ex, h, (az * d * 0.5) / ez], [0, -1, 0]);
  }

  for (const [cx, cz] of corners) {
    Hip.tube([[cx * 1.01, yE + 0.05, cz * 1.01], [0, yA + 0.05, 0]], 0.09, 5, true);
  }
  Finial.lathe([[0.09, yA - 0.04], [0.05, yA + 0.55], [0.14, yA + 0.72], [0.01, yA + 1.0]], 6);
  return { ridgeTopY: yA + 1.0 };
}

/** Add rooftop galvanized solar water heater (vacuum-tube array, insulated cylinder tank, and steel A-frame). */
function addSolarWaterHeater(B: MaterialBuckets, cx: number, yBase: number, cz: number, yawRad = 0): void {
  const local = new MaterialBuckets();
  const Frame = local.get("metal").colorHex(0x636b73);
  const TubeMat = local.get("metal").colorHex(0x3a4654);
  const Tank = local.get("metal").colorHex(0xdde3e8);
  const Cap = local.get("metal").colorHex(0x454c54);
  const ArrayGlass = local.get("glass").colorHex(0x1c3557);

  // Sloped collector base panel tilted ~38 deg facing +Z.
  const zFront = 0.62;
  const zBack = -0.45;
  const yFront = 0.14;
  const yTop = 1.0;

  // Support A-frame rack grounded at local y=0.
  for (const sx of [-0.72, 0.72]) {
    Frame.box(sx - 0.03, 0, zFront - 0.03, sx + 0.03, yFront + 0.04, zFront + 0.03, "ny");
    Frame.box(sx - 0.03, 0, zBack - 0.03, sx + 0.03, yTop + 0.08, zBack + 0.03, "ny");
    Frame.beam([sx, yFront, zFront], [sx, yTop, zBack], 0.045, 0.045);
    Frame.beam([sx, 0.08, zBack], [sx, yFront + 0.02, zFront], 0.035, 0.035);
  }
  Frame.box(-0.78, 0.04, zBack - 0.03, 0.78, 0.09, zBack + 0.03);

  // Dark indigo vacuum-tube collector backing + raised glass-tube ribs so it reads clearly under drone zoom.
  ArrayGlass.quad(
    [-0.82, yFront, zFront],
    [0.82, yFront, zFront],
    [0.82, yTop, zBack],
    [-0.82, yTop, zBack],
    [0, 0.8, 0.6],
  );
  ArrayGlass.quad(
    [-0.82, yFront - 0.04, zFront],
    [0.82, yFront - 0.04, zFront],
    [0.82, yFront, zFront],
    [-0.82, yFront, zFront],
    [0, -0.4, 0.9],
  );
  for (let i = 0; i < 6; i += 1) {
    const rx = -0.68 + (i / 5) * 1.36;
    TubeMat.tube(
      [
        [rx, yFront + 0.035, zFront - 0.02],
        [rx, yTop + 0.035, zBack + 0.02],
      ],
      0.038,
      5,
      true,
    );
  }

  // Horizontal cylindrical insulated tank along ridge + dark end-ring caps.
  Tank.tube(
    [
      [-0.88, 1.18, zBack],
      [0.88, 1.18, zBack],
    ],
    0.22,
    8,
    true,
  );
  for (const sx of [-0.9, 0.86]) {
    Cap.box(sx, 0.95, zBack - 0.23, sx + 0.04, 1.41, zBack + 0.23);
  }

  B.appendTransformed(local, cx, yBase, cz, yawRad);
}

/** Add a wall-mounted split AC outdoor unit (local +Z faces outward from wall). */
function addAcUnit(B: MaterialBuckets, cx: number, cy: number, cz: number, yawRad = 0): void {
  const local = new MaterialBuckets();
  const Casing = local.get("metal").colorHex(0xcfd5da);
  const Grille = local.get("metal").colorHex(0x2b3036);
  const Fin = local.get("metal").colorHex(0xaeb5bc);
  const Bracket = local.get("metal").colorHex(0x585f66);
  const Pipe = local.get("plaster").colorHex(0xc4beb2);

  // Sheet-metal compressor housing protruding +0.30m from wall.
  Casing.box(-0.39, -0.27, 0.02, 0.39, 0.27, 0.3);
  // Dark recessed fan grille on left + louver vents on right.
  Grille.box(-0.31, -0.19, 0.295, 0.07, 0.19, 0.32, "nz");
  Fin.box(0.14, -0.17, 0.295, 0.32, 0.17, 0.312, "nz");
  // Twin galvanized L-brackets + insulated copper refrigerant pipe returning into wall.
  for (const sx of [-0.26, 0.26]) {
    Bracket.box(sx - 0.025, -0.32, 0.0, sx + 0.025, -0.27, 0.31);
    Bracket.box(sx - 0.025, -0.48, 0.0, sx + 0.025, -0.27, 0.04);
  }
  Pipe.tube(
    [
      [0.37, -0.12, 0.18],
      [0.45, -0.1, 0.14],
      [0.45, 0.06, 0.02],
    ],
    0.025,
    5,
    true,
  );

  B.appendTransformed(local, cx, cy, cz, yawRad);
}

/** Add a vertical rainwater downspout with wall clamps and bottom discharge elbow. */
function addDownspout(
  B: MaterialBuckets,
  x: number,
  y0: number,
  y1: number,
  z: number,
  outX: number,
  outZ: number,
): void {
  if (y1 - y0 < 1.2) return;
  const Pipe = B.get("metal").colorHex(0x5e666e);
  Pipe.tube(
    [
      [x, y0 + 0.2, z],
      [x, y1, z],
    ],
    0.042,
    6,
    true,
  );
  // Bottom angled elbow kicking water outward from plinth.
  const len = Math.hypot(outX, outZ) || 1;
  const dx = (outX / len) * 0.24;
  const dz = (outZ / len) * 0.24;
  Pipe.tube(
    [
      [x, y0 + 0.22, z],
      [x + dx, y0 + 0.07, z + dz],
    ],
    0.04,
    5,
    true,
  );
  // 3 wall clamp bands.
  for (const frac of [0.22, 0.55, 0.86]) {
    const cy = y0 + 0.2 + (y1 - y0 - 0.2) * frac;
    Pipe.box(x - 0.058, cy - 0.025, z - 0.058, x + 0.058, cy + 0.025, z + 0.058);
  }
}

/** Add rooftop access door, solar water heater, and water tank / comms mast onto flat parapet roofs. */
function addRooftopEquipment(B: MaterialBuckets, w: number, d: number, h: number, seed: number): void {
  const sx = -w * 0.22;
  const sz = -d * 0.2;
  const Door = B.get("timber").colorHex(0x4a5e78);
  Door.box(sx - 0.36, h + 0.04, sz + 0.78, sx + 0.36, h + 1.44, sz + 0.84, "nz");

  // Rooftop solar water heater facing south (+Z) on opposite deck quadrant.
  addSolarWaterHeater(B, Math.max(0.65, w * 0.18), h + 0.04, Math.max(0.45, d * 0.14), 0);

  // Secondary rooftop feature: blue polyethylene water tank or Yagi TV/comms antenna.
  if (seed % 2 === 0) {
    const Tank = B.get("cloth").colorHex(0x2f6ca3);
    const Frame = B.get("metal").colorHex(0x5a626a);
    const tx = sx - 1.35;
    const tz = sz + 1.45;
    if (Math.abs(tx) < w * 0.5 - 0.8 && Math.abs(tz) < d * 0.5 - 0.8) {
      Frame.box(tx - 0.42, h + 0.04, tz - 0.42, tx + 0.42, h + 0.24, tz + 0.42);
      Tank.lathe(
        [
          [0.38, 0],
          [0.39, 0.92],
          [0.24, 1.05],
          [0.14, 1.12],
        ],
        8,
        tx,
        h + 0.24,
        tz,
        2,
      );
    }
  } else {
    const Mast = B.get("metal").colorHex(0x889199);
    const mx = -w * 0.5 + 0.48;
    const mz = d * 0.5 - 0.48;
    Mast.tube(
      [
        [mx, h + 0.04, mz],
        [mx, h + 2.35, mz],
      ],
      0.028,
      5,
      true,
    );
    Mast.box(mx - 0.48, h + 2.08, mz - 0.02, mx + 0.48, h + 2.13, mz + 0.02);
    Mast.box(mx - 0.02, h + 1.85, mz - 0.34, mx + 0.02, h + 1.9, mz + 0.34);
    Mast.box(mx - 0.32, h + 2.26, mz - 0.02, mx + 0.32, h + 2.3, mz + 0.02);
  }
}

/** Flat concrete/brick roof with raised parapet wall, stone coping, and rooftop stairwell penthouse. */
function buildParapetFlatRoof(B: MaterialBuckets, pal: HousePalette, w: number, d: number, h: number, seed = 1): void {
  const Parapet = B.get(pal.wallFamily).colorHex(toneHex(pal.wallHex, 0.94));
  const Cap = B.get("stone").colorHex(pal.stoneLightHex);
  const RoofDeck = B.get("stone").colorHex(0x6f716d);
  const pt = 0.24;
  const ph = 0.58;

  RoofDeck.box(-w * 0.5, h - 0.04, -d * 0.5, w * 0.5, h + 0.04, d * 0.5, "ny");
  Parapet.box(-w * 0.5, h, d * 0.5 - pt, w * 0.5, h + ph, d * 0.5);
  Parapet.box(-w * 0.5, h, -d * 0.5, w * 0.5, h + ph, -d * 0.5 + pt);
  Parapet.box(-w * 0.5, h, -d * 0.5 + pt, -w * 0.5 + pt, h + ph, d * 0.5 - pt);
  Parapet.box(w * 0.5 - pt, h, -d * 0.5 + pt, w * 0.5, h + ph, d * 0.5 - pt);

  Cap.slab(-w * 0.5 - 0.04, h + ph, d * 0.5 - pt - 0.03, w * 0.5 + 0.04, h + ph + 0.08, d * 0.5 + 0.04, 0.02);
  Cap.slab(-w * 0.5 - 0.04, h + ph, -d * 0.5 - 0.04, w * 0.5 + 0.04, h + ph + 0.08, -d * 0.5 + pt + 0.03, 0.02);
  Cap.slab(-w * 0.5 - 0.04, h + ph, -d * 0.5 + pt, -w * 0.5 + pt + 0.03, h + ph + 0.08, d * 0.5 - pt, 0.02);
  Cap.slab(w * 0.5 - pt - 0.03, h + ph, -d * 0.5 + pt, w * 0.5 + 0.04, h + ph + 0.08, d * 0.5 - pt, 0.02);

  // Small rooftop stairwell access shed.
  const sx = -w * 0.22;
  const sz = -d * 0.2;
  Parapet.box(sx - 0.9, h, sz - 0.8, sx + 0.9, h + 1.55, sz + 0.8, "ny");
  Cap.slab(sx - 1.0, h + 1.55, sz - 0.9, sx + 1.0, h + 1.67, sz + 0.9, 0.025, false);

  addRooftopEquipment(B, w, d, h, seed);
}

/** Add corner quoins and optional upper-storey half-timber beams onto a building shell. */
function dressFacadeDetails(
  B: MaterialBuckets,
  pal: HousePalette,
  w: number,
  d: number,
  y0: number,
  h: number,
  useTimber: boolean,
): void {
  const Stone = B.get("stone").colorHex(pal.stoneLightHex);
  const Timber = B.get("timber").colorHex(pal.timberHex);

  if (!useTimber) {
    const course = 0.42;
    for (let y = y0, row = 0; y + course <= h - 0.15; y += course, row += 1) {
      const hh = course - 0.03;
      const long = 0.52;
      const short = 0.26;
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const alt = (row + (sx * sz > 0 ? 0 : 1)) % 2 === 0;
          const bw = alt ? long : short;
          const bd = alt ? short : long;
          const cx = sx * (w * 0.5 - bw * 0.5 + 0.03);
          const cz = sz * (d * 0.5 - bd * 0.5 + 0.03);
          Stone.slab(cx - bw * 0.5, y, cz - bd * 0.5, cx + bw * 0.5, y + hh, cz + bd * 0.5, 0.02, false);
        }
      }
    }
    return;
  }

  // Timber corner posts + storey band + K-braces on upper level.
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      Timber.box(
        sx * (w * 0.5 - 0.12) - 0.1,
        y0,
        sz * (d * 0.5 - 0.12) - 0.1,
        sx * (w * 0.5 - 0.12) + 0.1,
        h,
        sz * (d * 0.5 - 0.12) + 0.1,
      );
    }
  }
  const midY = h > 5.0 ? h * 0.5 : h - 0.2;
  Timber.box(-w * 0.5 - 0.06, midY - 0.08, -d * 0.5 - 0.06, w * 0.5 + 0.06, midY + 0.08, d * 0.5 + 0.06);
  Timber.box(-w * 0.5 - 0.08, h - 0.14, -d * 0.5 - 0.08, w * 0.5 + 0.08, h + 0.02, d * 0.5 + 0.08);
  if (h > 5.0) {
    for (const sz of [-1, 1]) {
      const z = sz * (d * 0.5 + 0.025);
      for (const sx of [-1, 1]) {
        Timber.beam([sx * (w * 0.5 - 0.15), midY + 0.1, z], [sx * (w * 0.25), h - 0.15, z], 0.13, 0.07);
      }
    }
  }
}

/** Add an upper balcony with stone slab and timber/iron railings on front facade. */
function addBalcony(B: MaterialBuckets, pal: HousePalette, x: number, y: number, z: number, bw: number): void {
  const Stone = B.get("stone").colorHex(pal.stoneLightHex);
  const Rail = B.get("metal").colorHex(pal.metalHex);
  const bd = 1.05;
  Stone.slab(x - bw * 0.5, y - 0.16, z, x + bw * 0.5, y, z + bd, 0.025, false);
  // Brackets under slab.
  for (const bx of [x - bw * 0.38, x + bw * 0.38]) {
    Stone.bevel(bx - 0.08, y - 0.45, z, bx + 0.08, y - 0.16, z + bd * 0.72, 0.02, "nz");
  }
  // Railings.
  const rh = 0.88;
  Rail.box(x - bw * 0.5 + 0.04, y + rh - 0.04, z + bd - 0.06, x + bw * 0.5 - 0.04, y + rh + 0.03, z + bd);
  Rail.box(x - bw * 0.5 + 0.04, y + rh - 0.04, z, x - bw * 0.5 + 0.1, y + rh + 0.03, z + bd);
  Rail.box(x + bw * 0.5 - 0.1, y + rh - 0.04, z, x + bw * 0.5 - 0.04, y + rh + 0.03, z + bd);
  const posts = Math.max(4, Math.floor(bw / 0.36));
  for (let i = 0; i <= posts; i += 1) {
    const px = x - bw * 0.46 + (bw * 0.92 * i) / posts;
    Rail.box(px - 0.02, y, z + bd - 0.045, px + 0.02, y + rh, z + bd - 0.005);
  }
}

function buildTownhouse(B: MaterialBuckets, fp: BuildingFootprint): void {
  const rnd = mulberry32(fp.seed);
  const pal = makeHousePalette(fp.seed, rnd);
  const local = new MaterialBuckets();
  const w = fp.hw * 2;
  const d = fp.hd * 2;
  const h = fp.wallHeight;
  const plinthH = 0.65;

  buildPlinth(local, pal, w, d, plinthH, 0.62, rnd);
  const Wall = local.get(pal.wallFamily).colorHex(pal.wallHex);
  Wall.box(-w * 0.5, plinthH, -d * 0.5, w * 0.5, h, d * 0.5, "ny");

  const useTimber = fp.style === "townhouse" ? rnd() < 0.55 : fp.style === "stepped_gable" ? false : rnd() < 0.3;
  dressFacadeDetails(local, pal, w, d, plinthH, h, useTimber);

  const hasShop = fp.stories >= 2 && rnd() < 0.48;
  const hasBalcony = fp.stories >= 2 && rnd() < 0.52;
  const dw = 1.08;
  const dh = 2.15;
  addDoor(local, pal, 0, 0, d * 0.5, 0, dw, dh, !hasShop && rnd() < 0.6);

  // Windows across storeys and all 4 facades.
  const winCols = w >= 7.6 ? [-w * 0.3, w * 0.3] : [-w * 0.27, w * 0.27];
  const floorH = (h - plinthH) / Math.max(1, fp.stories);
  for (let s = 0; s < fp.stories; s += 1) {
    const wy = plinthH + (s + 0.52) * floorH;
    for (const wx of winCols) {
      addWindow(local, pal, wx, wy, d * 0.5, 0, 1.0, Math.min(1.42, floorH * 0.52), {
        shutters: s > 0 && rnd() < 0.72,
        flowerBox: s === 1 && rnd() < 0.55,
        surroundIsStone: !useTimber,
      });
      addWindow(local, pal, wx, wy, -d * 0.5, Math.PI, 0.95, Math.min(1.32, floorH * 0.48), {
        shutters: s > 0 && rnd() < 0.45,
        surroundIsStone: !useTimber,
      });
    }
    if (d >= 5.2) {
      for (const sx of [-1, 1]) {
        const sideYaw = sx > 0 ? Math.PI * 0.5 : -Math.PI * 0.5;
        addWindow(local, pal, sx * w * 0.5, wy, -d * 0.2, sideYaw, 0.9, Math.min(1.3, floorH * 0.48), {
          shutters: s > 0 && rnd() < 0.5,
          surroundIsStone: !useTimber,
        });
        addWindow(local, pal, sx * w * 0.5, wy, d * 0.2, sideYaw, 0.9, Math.min(1.3, floorH * 0.48), {
          shutters: s > 0 && rnd() < 0.5,
          surroundIsStone: !useTimber,
        });
      }
    }
  }

  if (hasShop) {
    addShopAwning(local, pal, w, d * 0.5, plinthH + floorH * 0.92, fp.seed);
  }
  if (hasBalcony) {
    addBalcony(local, pal, 0, plinthH + floorH, d * 0.5, Math.min(3.4, w * 0.52));
  }

  // Exterior AC compressor units + corner downspouts for close-range UAV realism.
  if (fp.stories >= 2 || rnd() < 0.65) {
    const acStory = fp.stories >= 2 ? 1 : 0;
    const acY = plinthH + (acStory + 0.34) * floorH;
    const acX = winCols[1] + 0.96;
    if (acX < w * 0.5 - 0.45) {
      addAcUnit(local, acX, acY, d * 0.5, 0);
    } else if (d >= 5.2) {
      addAcUnit(local, w * 0.5, acY, 0, Math.PI * 0.5);
    }
    if (fp.stories >= 2 && rnd() < 0.55) {
      addAcUnit(local, -w * 0.5, plinthH + 0.36 * floorH, 0, -Math.PI * 0.5);
    }
  }
  addDownspout(local, w * 0.5 + 0.05, 0, h - 0.08, d * 0.5 + 0.05, 1, 1);
  addDownspout(local, -w * 0.5 - 0.05, 0, h - 0.08, -d * 0.5 - 0.05, -1, -1);

  if (fp.style === "tower_house") {
    const rise = Math.max(w, d) * 0.65;
    buildHipRoof(local, pal, w, d, h, rise);
  } else {
    const stepped = fp.style === "stepped_gable";
    const alongX = !stepped && rnd() < 0.55;
    const span = alongX ? d : w;
    const rise = span * (0.34 + 0.08 * (fp.seed % 3));
    const { ridgeTopY } = buildGableRoof(local, pal, w, d, h, rise, alongX, fp.seed, stepped);
    const chimSide = fp.seed % 2 ? 1 : -1;
    if (rnd() < 0.78) {
      addChimney(local, chimSide * w * 0.24, -d * 0.2, h, ridgeTopY + 0.6, fp.seed);
    }
    if (!stepped && rnd() < 0.42 && w >= 6.0 && d >= 5.0) {
      const solarX = alongX ? w * 0.22 : -chimSide * w * 0.18;
      const solarZ = alongX ? d * 0.16 : d * 0.2;
      addSolarWaterHeater(local, solarX, h + rise * 0.44, solarZ, alongX ? Math.PI * 0.5 : 0);
    }
  }

  B.appendTransformed(local, fp.x, fp.baseY, fp.z, fp.rot);
}

/** Enclosed brick/stone courtyard walls + tiled front gatehouse + main rural house + yard crates/barrels. */
function buildCourtyardHouse(B: MaterialBuckets, fp: BuildingFootprint): void {
  const rnd = mulberry32(fp.seed);
  const pal = makeHousePalette(fp.seed, rnd, rnd() < 0.45);
  const local = new MaterialBuckets();
  const w = fp.hw * 2;
  const d = fp.hd * 2;
  const h = fp.wallHeight;
  const plinthH = 0.55;

  // Main rural dwelling.
  buildPlinth(local, pal, w, d, plinthH, 0.6, rnd);
  const Wall = local.get(pal.wallFamily).colorHex(pal.wallHex);
  Wall.box(-w * 0.5, plinthH, -d * 0.5, w * 0.5, h, d * 0.5, "ny");
  dressFacadeDetails(local, pal, w, d, plinthH, h, false);

  addDoor(local, pal, 0, 0, d * 0.5, 0, 1.05, 2.1, true);
  const floorH = (h - plinthH) / Math.max(1, fp.stories);
  for (let s = 0; s < fp.stories; s += 1) {
    const wy = plinthH + (s + 0.52) * floorH;
    for (const wx of [-w * 0.28, w * 0.28]) {
      addWindow(local, pal, wx, wy, d * 0.5, 0, 1.02, Math.min(1.28, floorH * 0.5), {
        shutters: rnd() < 0.65,
        surroundIsStone: true,
      });
      addWindow(local, pal, wx, wy, -d * 0.5, Math.PI, 0.95, Math.min(1.2, floorH * 0.46), {
        surroundIsStone: true,
      });
    }
  }

  if (fp.seed % 3 === 0 && fp.stories === 1) {
    buildParapetFlatRoof(local, pal, w, d, h, fp.seed);
  } else {
    const rise = d * (0.34 + 0.05 * (fp.seed % 3));
    const { ridgeTopY } = buildGableRoof(local, pal, w, d, h, rise, true, fp.seed, false);
    addChimney(local, -w * 0.25, -d * 0.18, h, ridgeTopY + 0.45, fp.seed);
    if (rnd() < 0.65 && w >= 6.4 && d >= 5.2) {
      addSolarWaterHeater(local, w * 0.22, h + rise * 0.44, d * 0.15, 0);
    }
  }

  // Wall-mounted AC unit + eaves downspouts on rural dwelling.
  addAcUnit(local, w * 0.5, plinthH + 0.42 * floorH, -d * 0.15, Math.PI * 0.5);
  addDownspout(local, w * 0.5 + 0.05, 0, h - 0.06, -d * 0.5 - 0.05, 1, -1);
  addDownspout(local, -w * 0.5 - 0.05, 0, h - 0.06, -d * 0.5 - 0.05, -1, -1);

  // Front courtyard enclosure (围墙 + 门楼).
  const yardDepth = Math.max(2.4, fp.occOffsetZ * 2);
  const yFront = d * 0.5 + yardDepth;
  const wallH = 1.95;
  const wt = 0.38;
  const YardWall = local.get("brick").colorHex(toneHex(pal.wallFamily === "brick" ? pal.wallHex : 0x9b664b, 0.92));
  const YardPlinth = local.get("stone").colorHex(pal.stoneDarkHex);
  const YardCap = local.get("roof_tile").colorHex(toneHex(pal.roofHex, 0.9));

  // Side walls from house front corners to courtyard front wall.
  for (const sx of [-1, 1]) {
    const x0 = sx < 0 ? -w * 0.5 : w * 0.5 - wt;
    const x1 = x0 + wt;
    YardPlinth.box(x0 - 0.03, -1.4, d * 0.5, x1 + 0.03, 0.38, yFront);
    YardWall.box(x0, 0.38, d * 0.5, x1, wallH, yFront, "ny");
    YardCap.slab(x0 - 0.08, wallH, d * 0.5, x1 + 0.08, wallH + 0.16, yFront + 0.04, 0.05, false);
  }

  // Front courtyard wall split by gatehouse opening.
  const gateHalf = 1.35;
  for (const sx of [-1, 1]) {
    const xA = sx < 0 ? -w * 0.5 : gateHalf;
    const xB = sx < 0 ? -gateHalf : w * 0.5;
    if (xB - xA < 0.4) continue;
    YardPlinth.box(xA, -1.4, yFront - wt, xB, 0.38, yFront + 0.03);
    YardWall.box(xA, 0.38, yFront - wt, xB, wallH, yFront, "ny");
    YardCap.slab(xA - 0.04, wallH, yFront - wt - 0.08, xB + 0.04, wallH + 0.16, yFront + 0.08, 0.05, false);
  }

  // Gate piers + tiled gatehouse hood (门楼) + double-leaf iron courtyard gate + pier utility/mailbox.
  for (const sx of [-1, 1]) {
    const px = sx * (gateHalf + 0.18);
    YardPlinth.box(px - 0.25, -1.4, yFront - wt - 0.06, px + 0.25, wallH + 0.55, yFront + 0.1);
  }
  const GateRoof = local.get("roof_tile").colorHex(pal.roofHex);
  const gx = gateHalf + 0.65;
  const gy = wallH + 0.55;
  GateRoof.quad([-gx, gy, yFront + 0.42], [gx, gy, yFront + 0.42], [gx, gy + 0.55, yFront - wt * 0.5], [-gx, gy + 0.55, yFront - wt * 0.5], [0, 1, 0.7]);
  GateRoof.quad([-gx, gy + 0.55, yFront - wt * 0.5], [gx, gy + 0.55, yFront - wt * 0.5], [gx, gy, yFront - wt - 0.42], [-gx, gy, yFront - wt - 0.42], [0, 1, -0.7]);

  // Double-leaf wrought-iron courtyard gate (left closed, right slightly ajar inward) + pier mailbox.
  const GateIron = local.get("metal").colorHex(fp.seed % 2 === 0 ? 0x304c40 : 0x3a4652);
  const buildGateLeaf = (hingeX: number, hingeZ: number, leafW: number, dirSign: number, ajarYaw: number) => {
    const gLocal = new MaterialBuckets();
    const G = gLocal.get("metal").colorHex(fp.seed % 2 === 0 ? 0x304c40 : 0x3a4652);
    const xStart = dirSign > 0 ? 0 : -leafW;
    const xEnd = dirSign > 0 ? leafW : 0;
    G.box(xStart, 0.06, -0.025, xEnd, 0.58, 0.025);
    G.box(xStart, 1.56, -0.025, xEnd, 1.64, 0.025);
    G.box(xStart, 0.58, -0.025, xStart + 0.055, 1.64, 0.025);
    G.box(xEnd - 0.055, 0.58, -0.025, xEnd, 1.64, 0.025);
    const bars = 4;
    for (let b = 1; b <= bars; b += 1) {
      const bx = xStart + (leafW * b) / (bars + 1);
      G.box(bx - 0.016, 0.58, -0.016, bx + 0.016, 1.72, 0.016);
    }
    local.appendTransformed(gLocal, hingeX, 0, hingeZ, ajarYaw);
  };
  const gateZ = yFront - wt * 0.5;
  buildGateLeaf(-gateHalf + 0.04, gateZ, gateHalf - 0.08, 1, 0);
  buildGateLeaf(gateHalf - 0.04, gateZ, gateHalf - 0.08, -1, 0.31);
  void GateIron;
  local.get("metal").colorHex(fp.seed % 2 === 0 ? 0x325c8a : 0x9e4135).box(
    gateHalf + 0.06,
    1.15,
    yFront + 0.08,
    gateHalf + 0.34,
    1.48,
    yFront + 0.24,
    "nz",
  );

  // Corrugated steel courtyard lean-to shed (彩钢棚) tucked strictly inside one courtyard side wall.
  if (yardDepth >= 2.8 && w >= 6.8 && rnd() < 0.72) {
    const side = fp.seed % 2 === 0 ? -1 : 1;
    const wallInnerX = side < 0 ? -w * 0.5 + wt : w * 0.5 - wt;
    const shedW = Math.min(2.2, w * 0.28);
    const outerX = side < 0 ? wallInnerX + shedW : wallInnerX - shedW;
    const z0 = d * 0.5 + 0.15;
    const z1 = Math.min(yFront - wt - 0.35, z0 + yardDepth * 0.62);
    const highY = 2.15;
    const lowY = 1.85;
    const SteelPost = local.get("metal").colorHex(0x5b636b);
    const Corrugated = local.get("roof_slate").colorHex(fp.seed % 3 === 1 ? 0x929ea8 : 0x33689c);
    for (const pz of [z0 + 0.18, z1 - 0.18]) {
      SteelPost.box(outerX - 0.045, 0, pz - 0.045, outerX + 0.045, lowY, pz + 0.045, "ny");
    }
    const minX = Math.min(wallInnerX, outerX);
    const maxX = Math.max(wallInnerX, outerX);
    const yL = side < 0 ? highY : lowY;
    const yR = side < 0 ? lowY : highY;
    Corrugated.quad([minX, yL, z1], [maxX, yR, z1], [maxX, yR, z0], [minX, yL, z0], [0, 1, 0]);
    Corrugated.quad([minX, yL - 0.05, z0], [maxX, yR - 0.05, z0], [maxX, yR - 0.05, z1], [minX, yL - 0.05, z1], [0, -1, 0]);
    Corrugated.quad([minX, yL - 0.05, z1], [maxX, yR - 0.05, z1], [maxX, yR, z1], [minX, yL, z1], [0, 0, 1]);
    Corrugated.quad([maxX, yR - 0.05, z0], [minX, yL - 0.05, z0], [minX, yL, z0], [maxX, yR, z0], [0, 0, -1]);
    // 5 raised longitudinal corrugation ribs.
    for (let r = 0; r < 5; r += 1) {
      const f = (r + 0.5) / 5;
      const rx = minX + (maxX - minX) * f;
      const ry = yL + (yR - yL) * f;
      Corrugated.box(rx - 0.028, ry, z0 + 0.02, rx + 0.028, ry + 0.032, z1 - 0.02);
    }
  }

  // Yard crates/barrels + glazed ceramic water vat tucked inside the wall for realistic clutter.
  addCrateGeometry(local, -w * 0.32, 0, d * 0.5 + yardDepth * 0.45, 0.85, 0.72, 0.85, 0.2);
  addDrumGeometry(local, w * 0.3, 0, d * 0.5 + yardDepth * 0.4, 0.3, 0.88);
  local.get("brick").colorHex(0x6f4b38).lathe(
    [
      [0.28, 0],
      [0.37, 0.42],
      [0.32, 0.72],
      [0.35, 0.78],
      [0.28, 0.78],
    ],
    9,
    -w * 0.16,
    0,
    d * 0.5 + yardDepth * 0.35,
    2,
  );

  B.appendTransformed(local, fp.x, fp.baseY, fp.z, fp.rot);
}

/** Battered masonry watchtower with crenellated parapet, observation slits, and timber floor deck. */
function buildWatchtower(B: MaterialBuckets, fp: BuildingFootprint): void {
  const local = new MaterialBuckets();
  const rnd = mulberry32(fp.seed);
  const w = fp.hw * 2;
  const d = fp.hd * 2;
  const h = fp.wallHeight;
  const Stone = local.get("stone").colorHex(0x888378);
  const Trim = local.get("stone").colorHex(0xafa798);
  const Timber = local.get("timber").colorHex(0x634431);
  const Metal = local.get("metal").colorHex(0x41464b);
  const Dark = local.get("glass").colorHex(0x1f2529);

  // Tapered battered stone shaft descending below ground.
  const botW = w * 0.56;
  const botD = d * 0.56;
  const topW = w * 0.48;
  const topD = d * 0.48;
  const cBot: Vec3[] = [
    [-botW, -1.4, botD],
    [botW, -1.4, botD],
    [botW, -1.4, -botD],
    [-botW, -1.4, -botD],
  ];
  const cTop: Vec3[] = [
    [-topW, h, topD],
    [topW, h, topD],
    [topW, h, -topD],
    [-topW, h, -topD],
  ];
  const outs: Vec3[] = [
    [0, 0, 1],
    [1, 0, 0],
    [0, 0, -1],
    [-1, 0, 0],
  ];
  for (let i = 0; i < 4; i += 1) {
    const j = (i + 1) % 4;
    Stone.quad(cBot[i], cBot[j], cTop[j], cTop[i], outs[i]);
  }
  Timber.box(-topW, h - 0.12, -topD, topW, h + 0.02, topD);

  // Corbelled parapet walk + merlons.
  const pw = topW + 0.24;
  const pd = topD + 0.24;
  Trim.slab(-pw, h - 0.35, -pd, pw, h + 0.02, pd, 0.04, false);
  const mh = 0.95;
  const mw = 0.68;
  const mt = 0.32;
  for (const sz of [-1, 1]) {
    for (let x = -pw + mw * 0.5; x <= pw - mw * 0.5 + 0.05; x += mw + 0.46) {
      const z0 = sz > 0 ? pd - mt : -pd;
      const z1 = sz > 0 ? pd : -pd + mt;
      Stone.box(x - mw * 0.5, h, z0, x + mw * 0.5, h + mh, z1, "ny");
      Trim.slab(x - mw * 0.5 - 0.03, h + mh, z0 - 0.03, x + mw * 0.5 + 0.03, h + mh + 0.09, z1 + 0.03, 0.02);
    }
  }
  for (const sx of [-1, 1]) {
    for (let z = -pd + mw * 0.5 + 0.4; z <= pd - mw * 0.5 - 0.35; z += mw + 0.46) {
      const x0 = sx > 0 ? pw - mt : -pw;
      const x1 = sx > 0 ? pw : -pw + mt;
      Stone.box(x0, h, z - mw * 0.5, x1, h + mh, z + mw * 0.5, "ny");
      Trim.slab(x0 - 0.03, h + mh, z - mw * 0.5 - 0.03, x1 + 0.03, h + mh + 0.09, z + mw * 0.5 + 0.03, 0.02);
    }
  }

  // Recessed iron-bound door + vertical observation slits.
  Timber.box(-0.52, 0.0, botD - 0.04, 0.52, 2.05, botD + 0.06, "nz");
  Metal.box(-0.56, 2.05, botD - 0.02, 0.56, 2.2, botD + 0.1, "nz");
  for (const sy of [h * 0.42, h * 0.72]) {
    Dark.box(-0.1, sy - 0.42, topD + 0.02, 0.1, sy + 0.42, topD + 0.08, "nz");
    Dark.box(-0.1, sy - 0.42, -topD - 0.08, 0.1, sy + 0.42, -topD - 0.02, "nz");
  }

  // Timber lookout post & small pitched shelter on half the deck.
  if (rnd() < 0.8) {
    for (const sx of [-topW * 0.6, topW * 0.6]) {
      Timber.box(sx - 0.09, h, -topD * 0.65, sx + 0.09, h + 2.2, -topD * 0.47, "ny");
      Timber.box(sx - 0.09, h, -0.1, sx + 0.09, h + 2.0, 0.08, "ny");
    }
    const Tile = local.get("roof_slate").colorHex(0x525d69);
    Tile.quad([-topW * 0.85, h + 2.0, 0.25], [topW * 0.85, h + 2.0, 0.25], [topW * 0.85, h + 2.4, -topD * 0.85], [-topW * 0.85, h + 2.4, -topD * 0.85], [0, 1, 0.3]);
  }

  B.appendTransformed(local, fp.x, fp.baseY, fp.z, fp.rot);
}

/** Dispatch any BuildingFootprint to its corresponding architectural builder. */
export function buildBuildingForFootprint(B: MaterialBuckets, fp: BuildingFootprint): void {
  if (fp.style === "courtyard") {
    buildCourtyardHouse(B, fp);
  } else if (fp.style === "watchtower") {
    buildWatchtower(B, fp);
  } else {
    buildTownhouse(B, fp);
  }
}

export function addCrateGeometry(
  B: MaterialBuckets,
  x: number,
  y: number,
  z: number,
  w = 1.2,
  h = 1.0,
  d = 1.2,
  yawRad = 0,
): void {
  const local = new MaterialBuckets();
  const Plank = local.get("timber").colorHex(0x9a754c);
  const Frame = local.get("timber").colorHex(0x6e4e31);
  const hw = w * 0.5;
  const hd = d * 0.5;
  Plank.box(-hw + 0.04, 0.04, -hd + 0.04, hw - 0.04, h - 0.04, hd - 0.04, "ny");
  Frame.box(-hw, 0, -hd, hw, 0.08, hd);
  Frame.box(-hw, h - 0.08, -hd, hw, h, hd);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      Frame.box(sx * (hw - 0.06) - 0.06, 0.08, sz * (hd - 0.06) - 0.06, sx * (hw - 0.06) + 0.06, h - 0.08, sz * (hd - 0.06) + 0.06);
    }
  }
  Frame.beam([-hw + 0.05, 0.08, hd - 0.02], [hw - 0.05, h - 0.08, hd - 0.02], 0.09, 0.05);
  Frame.beam([-hw + 0.05, 0.08, -hd + 0.02], [hw - 0.05, h - 0.08, -hd + 0.02], 0.09, 0.05);
  B.appendTransformed(local, x, y, z, yawRad);
}

export function addDrumGeometry(B: MaterialBuckets, x: number, y: number, z: number, radius = 0.3, height = 0.88): void {
  const Metal = B.get("metal").colorHex(0x4c6252);
  Metal.lathe(
    [
      [radius, 0],
      [radius, height * 0.32],
      [radius * 1.06, height * 0.34],
      [radius, height * 0.36],
      [radius, height * 0.64],
      [radius * 1.06, height * 0.66],
      [radius, height * 0.68],
      [radius, height],
    ],
    10,
    x,
    y,
    z,
    3,
  );
}

/** Add roadside utility poles with sagging catenary wires along a road polyline. */
export function buildUtilityPoleLine(
  B: MaterialBuckets,
  points: ReadonlyArray<readonly [number, number]>,
  roadHalfW: number,
  heightAt: (x: number, z: number) => number,
  spacing = 24,
  sideSign = 1,
): void {
  const poles: Array<[number, number, number, number, number]> = [];
  let accum = 0;
  let nextAt = 10;

  for (let i = 0; i < points.length - 1; i += 1) {
    const [ax, az] = points[i];
    const [bx, bz] = points[i + 1];
    const segLen = Math.hypot(bx - ax, bz - az);
    const ux = (bx - ax) / (segLen || 1);
    const uz = (bz - az) / (segLen || 1);
    const nx = -uz * sideSign;
    const nz = ux * sideSign;

    while (nextAt <= accum + segLen) {
      const t = (nextAt - accum) / (segLen || 1);
      const px = ax + (bx - ax) * t + nx * (roadHalfW + 1.25);
      const pz = az + (bz - az) * t + nz * (roadHalfW + 1.25);
      const py = heightAt(px, pz);
      poles.push([px, py, pz, ux, uz]);
      nextAt += spacing;
    }
    accum += segLen;
  }

  const Pole = B.get("timber").colorHex(0x6b5642);
  const Metal = B.get("metal").colorHex(0x5b6268);
  const Wire = B.get("metal").colorHex(0x232629);
  const poleH = 7.4;

  const crossEnds: Array<[Vec3, Vec3]> = [];
  for (const [px, py, pz, ux, uz] of poles) {
    Pole.lathe(
      [
        [0.14, -0.4],
        [0.1, poleH],
      ],
      7,
      px,
      py,
      pz,
      2,
    );
    const yaw = Math.atan2(ux, uz);
    const local = new MaterialBuckets();
    local.get("metal").colorHex(0x5b6268).box(-0.78, poleH - 0.32, -0.05, 0.78, poleH - 0.22, 0.05);
    B.appendTransformed(local, px, py, pz, yaw);

    const nx = Math.cos(yaw);
    const nz = -Math.sin(yaw);
    crossEnds.push([
      [px - nx * 0.65, py + poleH - 0.22, pz - nz * 0.65],
      [px + nx * 0.65, py + poleH - 0.22, pz + nz * 0.65],
    ]);
  }
  void Metal;

  for (let i = 0; i < crossEnds.length - 1; i += 1) {
    for (const wireIdx of [0, 1] as const) {
      const a = crossEnds[i][wireIdx];
      const b = crossEnds[i + 1][wireIdx];
      const dist = Math.hypot(b[0] - a[0], b[2] - a[2]);
      if (dist > spacing * 1.8) continue;
      const sag = Math.min(0.95, dist * 0.032);
      const catenary: Vec3[] = [];
      for (let s = 0; s <= 4; s += 1) {
        const u = s / 4;
        catenary.push([
          a[0] + (b[0] - a[0]) * u,
          a[1] + (b[1] - a[1]) * u - 4 * sag * u * (1 - u),
          a[2] + (b[2] - a[2]) * u,
        ]);
      }
      Wire.tube(catenary, 0.018, 4, false);
    }
  }
}

export function buildStreetLamp(B: MaterialBuckets, x: number, y: number, z: number, yawRad = 0): void {
  const local = new MaterialBuckets();
  const Iron = local.get("metal").colorHex(0x31363b);
  const Glass = local.get("glass").colorHex(0xf3d48c);

  Iron.lathe(
    [
      [0.24, -0.2],
      [0.2, 0.18],
      [0.12, 0.6],
      [0.065, 0.85],
      [0.045, 3.6],
    ],
    8,
    0,
    0,
    0,
    2,
  );
  Iron.beam([0, 3.35, 0], [0, 3.65, 0.45], 0.055, 0.055);
  Glass.box(-0.13, 3.25, 0.33, 0.13, 3.55, 0.59);
  Iron.slab(-0.18, 3.55, 0.28, 0.18, 3.66, 0.64, 0.04, false);
  B.appendTransformed(local, x, y, z, yawRad);
}

export function buildPlazaWell(B: MaterialBuckets, x: number, y: number, z: number): void {
  const local = new MaterialBuckets();
  const Stone = local.get("stone").colorHex(0xa89f90);
  const Wood = local.get("timber").colorHex(0x6e4c36);
  const Roof = local.get("roof_tile").colorHex(0xa84d31);

  Stone.lathe(
    [
      [0.95, -0.3],
      [0.95, 0.85],
      [0.68, 0.85],
      [0.68, 0.2],
    ],
    12,
    0,
    0,
    0,
    0,
  );
  for (const sx of [-0.78, 0.78]) {
    Wood.box(sx - 0.08, 0.75, -0.08, sx + 0.08, 2.35, 0.08);
  }
  Wood.tube([[-0.82, 1.85, 0], [0.82, 1.85, 0]], 0.06, 6, true);
  Roof.quad([-1.15, 2.2, 1.05], [1.15, 2.2, 1.05], [1.15, 2.85, 0], [-1.15, 2.85, 0], [0, 1, 0.7]);
  Roof.quad([-1.15, 2.85, 0], [1.15, 2.85, 0], [1.15, 2.2, -1.05], [-1.15, 2.2, -1.05], [0, 1, -0.7]);
  B.appendTransformed(local, x, y, z, 0.35);
}

export function buildMarketStall(B: MaterialBuckets, x: number, y: number, z: number, yawRad: number, seed: number): void {
  const local = new MaterialBuckets();
  const Wood = local.get("timber").colorHex(0x7c573c);
  const Cloth = local.get("cloth");
  const c1 = seed % 2 === 0 ? 0xb5533e : 0x3b677d;
  const c2 = 0xeee5cf;

  Wood.box(-1.35, 0.0, -0.65, 1.35, 0.88, 0.65, "ny");
  for (const sx of [-1.28, 1.28]) {
    Wood.box(sx - 0.06, 0.88, -0.62, sx + 0.06, 2.25, -0.5);
    Wood.box(sx - 0.06, 0.88, 0.5, sx + 0.06, 2.05, 0.62);
  }
  const segs = 6;
  const sw = 2.9 / segs;
  for (let i = 0; i < segs; i += 1) {
    const x0 = -1.45 + i * sw;
    const x1 = x0 + sw;
    Cloth.colorHex(i % 2 === 0 ? c1 : c2);
    Cloth.quad([x0, 2.02, 0.82], [x1, 2.02, 0.82], [x1, 2.38, -0.78], [x0, 2.38, -0.78], [0, 1, 0.25]);
  }
  addCrateGeometry(local, -0.6, 0.88, 0.05, 0.65, 0.45, 0.55, 0.15);
  addCrateGeometry(local, 0.45, 0.88, -0.05, 0.72, 0.4, 0.52, -0.2);
  B.appendTransformed(local, x, y, z, yawRad);
}

export function buildBarricade(B: MaterialBuckets, x: number, y: number, z: number, yawRad: number): void {
  const local = new MaterialBuckets();
  const Concrete = local.get("stone").colorHex(0x9a9992);
  const Stripe = local.get("metal").colorHex(0xb84c35);
  const Cream = local.get("plaster").colorHex(0xe2dccd);

  // Twin sloped Jersey-barrier blocks + striped steel gate arm.
  for (const sx of [-1.25, 1.25]) {
    Concrete.slab(sx - 0.95, -0.1, -0.35, sx + 0.95, 0.35, 0.35, 0.04, false);
    Concrete.slab(sx - 0.92, 0.35, -0.2, sx + 0.92, 0.92, 0.2, 0.06, false);
  }
  for (let i = 0; i < 6; i += 1) {
    const x0 = -1.6 + i * 0.53;
    const mat = i % 2 === 0 ? Stripe : Cream;
    mat.box(x0, 1.02, -0.05, x0 + 0.53, 1.18, 0.05);
  }
  B.appendTransformed(local, x, y, z, yawRad);
}

export function buildFacetedRock(B: MaterialBuckets, x: number, y: number, z: number, scale: number, seed: number): void {
  const rnd = mulberry32(seed);
  const Rock = B.get("rock").colorHex(toneHex(0x6e6c64, 0.88 + rnd() * 0.24));
  const local = new GeoBuilder().colorHex(toneHex(0x6e6c64, 0.88 + rnd() * 0.24));

  // Build an irregular faceted boulder by displacing icosahedron-like rings around Y.
  const rings = 3;
  const segs = 7;
  const pts: Vec3[][] = [];
  for (let r = 0; r <= rings; r += 1) {
    const phi = (r / rings) * Math.PI;
    const rad = Math.sin(phi) * scale;
    const py = (-Math.cos(phi) * 0.65 + 0.35) * scale;
    const row: Vec3[] = [];
    for (let s = 0; s < segs; s += 1) {
      const th = (s / segs) * Math.PI * 2 + r * 0.4;
      const jitter = 0.78 + 0.42 * (0.5 + 0.5 * noise2(Math.cos(th) * 2.5 + seed, Math.sin(th) * 2.5 + r));
      row.push([Math.cos(th) * rad * jitter, py * (0.85 + 0.25 * jitter), Math.sin(th) * rad * jitter]);
    }
    pts.push(row);
  }
  for (let r = 0; r < rings; r += 1) {
    for (let s = 0; s < segs; s += 1) {
      const ns = (s + 1) % segs;
      const a = pts[r][s];
      const b = pts[r][ns];
      const c = pts[r + 1][ns];
      const d = pts[r + 1][s];
      const cx = (a[0] + b[0] + c[0] + d[0]) * 0.25;
      const cy = (a[1] + b[1] + c[1] + d[1]) * 0.25;
      const cz = (a[2] + b[2] + c[2] + d[2]) * 0.25;
      local.quad(a, b, c, d, [cx, cy - 0.1 * scale, cz]);
    }
  }
  Rock.appendTransformed(local, x, y, z, rnd() * Math.PI * 2);
}

/** Multi-lobe broadleaf or conifer tree built from explicit geometry (no flat sprite cards). */
export function buildTree(
  B: MaterialBuckets,
  x: number,
  y: number,
  z: number,
  kind: "broadleaf" | "conifer",
  scale: number,
  seed: number,
): void {
  const rnd = mulberry32(seed);
  const local = new MaterialBuckets();
  const Bark = local.get("bark").colorHex(kind === "conifer" ? 0x574031 : 0x694e3b);
  const leafBase = kind === "conifer" ? 0x3b593a : rnd() < 0.35 ? 0x5d7a3c : 0x4b6e3a;

  if (kind === "conifer") {
    const h = 7.4 * scale;
    Bark.lathe(
      [
        [0.24 * scale, -0.35],
        [0.14 * scale, h * 0.45],
        [0.05 * scale, h * 0.92],
      ],
      6,
      0,
      0,
      0,
      2,
    );
    const tiers = 4;
    for (let t = 0; t < tiers; t += 1) {
      const u = t / (tiers - 1);
      const ty = h * (0.24 + u * 0.56);
      const r = (2.15 - u * 1.25) * scale;
      const th = (2.3 - u * 0.7) * scale;
      const Fol = local.get("foliage").colorHex(toneHex(leafBase, 0.9 + u * 0.18));
      Fol.lathe(
        [
          [0.02, ty - 0.12 * scale],
          [r, ty],
          [r * 0.52, ty + th * 0.55],
          [0.02, ty + th],
        ],
        7,
        0,
        0,
        0,
        0,
        t * 0.45,
        true,
      );
    }
  } else {
    const h = 5.4 * scale;
    Bark.lathe(
      [
        [0.28 * scale, -0.35],
        [0.19 * scale, h * 0.3],
        [0.14 * scale, h * 0.58],
      ],
      7,
      0,
      0,
      0,
      2,
    );
    const lobes: Array<[number, number, number, number]> = [
      [0, h * 0.78, 0, 1.85],
      [-1.05, h * 0.66, 0.6, 1.35],
      [1.0, h * 0.7, -0.55, 1.32],
      [0.35, h * 0.62, 0.95, 1.25],
      [-0.45, h * 0.72, -0.9, 1.28],
    ];
    for (let l = 0; l < lobes.length; l += 1) {
      const [lx, ly, lz, lr] = lobes[l];
      const Fol = local.get("foliage").colorHex(toneHex(leafBase, 0.88 + rnd() * 0.24));
      const r = lr * scale;
      Fol.lathe(
        [
          [0.01, -r * 0.72],
          [r * 0.95, -r * 0.28],
          [r, r * 0.18],
          [r * 0.58, r * 0.65],
          [0.01, r * 0.82],
        ],
        7,
        lx * scale,
        ly,
        lz * scale,
        0,
        l * 0.5,
      );
    }
  }

  B.appendTransformed(local, x, y, z, rnd() * Math.PI * 2);
}

const CIVILIAN_CAR_COLORS = [0xc2c8ce, 0xdfe2e4, 0x4c657c, 0x7c3e3b, 0xb6aa90];

/** Parked civilian sedan / hatchback / rural micro-van grounded strictly at y=0 (local +Z forward). */
export function buildParkedCivilianCar(
  B: MaterialBuckets,
  x: number,
  y: number,
  z: number,
  yawRad = 0,
  seed = 1,
): void {
  const local = new MaterialBuckets();
  const variant = ((Math.abs(seed) % 3) + 3) % 3; // 0: sedan, 1: hatchback, 2: micro-van
  const bodyHex = CIVILIAN_CAR_COLORS[Math.abs(seed * 7) % CIVILIAN_CAR_COLORS.length];

  const Body = local.get("metal").colorHex(bodyHex);
  const Bumper = local.get("metal").colorHex(0x2d3136);
  const Tire = local.get("rock").colorHex(0x1f2226);
  const Rim = local.get("metal").colorHex(0xc8cfd6);
  const Glass = local.get("glass").colorHex(0x2a3e4f);
  const Headlight = local.get("glass").colorHex(0xf0e4b8);
  const Taillight = local.get("cloth").colorHex(0xa8322c);

  const halfW = variant === 2 ? 0.8 : variant === 1 ? 0.84 : 0.86;
  const halfL = variant === 2 ? 1.98 : variant === 1 ? 1.92 : 2.05;
  const wheelR = 0.3;
  const deckY = 0.24;
  const beltY = variant === 2 ? 1.02 : 0.92;
  const roofY = variant === 2 ? 1.82 : variant === 1 ? 1.52 : 1.46;

  // Lower body shell + front/rear dark bumpers.
  Body.slab(-halfW, deckY, -halfL + 0.08, halfW, beltY, halfL - 0.08, 0.06, false);
  Bumper.box(-halfW * 0.96, 0.2, halfL - 0.1, halfW * 0.96, 0.42, halfL + 0.04);
  Bumper.box(-halfW * 0.96, 0.2, -halfL - 0.04, halfW * 0.96, 0.42, -halfL + 0.1);

  // Upper cabin profile varied by sedan / hatchback / micro-van.
  const cabW = halfW * (variant === 2 ? 0.94 : 0.84);
  const cabZBack = variant === 0 ? -halfL * 0.56 : -halfL * 0.88;
  const cabZFront = variant === 2 ? halfL * 0.72 : halfL * 0.34;
  Body.quad(
    [-cabW, roofY, cabZBack],
    [cabW, roofY, cabZBack],
    [cabW, roofY, cabZFront],
    [-cabW, roofY, cabZFront],
    [0, 1, 0],
  );
  // Sloped windshield + rear window + recessed side glass strip.
  Glass.quad(
    [-cabW * 0.92, beltY, cabZFront + 0.24],
    [cabW * 0.92, beltY, cabZFront + 0.24],
    [cabW * 0.9, roofY - 0.04, cabZFront],
    [-cabW * 0.9, roofY - 0.04, cabZFront],
    [0, 0.65, 0.75],
  );
  Glass.quad(
    [cabW * 0.9, beltY, cabZBack - (variant === 0 ? 0.24 : 0.08)],
    [-cabW * 0.9, beltY, cabZBack - (variant === 0 ? 0.24 : 0.08)],
    [-cabW * 0.88, roofY - 0.04, cabZBack],
    [cabW * 0.88, roofY - 0.04, cabZBack],
    [0, 0.65, -0.75],
  );
  for (const sx of [-1, 1]) {
    const xLow = sx * (halfW - 0.03);
    const xTop = sx * cabW;
    Glass.quad(
      [xLow, beltY, cabZFront + 0.12],
      [xLow, beltY, cabZBack - 0.06],
      [xTop, roofY - 0.04, cabZBack],
      [xTop, roofY - 0.04, cabZFront],
      [sx * 0.92, 0.38, 0],
    );
    // Crisp A/B/C pillars.
    Body.beam([xLow, beltY, cabZFront + 0.2], [xTop, roofY, cabZFront], 0.06, 0.05);
    Body.beam([xLow, beltY, (cabZFront + cabZBack) * 0.5], [xTop, roofY, (cabZFront + cabZBack) * 0.5], 0.06, 0.05);
    Body.beam([xLow, beltY, cabZBack - 0.08], [xTop, roofY, cabZBack], 0.07, 0.05);
  }

  // Headlights & taillights.
  for (const sx of [-1, 1]) {
    Headlight.box(sx * halfW * 0.58 - 0.14, 0.54, halfL - 0.02, sx * halfW * 0.58 + 0.14, 0.7, halfL + 0.03, "nz");
    Taillight.box(sx * halfW * 0.6 - 0.13, 0.56, -halfL - 0.03, sx * halfW * 0.6 + 0.13, 0.72, -halfL + 0.02, "nz");
  }

  // 4 grounded wheels centered at y = wheelR (so bottom touches local y=0).
  const wheelZ = halfL * 0.62;
  for (const wz of [-wheelZ, wheelZ]) {
    for (const sx of [-1, 1]) {
      const innerX = sx * (halfW - 0.18);
      const outerX = sx * (halfW + 0.02);
      Tire.tube(
        [
          [innerX, wheelR, wz],
          [outerX, wheelR, wz],
        ],
        wheelR,
        10,
        true,
      );
      Rim.tube(
        [
          [outerX - sx * 0.01, wheelR, wz],
          [outerX + sx * 0.015, wheelR, wz],
        ],
        wheelR * 0.54,
        8,
        true,
      );
    }
  }

  B.appendTransformed(local, x, y, z, yawRad);
}

/** Multi-lobe roadside shrub / hedgerow cluster grounded at y=0. */
export function buildRoadsideShrub(
  B: MaterialBuckets,
  x: number,
  y: number,
  z: number,
  scale = 1,
  seed = 1,
): void {
  const rnd = mulberry32(seed);
  const local = new MaterialBuckets();
  const baseCol = rnd() < 0.45 ? 0x56753b : 0x456637;
  const Stem = local.get("bark").colorHex(0x5c4433);
  Stem.box(-0.08 * scale, -0.1, -0.08 * scale, 0.08 * scale, 0.35 * scale, 0.08 * scale, "ny");

  const lobes: ReadonlyArray<readonly [number, number, number, number]> = [
    [0, 0.36, 0, 0.62],
    [-0.38, 0.28, 0.22, 0.46],
    [0.36, 0.3, -0.2, 0.44],
    [0.1, 0.26, 0.36, 0.42],
  ];
  for (let i = 0; i < lobes.length; i += 1) {
    const [lx, ly, lz, lr] = lobes[i];
    const r = lr * scale * (0.9 + rnd() * 0.22);
    const Fol = local.get("foliage").colorHex(toneHex(baseCol, 0.88 + rnd() * 0.24));
    Fol.lathe(
      [
        [0.01, -r * 0.55],
        [r * 0.92, -r * 0.12],
        [r, r * 0.24],
        [r * 0.52, r * 0.62],
        [0.01, r * 0.78],
      ],
      7,
      lx * scale,
      ly * scale,
      lz * scale,
      0,
      i * 0.6,
      false,
    );
  }

  B.appendTransformed(local, x, y, z, rnd() * Math.PI * 2);
}

/** Deterministic 3-variant street-corner utility & clutter cluster grounded near y=0. */
export function buildStreetUtilityCluster(
  B: MaterialBuckets,
  x: number,
  y: number,
  z: number,
  yawRad = 0,
  seed = 1,
): void {
  const local = new MaterialBuckets();
  const variant = ((Math.abs(seed) % 3) + 3) % 3;

  if (variant === 0) {
    // Outdoor telecom/power transformer cabinet on concrete plinth + steel street trash bin.
    const Concrete = local.get("stone").colorHex(0xa8a49a);
    const Cab = local.get("metal").colorHex(0xc6ccd0);
    const Band = local.get("cloth").colorHex(0xd48e2a);
    const Vent = local.get("metal").colorHex(0x454c54);
    const Bin = local.get("metal").colorHex(0x3b6951);

    Concrete.slab(-0.62, -0.1, -0.45, 0.62, 0.16, 0.45, 0.02, false);
    Cab.box(-0.48, 0.16, -0.3, 0.48, 1.52, 0.3, "ny");
    Cab.slab(-0.53, 1.52, -0.35, 0.53, 1.62, 0.35, 0.03, false);
    Band.box(-0.485, 1.05, -0.305, 0.485, 1.18, 0.305);
    Vent.box(-0.34, 0.32, 0.295, 0.34, 0.62, 0.315, "nz");
    // Steel roadside bin beside cabinet.
    Bin.box(0.74, 0, -0.22, 1.16, 0.86, 0.22, "ny");
    Vent.box(0.72, 0.86, -0.24, 1.18, 0.94, 0.24);
  } else if (variant === 1) {
    // Village wooden/metal noticeboard shelter + low timber bench.
    const Wood = local.get("timber").colorHex(0x6e4b34);
    const Board = local.get("plaster").colorHex(0xe8e0cf);
    const Roof = local.get("roof_tile").colorHex(0x9e4c34);
    for (const sx of [-0.95, 0.95]) {
      Wood.box(sx - 0.06, -0.1, -0.06, sx + 0.06, 2.15, 0.06, "ny");
    }
    Board.box(-0.9, 0.88, -0.04, 0.9, 1.92, 0.04);
    Roof.quad([-1.15, 2.08, 0.34], [1.15, 2.08, 0.34], [1.15, 2.38, 0], [-1.15, 2.38, 0], [0, 1, 0.6]);
    Roof.quad([-1.15, 2.38, 0], [1.15, 2.38, 0], [1.15, 2.08, -0.34], [-1.15, 2.08, -0.34], [0, 1, -0.6]);
    // Low bench.
    Wood.box(-0.68, 0.42, 0.55, 0.68, 0.49, 0.92);
    for (const lx of [-0.55, 0.55]) {
      Wood.box(lx - 0.05, 0, 0.58, lx + 0.05, 0.42, 0.89, "ny");
    }
  } else {
    // Rural building-corner stockpile: brick stack, timber logs, blue tarp pallet, and metal drum.
    const Brick = local.get("brick").colorHex(0x9e573e);
    const Tarp = local.get("cloth").colorHex(0x2e5d8f);
    const Wood = local.get("bark").colorHex(0x6b503b);
    Brick.box(-0.85, 0, -0.5, -0.05, 0.62, 0.35, "ny");
    Tarp.slab(-0.88, 0.6, -0.53, -0.02, 0.72, 0.38, 0.03, false);
    for (let row = 0; row < 2; row += 1) {
      const count = 3 - row;
      for (let i = 0; i < count; i += 1) {
        const lx = 0.25 + i * 0.22 + row * 0.11;
        const ly = 0.11 + row * 0.19;
        Wood.tube(
          [
            [lx, ly, -0.55],
            [lx, ly, 0.55],
          ],
          0.1,
          6,
          true,
        );
      }
    }
    addDrumGeometry(local, -0.45, 0, 0.82, 0.28, 0.86);
  }

  B.appendTransformed(local, x, y, z, yawRad);
}

/** Build detailed procedural geometry for standalone props placed via SCENE_PROPS. */
export function buildStandalonePropBuffers(
  code: string,
  seed = 1,
): Array<{ family: MaterialFamily; buffers: RawMeshBuffers }> {
  const B = new MaterialBuckets();
  const rnd = mulberry32(seed);

  switch (code) {
    case "PROP_BLOCK": {
      buildTownhouse(B, {
        id: "prop_block",
        style: "townhouse",
        x: 0,
        z: 0,
        baseY: 0,
        hw: 3.6,
        hd: 3.2,
        occHw: 3.8,
        occHd: 3.4,
        occOffsetZ: 0,
        rot: 0,
        wallHeight: 5.4,
        stories: 2,
        seed: seed + 17,
      });
      break;
    }
    case "PROP_WALL": {
      const Stone = B.get("stone").colorHex(0x8c8478);
      const Brick = B.get("brick").colorHex(0x9b5a42);
      const Cap = B.get("roof_tile").colorHex(0xa84f34);
      Stone.box(-4.8, -0.1, -0.32, 4.8, 0.45, 0.32);
      Brick.box(-4.8, 0.45, -0.26, 4.8, 2.25, 0.26);
      Cap.slab(-4.88, 2.25, -0.34, 4.88, 2.45, 0.34, 0.05, false);
      for (const px of [-4.7, 0, 4.7]) {
        Stone.box(px - 0.34, -0.1, -0.36, px + 0.34, 2.55, 0.36);
        Stone.slab(px - 0.4, 2.55, -0.42, px + 0.4, 2.7, 0.42, 0.03, false);
      }
      break;
    }
    case "PROP_CRATE": {
      addCrateGeometry(B, 0, 0, 0, 1.8, 1.5, 1.8, 0);
      break;
    }
    case "PROP_WATCHTOWER": {
      buildWatchtower(B, {
        id: "prop_watchtower",
        style: "watchtower",
        x: 0,
        z: 0,
        baseY: 0,
        hw: 2.3,
        hd: 2.3,
        occHw: 2.5,
        occHd: 2.5,
        occOffsetZ: 0,
        rot: 0,
        wallHeight: 7.4,
        stories: 2,
        seed: seed + 29,
      });
      break;
    }
    case "PROP_BARRICADE": {
      buildBarricade(B, 0, 0, 0, 0);
      break;
    }
    case "PROP_FUEL_DEPOT": {
      const Wood = B.get("timber").colorHex(0x886441);
      Wood.box(-1.1, 0, -0.85, 1.1, 0.14, 0.85);
      addDrumGeometry(B, -0.55, 0.14, -0.3, 0.29, 0.88);
      addDrumGeometry(B, 0.15, 0.14, -0.32, 0.29, 0.88);
      addDrumGeometry(B, -0.22, 0.14, 0.34, 0.29, 0.88);
      addCrateGeometry(B, 0.58, 0.14, 0.28, 0.72, 0.64, 0.72, 0.12);
      break;
    }
    case "PROP_ROCK_OUTCROP": {
      buildFacetedRock(B, 0, 0, 0, 1.85, seed + 51);
      buildFacetedRock(B, 1.35, 0, 0.55, 1.15, seed + 63);
      buildFacetedRock(B, -1.2, 0, -0.45, 0.95, seed + 77);
      break;
    }
    case "PROP_TREE_CLUSTER": {
      buildTree(B, 0, 0, 0, "broadleaf", 1.05, seed + 81);
      buildTree(B, 2.3, 0, 1.1, "conifer", 0.92, seed + 93);
      buildTree(B, -2.0, 0, -1.2, "broadleaf", 0.82, seed + 105);
      break;
    }
    case "PROP_CIVILIAN_CAR": {
      buildParkedCivilianCar(B, 0, 0, 0, 0, seed + 113);
      break;
    }
    case "PROP_UTILITY_CLUSTER": {
      buildStreetUtilityCluster(B, 0, 0, 0, 0, seed + 127);
      break;
    }
    default: {
      addCrateGeometry(B, 0, 0, 0, 2, 2, 2, rnd() * 0.2);
      break;
    }
  }

  return B.toBatchList();
}
