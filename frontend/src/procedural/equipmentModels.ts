/** Parametric hard-surface PBR equipment generator for multi-class 3D targets and lightweight .GLB export. */

import { GeoBuilder, type RawMeshBuffers, type Vec3 } from "./geoBuilder";
import { clamp, noise2, smoothstep } from "./noise";

export type EquipmentMaterialSlot =
  | "armor_paint"
  | "armor_dark"
  | "gunmetal"
  | "rubber"
  | "glass"
  | "canvas"
  | "emissive_light";

export const EQUIPMENT_MATERIAL_SLOTS: readonly EquipmentMaterialSlot[] = [
  "armor_paint",
  "armor_dark",
  "gunmetal",
  "rubber",
  "glass",
  "canvas",
  "emissive_light",
];

export type EquipmentLiveryId = "olive_drab" | "desert_sand" | "urban_grey";

export const EQUIPMENT_LIVERIES: ReadonlyArray<{ id: EquipmentLiveryId; label: string }> = [
  { id: "olive_drab", label: "军绿涂装" },
  { id: "desert_sand", label: "沙黄涂装" },
  { id: "urban_grey", label: "战术灰绿" },
];

export type ProceduralEquipmentDef = {
  code: string;
  label: string;
  category: string;
  dimensions: { length: number; width: number; height: number };
  description: string;
};

export const PROCEDURAL_EQUIPMENT_DEFS: readonly ProceduralEquipmentDef[] = [
  {
    code: "PROC_MBT_T99",
    label: "主战坦克 (参数化)",
    category: "主战坦克",
    dimensions: { length: 7.4, width: 3.5, height: 2.4 },
    description: "楔形附加装甲炮塔、125mm 滑膛炮、侧裙板与六对负重轮履带",
  },
  {
    code: "PROC_IFV_8X8",
    label: "8×8 轮式步战车",
    category: "步兵战车",
    dimensions: { length: 7.8, width: 3.0, height: 2.7 },
    description: "V 型防雷车体、四轴八轮驱动、30mm 机炮塔与双联导弹发射箱",
  },
  {
    code: "PROC_RADAR_TRUCK",
    label: "机动相控阵雷达车",
    category: "雷达通信车",
    dimensions: { length: 8.6, width: 2.6, height: 4.2 },
    description: "6×6 装甲驾驶室、液压驻锄与升举式斜置相控阵雷达天线",
  },
  {
    code: "PROC_SAM_LAUNCHER",
    label: "防空导弹发射车",
    category: "防空装备",
    dimensions: { length: 9.2, width: 3.0, height: 3.8 },
    description: "8×8 重型发射底盘、液压回转台与四联装俯仰导弹发射筒",
  },
  {
    code: "PROC_MIL_TRUCK",
    label: "6×6 军用运输卡车",
    category: "后勤车辆",
    dimensions: { length: 7.2, width: 2.5, height: 3.1 },
    description: "高机动六驱底盘、钢肋货厢、拱形军用帆布篷与尾厢补给箱",
  },
  {
    code: "PROC_RECON_JEEP",
    label: "轻型战术侦察车",
    category: "轻型载具",
    dimensions: { length: 4.9, width: 2.2, height: 2.3 },
    description: "四驱防护乘员舱、车顶备胎架与可升降光电侦察桅杆",
  },
  {
    code: "PROC_ATTACK_HELI",
    label: "武装直升机 (直-10型)",
    category: "武装直升机",
    dimensions: { length: 14.0, width: 10.6, height: 3.9 },
    description: "菱形截面放样机身、串列装甲座舱、短翼挂架、五叶主旋翼与航行灯",
  },
  {
    code: "PROC_RECON_UAV",
    label: "察打一体无人机 (翼龙型)",
    category: "无人机",
    dimensions: { length: 9.2, width: 14.0, height: 2.7 },
    description: "流线放样机身、卫通鼓包、大展弦比后掠机翼、V 型尾翼与翼尖航行灯",
  },
  {
    code: "PROC_MISSILE_TEL",
    label: "远程导弹发射车 (TEL)",
    category: "导弹发射车",
    dimensions: { length: 12.6, width: 3.1, height: 4.3 },
    description: "10×10 重型五轴发射底盘、放样导弹发射筒与锥形整流罩、液压起竖臂",
  },
] as const;

type LiveryPalette = {
  paintHex: number;
  paintAccentHex: number;
  darkHex: number;
  metalHex: number;
  rubberHex: number;
  glassHex: number;
  canvasHex: number;
};

const LIVERY_PALETTES: Record<EquipmentLiveryId, LiveryPalette> = {
  olive_drab: {
    paintHex: 0x4b583d,
    paintAccentHex: 0x5d6c4b,
    darkHex: 0x2b3226,
    metalHex: 0x454b4e,
    rubberHex: 0x1d1f21,
    glassHex: 0x264452,
    canvasHex: 0x626646,
  },
  desert_sand: {
    paintHex: 0xb79f77,
    paintAccentHex: 0xc9b28a,
    darkHex: 0x5c4f3b,
    metalHex: 0x545049,
    rubberHex: 0x23211e,
    glassHex: 0x294857,
    canvasHex: 0x9b8967,
  },
  urban_grey: {
    paintHex: 0x5e676d,
    paintAccentHex: 0x768087,
    darkHex: 0x2e353b,
    metalHex: 0x484f55,
    rubberHex: 0x1d2023,
    glassHex: 0x23445a,
    canvasHex: 0x555d62,
  },
};

class EquipmentBuckets {
  readonly map = new Map<EquipmentMaterialSlot, GeoBuilder>();

  get(slot: EquipmentMaterialSlot): GeoBuilder {
    let b = this.map.get(slot);
    if (!b) {
      b = new GeoBuilder();
      b.setUvScale(0.75);
      this.map.set(slot, b);
    }
    return b;
  }

  /** Transform local geometry with Euler XYZ (pitch X -> yaw Y -> roll Z applied in standard order) + translation. */
  appendEuler(
    other: EquipmentBuckets,
    tx: number,
    ty: number,
    tz: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ): void {
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const cz = Math.cos(rz), sz = Math.sin(rz);

    const rot = (x: number, y: number, z: number): [number, number, number] => {
      // 1. Rotate around X
      const y1 = y * cx - z * sx;
      const z1 = y * sx + z * cx;
      // 2. Rotate around Z
      const x2 = x * cz - y1 * sz;
      const y2 = x * sz + y1 * cz;
      // 3. Rotate around Y (+yaw)
      const x3 = x2 * cy + z1 * sy;
      const z3 = -x2 * sy + z1 * cy;
      return [x3, y2, z3];
    };

    for (const [slot, src] of other.map) {
      if (!src.p.length) continue;
      const dst = this.get(slot);
      const count = src.vertices;
      for (let i = 0; i < count; i += 1) {
        const i3 = i * 3;
        const i2 = i * 2;
        const [px, py, pz] = rot(src.p[i3], src.p[i3 + 1], src.p[i3 + 2]);
        dst.p.push(tx + px, ty + py, tz + pz);
        const [nx, ny, nz] = rot(src.n[i3], src.n[i3 + 1], src.n[i3 + 2]);
        dst.n.push(nx, ny, nz);
        dst.u.push(src.u[i2], src.u[i2 + 1]);
        dst.c.push(src.c[i3], src.c[i3 + 1], src.c[i3 + 2]);
      }
    }
  }
}

export function isProceduralEquipmentCode(code: string): boolean {
  return PROCEDURAL_EQUIPMENT_DEFS.some((def) => def.code === code);
}

export function getProceduralEquipmentAssetList(): Array<{
  code: string;
  label: string;
  category: string;
  has_model: boolean;
  url: string | null;
  dimensions: { length: number; width: number; height: number };
  origin: [number, number, number];
  up_axis: string;
  yaw_offset: number;
  default_scale: number;
  thumbnail: string | null;
  is_procedural: boolean;
}> {
  return PROCEDURAL_EQUIPMENT_DEFS.map((def) => ({
    code: def.code,
    label: def.label,
    category: def.category,
    has_model: true,
    url: null,
    dimensions: { ...def.dimensions },
    origin: [0, 0, 0],
    up_axis: "y",
    yaw_offset: 0,
    default_scale: 1,
    thumbnail: null,
    is_procedural: true,
  }));
}

/** Add a lathe-turned off-road or armored wheel oriented along X axle, centered at (cx, cy, cz). */
function addWheel(
  B: EquipmentBuckets,
  pal: LiveryPalette,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
  width: number,
  isLeft: boolean,
): void {
  const local = new EquipmentBuckets();
  const Rubber = local.get("rubber").colorHex(pal.rubberHex);
  const Rim = local.get("armor_paint").colorHex(pal.paintHex, 0.94);
  const Bolt = local.get("gunmetal").colorHex(pal.metalHex, 1.05);

  const hw = width * 0.5;
  const rRim = radius * 0.57;
  // Build lathe upright along +Y (offset so mid-width = 0), then rotate +/-90 deg around Z onto X axle
  Rubber.lathe(
    [
      [rRim * 0.9, -hw + 0.02],
      [radius * 0.92, -hw + 0.015],
      [radius, -hw * 0.72],
      [radius, hw * 0.72],
      [radius * 0.92, hw - 0.015],
      [rRim * 0.9, hw - 0.02],
    ],
    14,
    0,
    0,
    0,
    3,
    0,
    true,
  );
  // Dishelled armored rim & central planetary hub extending on outer (+Y in lathe) face
  Rim.lathe(
    [
      [rRim * 0.92, hw - 0.025],
      [rRim * 0.85, hw + 0.02],
      [rRim * 0.38, hw + 0.02],
      [0.001, hw + 0.025],
    ],
    12,
    0,
    0,
    0,
    2,
    0,
    true,
  );
  Bolt.lathe(
    [
      [radius * 0.19, hw + 0.01],
      [radius * 0.16, hw + 0.075],
      [0.001, hw + 0.08],
    ],
    8,
    0,
    0,
    0,
    2,
    0,
    true,
  );

  // If left (+X side): rotate -PI/2 around Z so lathe +Y faces +X; if right (-X side): +PI/2 so +Y faces -X
  B.appendEuler(local, cx, cy, cz, 0, 0, isLeft ? -Math.PI * 0.5 : Math.PI * 0.5);
}

/** Add a sloped convex hull block along Z using Y profiles at front/rear planes. */
function addSlopedHull(
  builder: GeoBuilder,
  halfW: number,
  zRear: number,
  yRearBot: number,
  yRearTop: number,
  zNose: number,
  yNoseBot: number,
  yNoseTop: number,
  zGlacisTop: number,
): void {
  const hw = halfW;
  // Side faces (6-vertex quads split cleanly)
  for (const s of [-1, 1]) {
    const x = s * hw;
    const out: Vec3 = [s, 0, 0];
    // Lower hull side + upper deck
    builder.quad([x, yRearBot, zRear], [x, yRearTop, zRear], [x, yRearTop, zGlacisTop], [x, yNoseBot, zGlacisTop], out);
    builder.quad([x, yRearBot, zRear], [x, yNoseBot, zGlacisTop], [x, yNoseBot, zNose], [x, yNoseTop, zNose], out);
    builder.quad([x, yNoseBot, zGlacisTop], [x, yRearTop, zGlacisTop], [x, yNoseTop, zNose], [x, yNoseBot, zNose], out);
  }
  // Roof deck, glacis slope, lower nose plate, belly, rear plate
  builder.quad([-hw, yRearTop, zRear], [-hw, yRearTop, zGlacisTop], [hw, yRearTop, zGlacisTop], [hw, yRearTop, zRear], [0, 1, 0]);
  builder.quad([-hw, yRearTop, zGlacisTop], [-hw, yNoseTop, zNose], [hw, yNoseTop, zNose], [hw, yRearTop, zGlacisTop], [0, 0.85, 0.52]);
  builder.quad([-hw, yNoseTop, zNose], [-hw, yNoseBot, zNose], [hw, yNoseBot, zNose], [hw, yNoseTop, zNose], [0, -0.3, 0.95]);
  builder.quad([-hw, yRearBot, zRear], [hw, yRearBot, zRear], [hw, yNoseBot, zNose], [-hw, yNoseBot, zNose], [0, -1, 0]);
  builder.quad([hw, yRearBot, zRear], [-hw, yRearBot, zRear], [-hw, yRearTop, zRear], [hw, yRearTop, zRear], [0, 0, -1]);
}

function addDualAntennas(B: EquipmentBuckets, pal: LiveryPalette, xPos: number, yBase: number, zBase: number, height = 1.15): void {
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex, 1.05);
  Dark.lathe(
    [
      [0.055, 0],
      [0.04, 0.14],
    ],
    6,
    xPos,
    yBase,
    zBase,
    3,
  );
  Steel.tube(
    [
      [xPos, yBase + 0.12, zBase],
      [xPos - 0.04, yBase + height * 0.55, zBase - 0.08],
      [xPos - 0.12, yBase + height, zBase - 0.22],
    ],
    [0.018, 0.012, 0.008],
    5,
    true,
  );
}

function addOpticalPodHead(B: EquipmentBuckets, pal: LiveryPalette, cx: number, cy: number, cz: number, scale = 1): void {
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.15);
  const r = 0.2 * scale;
  Dark.slab(cx - r, cy, cz - r, cx + r, cy + r * 1.4, cz + r, 0.03 * scale, false);
  Glass.bevel(cx - r * 0.65, cy + r * 0.28, cz + r * 0.5, cx + r * 0.65, cy + r * 1.1, cz + r + 0.04 * scale, 0.015 * scale, "nz");
}

/** Generate an elliptical or chined cross-section ring at Z for `GeoBuilder.loft()`. */
function makeLoftRing(
  z: number,
  cy: number,
  rx: number,
  ry: number,
  segs = 10,
  topScale = 1,
  bottomScale = 1,
): Vec3[] {
  const ring: Vec3[] = [];
  for (let i = 0; i < segs; i += 1) {
    const a = (i / segs) * Math.PI * 2;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const sx = sa >= 0 ? topScale : bottomScale;
    ring.push([ca * rx * sx, cy + sa * ry, z]);
  }
  return ring;
}

/** Add twin warm headlights at +frontZ and twin crimson taillights at rearZ into `"emissive_light"`. */
function addVehicleLights(
  B: EquipmentBuckets,
  frontZ: number,
  rearZ: number,
  lightY: number,
  halfSpan: number,
  rearY = lightY,
): void {
  const Emissive = B.get("emissive_light");
  Emissive.colorHex(0xfff2cc);
  for (const sx of [-1, 1]) {
    Emissive.box(sx * halfSpan - 0.11, lightY - 0.07, frontZ - 0.02, sx * halfSpan + 0.11, lightY + 0.07, frontZ + 0.05, "nz");
  }
  Emissive.colorHex(0xe83b2e);
  for (const sx of [-1, 1]) {
    Emissive.box(sx * halfSpan - 0.1, rearY - 0.06, rearZ - 0.05, sx * halfSpan + 0.1, rearY + 0.06, rearZ + 0.02, "pz");
  }
}

function addTruckCabAndFrame(
  B: EquipmentBuckets,
  pal: LiveryPalette,
  opts: {
    width: number;
    cabLength: number;
    cabHeight: number;
    zFront: number;
    yChassisBot: number;
    yChassisTop: number;
    zRearFrame: number;
    slopedNose?: boolean;
  },
): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.15);

  const hw = opts.width * 0.5;
  const { zFront, cabLength, cabHeight, yChassisBot, yChassisTop, zRearFrame } = opts;
  const zCabBack = zFront - cabLength;

  // Longitudinal ladder frame rails & heavy steel bumper
  for (const sx of [-0.48, 0.48]) {
    Dark.box(sx - 0.1, yChassisBot, zRearFrame, sx + 0.1, yChassisTop, zFront + 0.08);
  }
  Dark.slab(-hw + 0.02, yChassisBot - 0.04, zFront - 0.05, hw - 0.02, yChassisBot + 0.34, zFront + 0.24, 0.04, false);
  // Tow shackles + headlights
  Steel.box(-0.55, yChassisBot + 0.06, zFront + 0.22, -0.42, yChassisBot + 0.22, zFront + 0.32, "nz");
  Steel.box(0.42, yChassisBot + 0.06, zFront + 0.22, 0.55, yChassisBot + 0.22, zFront + 0.32, "nz");
  Glass.box(-hw + 0.14, yChassisBot + 0.1, zFront + 0.22, -hw + 0.36, yChassisBot + 0.24, zFront + 0.26, "nz");
  Glass.box(hw - 0.36, yChassisBot + 0.1, zFront + 0.22, hw - 0.14, yChassisBot + 0.24, zFront + 0.26, "nz");

  // Main cab body
  const yCabTop = yChassisTop + cabHeight;
  const cabTopZ = opts.slopedNose ? zFront - 0.42 : zFront - 0.18;
  Paint.box(-hw + 0.04, yChassisTop, zCabBack, hw - 0.04, yChassisTop + cabHeight * 0.48, zFront);
  // Angled upper cab windshield face
  for (const sx of [-1, 1]) {
    const x = sx * (hw - 0.04);
    const ym = yChassisTop + cabHeight * 0.48;
    Paint.quad(
      [x, ym, zCabBack],
      [x, yCabTop, zCabBack],
      [x, yCabTop, cabTopZ],
      [x, ym, zFront],
      [sx, 0, 0],
    );
  }
  Paint.quad(
    [-hw + 0.04, yCabTop, zCabBack],
    [-hw + 0.04, yCabTop, cabTopZ],
    [hw - 0.04, yCabTop, cabTopZ],
    [hw - 0.04, yCabTop, zCabBack],
    [0, 1, 0],
  );
  Paint.quad(
    [-hw + 0.04, yChassisTop + cabHeight * 0.48, zFront],
    [-hw + 0.04, yCabTop, cabTopZ],
    [hw - 0.04, yCabTop, cabTopZ],
    [hw - 0.04, yChassisTop + cabHeight * 0.48, zFront],
    [0, 0.25, 0.96],
  );
  Paint.quad(
    [hw - 0.04, yChassisTop + cabHeight * 0.48, zCabBack],
    [-hw + 0.04, yChassisTop + cabHeight * 0.48, zCabBack],
    [-hw + 0.04, yCabTop, zCabBack],
    [hw - 0.04, yCabTop, zCabBack],
    [0, 0, -1],
  );

  // Split armored windshield glass
  const wSlope = new EquipmentBuckets();
  const GlassLocal = wSlope.get("glass").colorHex(pal.glassHex, 1.1);
  const wSpan = hw * 0.72;
  GlassLocal.box(-wSpan, -0.25, -0.02, -0.05, 0.25, 0.04);
  GlassLocal.box(0.05, -0.25, -0.02, wSpan, 0.25, 0.04);
  const windTilt = Math.atan2(zFront - cabTopZ, cabHeight * 0.52);
  B.appendEuler(wSlope, 0, yChassisTop + cabHeight * 0.74, (zFront + cabTopZ) * 0.5 + 0.02, -windTilt, 0, 0);

  // Front radiator grille + roof hatch
  Dark.box(-hw * 0.62, yChassisTop + 0.14, zFront - 0.02, hw * 0.62, yChassisTop + cabHeight * 0.4, zFront + 0.05, "nz");
  Accent.slab(-0.42, yCabTop - 0.02, zCabBack + 0.35, 0.42, yCabTop + 0.09, cabTopZ - 0.2, 0.025, true);
  for (const sx of [-hw + 0.02, hw - 0.08]) {
    Glass.box(sx, yChassisTop + cabHeight * 0.52, zCabBack + 0.22, sx + 0.06, yCabTop - 0.14, cabTopZ - 0.18);
    // Side fuel tank slung under frame
    Dark.box(sx < 0 ? -hw + 0.08 : hw - 0.48, yChassisBot - 0.02, zCabBack - 1.15, sx < 0 ? -hw + 0.48 : hw - 0.08, yChassisTop + 0.08, zCabBack - 0.2);
  }
}

/** 1. Main Battle Tank (PROC_MBT_T99) — 7.4 x 3.5 x 2.4 m */
function buildMbtT99(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);
  const Rubber = B.get("rubber").colorHex(pal.rubberHex);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.2);

  // Track runs & 6 pairs of beveled road wheels + front idler + rear drive sprocket
  for (const sx of [-1, 1]) {
    const tx = sx * 1.44;
    const isLeft = sx > 0;
    for (let w = 0; w < 6; w += 1) {
      const wz = -2.35 + w * 0.94;
      addWheel(B, pal, tx, 0.42, wz, 0.37, 0.46, isLeft);
    }
    addWheel(B, pal, tx, 0.62, -3.12, 0.31, 0.44, isLeft); // rear sprocket
    addWheel(B, pal, tx, 0.65, 3.16, 0.3, 0.44, isLeft); // front idler

    // Continuous rubberized track loop + armored upper side skirt with ERA bricks
    Rubber.box(tx - 0.26, 0.02, -2.65, tx + 0.26, 0.14, 2.7);
    Rubber.box(tx - 0.26, 0.8, -3.22, tx + 0.26, 0.94, 3.24);
    Rubber.beam([tx, 0.08, 2.66], [tx, 0.82, 3.22], 0.5, 0.14);
    Rubber.beam([tx, 0.08, -2.62], [tx, 0.8, -3.18], 0.5, 0.14);

    // Armored ballistic side skirt + 7 ERA tiles
    Paint.slab(tx + sx * 0.18 - 0.12, 0.48, -3.28, tx + sx * 0.18 + 0.12, 1.12, 3.28, 0.02, false);
    for (let e = 0; e < 7; e += 1) {
      const ez = -2.75 + e * 0.86;
      Accent.bevel(
        tx + sx * 0.27 - 0.06,
        0.58,
        ez - 0.36,
        tx + sx * 0.27 + 0.06,
        1.04,
        ez + 0.36,
        0.02,
      );
    }
  }

  // Main sloped chassis hull
  addSlopedHull(B.get("armor_paint").colorHex(pal.paintHex), 1.16, -3.4, 0.32, 1.24, 3.35, 0.48, 0.92, 2.15);
  // Heavy glacis ERA array
  for (let gx = -0.82; gx <= 0.82 + 1e-4; gx += 0.41) {
    Accent.slab(gx - 0.18, 0.95, 2.15, gx + 0.18, 1.12, 2.88, 0.02, true);
  }
  // Engine deck grille louvers & dual rear external fuel drums
  for (let lz = -3.15; lz <= -1.7; lz += 0.26) {
    Dark.box(-0.92, 1.22, lz, 0.92, 1.29, lz + 0.14, "ny");
  }
  for (const sx of [-0.62, 0.62]) {
    const drumLocal = new EquipmentBuckets();
    drumLocal.get("armor_paint").colorHex(pal.paintHex, 0.92).lathe(
      [
        [0.24, -0.52],
        [0.26, -0.45],
        [0.26, 0.45],
        [0.24, 0.52],
      ],
      10,
      0,
      0,
      0,
      3,
    );
    B.appendEuler(drumLocal, sx, 1.18, -3.55, 0, 0, Math.PI * 0.5);
  }

  // Wedge Turret Assembly
  const T = new EquipmentBuckets();
  const TP = T.get("armor_paint").colorHex(pal.paintAccentHex);
  const TD = T.get("armor_dark").colorHex(pal.darkHex);
  const TSteel = T.get("gunmetal").colorHex(pal.metalHex);
  const TGlass = T.get("glass").colorHex(pal.glassHex, 1.25);

  // Turret ring & main bustle
  TD.lathe(
    [
      [1.18, -0.04],
      [1.15, 0.09],
    ],
    14,
    0,
    0,
    0,
    3,
  );
  TP.slab(-1.12, 0.06, -1.75, 1.12, 0.72, 0.65, 0.08, false);
  // Rear stowage bustle rack
  TD.box(-1.02, 0.14, -2.18, 1.02, 0.62, -1.75);
  // Iconic dual wedge ERA cheek blocks on front of turret
  for (const sx of [-1, 1]) {
    const wedge = new EquipmentBuckets();
    const WP = wedge.get("armor_paint").colorHex(pal.paintHex);
    WP.slab(-0.48, 0.06, -0.05, 0.48, 0.66, 0.95, 0.05, false);
    T.appendEuler(wedge, sx * 0.68, 0.04, 0.72, 0.04, sx * 0.34, 0);
  }

  // Mantlet + 125mm Main Gun with Thermal Sleeve & Bore Evacuator (tilted slightly up 2.5 deg)
  const Gun = new EquipmentBuckets();
  const GS = Gun.get("gunmetal").colorHex(pal.metalHex, 1.04);
  const GP = Gun.get("armor_paint").colorHex(pal.paintHex, 0.96);
  GP.slab(-0.22, -0.18, 0, 0.22, 0.18, 0.55, 0.03, false);
  // Swept barrel along +Z built by rotating vertical lathe +90 deg around X
  const Barrel = new EquipmentBuckets();
  Barrel.get("armor_paint").colorHex(pal.paintHex, 0.96).lathe(
    [
      [0.105, 0.4],
      [0.105, 1.7],
      [0.138, 1.78],
      [0.138, 2.38],
      [0.095, 2.45],
      [0.088, 3.85],
    ],
    12,
    0,
    0,
    0,
    3,
  );
  Barrel.get("gunmetal").colorHex(pal.metalHex).lathe(
    [
      [0.088, 3.85],
      [0.112, 3.9],
      [0.112, 4.38],
      [0.085, 4.42],
    ],
    12,
    0,
    0,
    0,
    3,
  );
  Gun.appendEuler(Barrel, 0, 0, 0, Math.PI * 0.5, 0, 0);
  T.appendEuler(Gun, 0, 0.36, 1.05, -0.04, 0, 0);

  // Commander cupola, remote MG mount, gunner panoramic EO sight & dual 4-tube smoke pods
  TD.lathe(
    [
      [0.38, 0],
      [0.36, 0.2],
    ],
    10,
    -0.52,
    0.7,
    -0.3,
    3,
  );
  TGlass.box(-0.62, 0.78, -0.06, -0.42, 0.88, 0.08);
  TSteel.beam([-0.46, 0.92, -0.2], [-0.46, 1.06, 0.55], 0.07, 0.07);
  addOpticalPodHead(T, pal, 0.58, 0.7, 0.28, 1.15);
  addOpticalPodHead(T, pal, -0.45, 0.7, 0.55, 0.85);
  for (const sx of [-1, 1]) {
    const pod = new EquipmentBuckets();
    pod.get("gunmetal").colorHex(pal.metalHex).box(-0.14, -0.1, -0.1, 0.14, 0.1, 0.28);
    T.appendEuler(pod, sx * 1.16, 0.42, 0.35, -0.38, sx * 0.25, 0);
  }
  addDualAntennas(T, pal, -0.95, 0.72, -1.45, 1.05);
  addDualAntennas(T, pal, 0.95, 0.72, -1.45, 0.95);

  B.appendEuler(T, 0, 1.24, 0.12, 0, 0.1, 0);
  addVehicleLights(B, 3.35, -3.4, 0.96, 0.88, 0.86);
}

/** 2. 8x8 Wheeled Infantry Fighting Vehicle (PROC_IFV_8X8) — 7.8 x 3.0 x 2.7 m */
function buildIfv8x8(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.2);

  // 4 axles × 2 wheels
  const axleZ = [-2.55, -0.88, 0.85, 2.52];
  for (const z of axleZ) {
    addWheel(B, pal, 1.24, 0.56, z, 0.54, 0.42, true);
    addWheel(B, pal, -1.24, 0.56, z, 0.54, 0.42, false);
  }

  // Lower V-hull belly & upper sloped armor hull with wheel-well sponsons
  addSlopedHull(Paint, 1.38, -3.72, 0.54, 1.66, 3.85, 0.78, 1.22, 2.25);
  // Sloped upper side cheek plates + sponson stowage boxes + driver vision blocks
  for (const sx of [-1, 1]) {
    Accent.slab(sx * 1.18 - 0.16, 1.15, -3.45, sx * 1.18 + 0.16, 1.54, 1.85, 0.03, false);
    Dark.box(sx * 1.38 - 0.03, 1.28, -2.8, sx * 1.38 + 0.03, 1.44, -0.6);
  }
  Glass.bevel(-0.78, 1.32, 2.52, -0.44, 1.48, 2.75, 0.02);
  Glass.bevel(-0.34, 1.32, 2.52, -0.02, 1.48, 2.75, 0.02);
  // Rear hydraulic ramp + dual waterjet shrouds
  Dark.slab(-0.92, 0.65, -3.82, 0.92, 1.56, -3.7, 0.03, false);

  // 30mm Autocannon Turret + Twin ATGM Side Pods
  const T = new EquipmentBuckets();
  const TP = T.get("armor_paint").colorHex(pal.paintAccentHex);
  const TS = T.get("gunmetal").colorHex(pal.metalHex, 1.05);
  TP.slab(-0.82, 0, -0.95, 0.82, 0.58, 0.65, 0.07, false);
  // Sloped front turret nose
  TP.quad([-0.82, 0, 0.65], [0.82, 0, 0.65], [0.58, 0.58, 0.95], [-0.58, 0.58, 0.95], [0, 0.4, 0.9]);
  // 30mm barrel
  const Gun = new EquipmentBuckets();
  Gun.get("gunmetal").colorHex(pal.metalHex, 1.05).lathe(
    [
      [0.065, 0],
      [0.052, 0.9],
      [0.038, 1.0],
      [0.036, 2.35],
      [0.055, 2.45],
    ],
    10,
    0,
    0,
    0,
    3,
  );
  T.appendEuler(Gun, 0, 0.34, 0.85, Math.PI * 0.5 - 0.06, 0, 0);
  // Side ATGM dual missile box launcher
  const Pod = new EquipmentBuckets();
  Pod.get("armor_paint").colorHex(pal.paintHex).box(-0.22, -0.14, -0.68, 0.22, 0.14, 0.72);
  Pod.get("armor_dark").colorHex(pal.darkHex).box(-0.23, -0.15, 0.68, 0.23, 0.15, 0.76);
  T.appendEuler(Pod, 1.08, 0.36, 0.05, -0.16, 0, 0);
  // Coaxial roof EO sight & dual antennas
  addOpticalPodHead(T, pal, -0.38, 0.58, 0.15, 1.1);
  TS.lathe([[0.3, 0], [0.28, 0.14]], 8, 0.34, 0.58, -0.25, 3);
  addDualAntennas(T, pal, -0.68, 0.58, -0.78, 1.1);
  addDualAntennas(T, pal, 0.68, 0.58, -0.78, 1.1);

  B.appendEuler(T, 0, 1.66, 0.2, 0, -0.08, 0);
  addVehicleLights(B, 3.85, -3.82, 1.02, 0.98, 1.12);
}

/** 3. Mobile Phased-Array Radar Truck (PROC_RADAR_TRUCK) — 8.6 x 2.6 x 4.2 m */
function buildRadarTruck(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);

  // 6x6 Wheels
  for (const z of [-3.05, -1.55, 2.75]) {
    addWheel(B, pal, 1.08, 0.54, z, 0.54, 0.38, true);
    addWheel(B, pal, -1.08, 0.54, z, 0.54, 0.38, false);
  }
  addTruckCabAndFrame(B, pal, {
    width: 2.48,
    cabLength: 2.35,
    cabHeight: 1.72,
    zFront: 4.05,
    yChassisBot: 0.74,
    yChassisTop: 1.06,
    zRearFrame: -4.1,
    slopedNose: true,
  });

  // Rear armored electronics shelter + air-conditioner pack + grounded hydraulic stabilizer outriggers
  Paint.slab(-1.22, 1.06, -4.05, 1.22, 2.62, 1.05, 0.04, false);
  Dark.box(-0.92, 1.16, 1.05, 0.92, 2.38, 1.38); // generator / cooling pack between cab & shelter
  for (const [ox, oz] of [
    [-1.28, -3.7],
    [1.28, -3.7],
    [-1.28, 0.7],
    [1.28, 0.7],
  ]) {
    Steel.beam([ox * 0.85, 0.9, oz], [ox, 0.04, oz], 0.14, 0.14);
    Dark.slab(ox - 0.18, 0.0, oz - 0.18, ox + 0.18, 0.07, oz + 0.18, 0.015, false);
  }

  // Elevated mast + Phased-Array Radar Antenna Panel (~24 deg tilt, rotated slightly for dynamic silhouette)
  const ArrayRig = new EquipmentBuckets();
  const APaint = ArrayRig.get("armor_paint").colorHex(pal.paintAccentHex);
  const ADark = ArrayRig.get("armor_dark").colorHex(pal.darkHex);
  const ASteel = ArrayRig.get("gunmetal").colorHex(pal.metalHex, 1.05);

  ASteel.lathe([[0.65, 0], [0.58, 0.25], [0.22, 0.3], [0.22, 0.95]], 10, 0, 0, 0, 3);
  const Panel = new EquipmentBuckets();
  const PP = Panel.get("armor_paint").colorHex(pal.paintAccentHex, 1.05);
  const PD = Panel.get("armor_dark").colorHex(pal.darkHex);
  const PS = Panel.get("gunmetal").colorHex(pal.metalHex);
  const PE = Panel.get("emissive_light").colorHex(0x38d8ff);
  PP.slab(-1.22, -0.78, -0.14, 1.22, 0.78, 0.14, 0.04, false);
  // Active radar face ribs & IFF bar above + cyan AESA edge indicator bars
  PD.box(-1.12, -0.68, 0.12, 1.12, 0.68, 0.19, "nz");
  for (let gy = -0.45; gy <= 0.45 + 1e-4; gy += 0.225) {
    PS.box(-1.14, gy - 0.025, 0.18, 1.14, gy + 0.025, 0.22, "nz");
  }
  PE.box(-1.14, -0.7, 0.18, -1.07, 0.7, 0.23, "nz");
  PE.box(1.07, -0.7, 0.18, 1.14, 0.7, 0.23, "nz");
  PE.box(-0.72, 0.91, 0.1, 0.72, 0.96, 0.14, "nz");
  PP.box(-0.85, 0.82, -0.06, 0.85, 1.02, 0.12);
  // Rear heat sink fins
  for (let fx = -0.8; fx <= 0.8 + 1e-4; fx += 0.4) {
    PS.box(fx - 0.08, -0.55, -0.34, fx + 0.08, 0.55, -0.14);
  }
  ArrayRig.appendEuler(Panel, 0, 1.05, 0, -0.38, 0, 0);
  B.appendEuler(ArrayRig, 0, 2.62, -1.65, 0, 0.28, 0);
  Accent.slab(-0.4, 2.62, 0.2, 0.4, 2.75, 0.85, 0.02, true);
  addVehicleLights(B, 4.28, -4.1, 0.92, 0.96, 0.94);
}

/** 4. Heavy 8x8 SAM TEL Launcher (PROC_SAM_LAUNCHER) — 9.2 x 3.0 x 3.8 m */
function buildSamLauncher(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);

  const zAxles = [-3.4, -1.75, 1.15, 2.85];
  for (const z of zAxles) {
    addWheel(B, pal, 1.25, 0.62, z, 0.62, 0.44, true);
    addWheel(B, pal, -1.25, 0.62, z, 0.62, 0.44, false);
  }

  addTruckCabAndFrame(B, pal, {
    width: 2.82,
    cabLength: 2.3,
    cabHeight: 1.56,
    zFront: 4.35,
    yChassisBot: 0.84,
    yChassisTop: 1.22,
    zRearFrame: -4.45,
    slopedNose: true,
  });

  // Heavy equipment bay + stabilizer jacks + turntable
  Accent.slab(-1.35, 1.22, -4.35, 1.35, 1.65, 1.8, 0.04, false);
  Dark.box(-1.2, 1.65, 0.6, 1.2, 2.45, 1.85);
  for (const [ox, oz] of [
    [-1.42, -4.1],
    [1.42, -4.1],
    [-1.42, 0.2],
    [1.42, 0.2],
  ]) {
    Steel.beam([ox * 0.85, 1.05, oz], [ox, 0.04, oz], 0.16, 0.16);
    Dark.slab(ox - 0.2, 0, oz - 0.2, ox + 0.2, 0.08, oz + 0.2, 0.02, false);
  }

  // Elevated 4-cell Quad Missile Canister Cluster tilted up ~34 deg
  const PodBase = new EquipmentBuckets();
  PodBase.get("armor_dark").colorHex(pal.darkHex).lathe([[1.08, 0], [1.02, 0.24]], 12, 0, 0, 0, 3);
  const Rack = new EquipmentBuckets();
  const RP = Rack.get("armor_paint").colorHex(pal.paintHex);
  const RD = Rack.get("armor_dark").colorHex(pal.darkHex);
  const RS = Rack.get("gunmetal").colorHex(pal.metalHex, 1.05);

  RP.box(-0.92, -0.14, -1.65, 0.92, 0.14, 1.45);
  const offsets: Array<[number, number]> = [
    [-0.68, 0.34],
    [0.68, 0.34],
    [-0.24, 0.86],
    [0.24, 0.86],
  ];
  for (const [cx, cy] of offsets) {
    const Tube = new EquipmentBuckets();
    Tube.get("armor_paint").colorHex(pal.paintAccentHex).lathe(
      [
        [0.24, -2.05],
        [0.26, -1.9],
        [0.26, 2.05],
        [0.29, 2.1],
        [0.29, 2.28],
        [0.22, 2.34],
      ],
      12,
      0,
      0,
      0,
      3,
    );
    // Reinforcement bands
    for (const bz of [-1.2, 0.0, 1.2]) {
      Tube.get("armor_dark").colorHex(pal.darkHex).lathe([[0.285, bz - 0.08], [0.285, bz + 0.08]], 12, 0, 0, 0, 3);
    }
    Rack.appendEuler(Tube, cx, cy, 0.25, Math.PI * 0.5, 0, 0);
  }

  PodBase.appendEuler(Rack, 0, 0.72, -0.25, -0.58, 0, 0);
  // Hydraulic lifting rams
  RS.beam([-0.55, 0.22, -0.8], [-0.55, 1.15, 0.15], 0.12, 0.12);
  RS.beam([0.55, 0.22, -0.8], [0.55, 1.15, 0.15], 0.12, 0.12);
  B.appendEuler(PodBase, 0, 1.65, -2.2, 0, 0.18, 0);
  addOpticalPodHead(B, pal, 0.85, 2.45, 1.4, 1.1);
  B.get("emissive_light").colorHex(0x38d8ff).box(0.81, 2.77, 1.36, 0.89, 2.83, 1.44);
  addVehicleLights(B, 4.58, -4.45, 1.02, 1.12, 1.06);
}

/** 5. 6x6 Military Cargo Truck (PROC_MIL_TRUCK) — 7.2 x 2.5 x 3.1 m */
function buildMilitaryTruck(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Canvas = B.get("canvas").colorHex(pal.canvasHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);

  for (const z of [-2.45, -1.05, 2.25]) {
    addWheel(B, pal, 1.04, 0.52, z, 0.52, 0.36, true);
    addWheel(B, pal, -1.04, 0.52, z, 0.52, 0.36, false);
  }
  addTruckCabAndFrame(B, pal, {
    width: 2.38,
    cabLength: 2.15,
    cabHeight: 1.54,
    zFront: 3.4,
    yChassisBot: 0.72,
    yChassisTop: 1.04,
    zRearFrame: -3.45,
    slopedNose: false,
  });

  // Cargo flatbed floor + drop sides + tailgate
  Dark.slab(-1.2, 1.04, -3.42, 1.2, 1.18, 1.0, 0.02, false);
  Paint.box(-1.22, 1.18, -3.42, -1.12, 1.85, 1.0);
  Paint.box(1.12, 1.18, -3.42, 1.22, 1.85, 1.0);
  Paint.box(-1.14, 1.18, 0.9, 1.14, 2.02, 1.0);
  Paint.box(-1.14, 1.18, -3.42, 1.14, 1.8, -3.32);

  // Arched military canvas tarp canopy (open rear flap revealing interior supplies!)
  const wTop = 1.24;
  const z0 = -3.4;
  const z1 = 0.98;
  const ySide = 1.82;
  const yShoulder = 2.68;
  const yPeak = 3.04;
  for (const s of [-1, 1]) {
    const x = s * wTop;
    Canvas.quad([x, ySide, z0], [x, yShoulder, z0], [x, yShoulder, z1], [x, ySide, z1], [s, 0, 0]);
    Canvas.quad([x, yShoulder, z0], [s * 0.65, yPeak, z0], [s * 0.65, yPeak, z1], [x, yShoulder, z1], [s * 0.45, 0.88, 0]);
  }
  Canvas.quad([-0.65, yPeak, z0], [-0.65, yPeak, z1], [0.65, yPeak, z1], [0.65, yPeak, z0], [0, 1, 0]);
  // Front canopy bulkhead
  Canvas.quad([-wTop, ySide, z1], [wTop, ySide, z1], [wTop, yShoulder, z1], [-wTop, yShoulder, z1], [0, 0, 1]);
  Canvas.quad([-wTop, yShoulder, z1], [wTop, yShoulder, z1], [0.65, yPeak, z1], [-0.65, yPeak, z1], [0, 0, 1]);
  // Canopy structural hoop ribs
  for (let rz = -3.1; rz <= 0.8; rz += 0.95) {
    Steel.box(-wTop - 0.02, ySide, rz - 0.03, wTop + 0.02, yShoulder + 0.03, rz + 0.03);
  }
  // Supply crates stowed inside open rear bed
  Dark.box(-0.75, 1.18, -3.1, -0.08, 1.74, -2.25);
  Paint.box(0.08, 1.18, -3.0, 0.72, 1.68, -2.15);
  addVehicleLights(B, 3.63, -3.45, 0.9, 0.94, 0.96);
}

/** 6. Light Tactical Recon Jeep (PROC_RECON_JEEP) — 4.9 x 2.2 x 2.3 m */
function buildReconJeep(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.2);

  for (const z of [-1.42, 1.48]) {
    addWheel(B, pal, 0.94, 0.42, z, 0.42, 0.3, true);
    addWheel(B, pal, -0.94, 0.42, z, 0.42, 0.3, false);
  }

  // Chassis & front bumper winch + wheel arches
  Dark.slab(-0.98, 0.44, -2.25, 0.98, 0.62, 2.38, 0.03, false);
  Dark.slab(-1.02, 0.48, 2.2, 1.02, 0.72, 2.46, 0.03, false);
  Steel.box(-0.32, 0.56, 2.32, 0.32, 0.74, 2.52);

  // Sloped armored hood + cabin
  addSlopedHull(Paint, 0.96, -2.2, 0.56, 1.12, 2.22, 0.62, 1.02, 1.15);
  Accent.slab(-0.92, 1.1, -1.55, 0.92, 1.72, 0.78, 0.06, false);
  // Sloped windshield + side windows
  const Win = new EquipmentBuckets();
  Win.get("glass").colorHex(pal.glassHex, 1.15).box(-0.78, -0.22, -0.02, 0.78, 0.22, 0.03);
  B.appendEuler(Win, 0, 1.44, 0.96, -0.45, 0, 0);
  for (const sx of [-1, 1]) {
    Glass.box(sx * 0.92 - 0.03, 1.24, -1.25, sx * 0.92 + 0.03, 1.6, 0.56);
    Dark.slab(sx * 1.02 - 0.14, 0.78, 1.02, sx * 1.02 + 0.14, 0.96, 1.94, 0.02, true);
    Dark.slab(sx * 1.02 - 0.14, 0.78, -1.88, sx * 1.02 + 0.14, 0.96, -0.96, 0.02, true);
  }

  // Rear-mounted spare tire
  addWheel(B, pal, 0, 0.98, -2.32, 0.36, 0.24, true);
  // Roof cargo rack + telescoping EO/IR surveillance mast + dual antennas
  Dark.box(-0.82, 1.72, -1.35, 0.82, 1.82, 0.45);
  Steel.lathe([[0.09, 0], [0.06, 0.52]], 8, 0, 1.75, -0.35, 3);
  addOpticalPodHead(B, pal, 0, 2.25, -0.35, 1.15);
  B.get("emissive_light").colorHex(0x38d8ff).box(-0.04, 2.58, -0.39, 0.04, 2.64, -0.31);
  addDualAntennas(B, pal, -0.82, 1.72, -1.35, 0.95);
  addVehicleLights(B, 2.42, -2.26, 0.78, 0.72, 0.82);
}

/** 7. Attack Helicopter Z-10 Style (PROC_ATTACK_HELI) — 14.0 x 10.6 x 3.9 m */
function buildAttackHeli(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex, 1.05);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.2);
  const Emissive = B.get("emissive_light");

  // Chined gunship fuselage lofted along Z (z = -6.8..+6.4)
  const makeChine = (z: number, cy: number, rx: number, ry: number): Vec3[] => [
    [0, cy + ry * 0.92, z],
    [-rx * 0.65, cy + ry * 0.78, z],
    [-rx, cy, z],
    [-rx * 0.68, cy - ry * 0.92, z],
    [0, cy - ry, z],
    [rx * 0.68, cy - ry * 0.92, z],
    [rx, cy, z],
    [rx * 0.65, cy + ry * 0.78, z],
  ];
  Paint.loft(
    [
      makeChine(-6.8, 2.08, 0.07, 0.24),
      makeChine(-4.2, 1.85, 0.16, 0.34),
      makeChine(-1.8, 1.68, 0.42, 0.56),
      makeChine(0.8, 1.62, 0.64, 0.78),
      makeChine(2.8, 1.48, 0.58, 0.66),
      makeChine(4.9, 1.24, 0.42, 0.48),
      makeChine(6.25, 1.15, 0.12, 0.16),
    ],
    3,
    true,
  );

  // Dorsal engine nacelles + twin exhaust cowlings + vertical fin & tailplane
  Accent.loft(
    [
      makeLoftRing(-1.4, 2.38, 0.44, 0.26, 8),
      makeLoftRing(0.2, 2.48, 0.56, 0.32, 8),
      makeLoftRing(1.8, 2.42, 0.52, 0.28, 8),
    ],
    3,
    true,
  );
  for (const sx of [-1, 1]) {
    Steel.lathe([[0.18, 0], [0.15, 0.52]], 8, sx * 0.42, 2.36, -1.65, 3);
  }
  Paint.quad([-0.06, 1.9, -6.95], [0.06, 1.9, -6.95], [0.04, 3.35, -6.2], [-0.04, 3.35, -6.2], [0, 0.5, -0.85]);
  Paint.slab(-0.1, 1.95, -6.85, 0.1, 3.35, -5.85, 0.03, false);
  Paint.slab(-1.25, 1.92, -6.45, 1.25, 2.02, -5.8, 0.02, false);

  // Stepped tandem cockpit canopy
  Glass.loft(
    [
      makeLoftRing(1.6, 2.26, 0.34, 0.28, 8),
      makeLoftRing(2.9, 2.18, 0.42, 0.34, 8),
      makeLoftRing(4.2, 1.88, 0.36, 0.28, 8),
      makeLoftRing(5.1, 1.56, 0.24, 0.18, 8),
    ],
    3,
    true,
  );

  // Chin EO turret & 23mm chain gun
  Steel.lathe([[0.22, 0], [0.18, 0.3]], 8, 0, 0.85, 5.45, 3);
  Glass.box(-0.14, 0.9, 5.56, 0.14, 1.08, 5.72, "nz");
  Steel.tube([[0, 0.86, 4.4], [0, 0.78, 6.25]], 0.042, 6, true);

  // Stub weapon wings + 4-tube ATGM launchers & rocket pods
  for (const sx of [-1, 1]) {
    const inner = sx * 0.55;
    const outer = sx * 2.18;
    const minX = Math.min(inner, outer);
    const maxX = Math.max(inner, outer);
    Paint.slab(minX, 1.38, 0.15, maxX, 1.52, 1.25, 0.03, false);
    Dark.lathe([[0.18, -0.75], [0.18, 0.75]], 8, sx * 1.45, 1.15, 0.68, 3);
    const pod = new EquipmentBuckets();
    pod.get("gunmetal").colorHex(pal.metalHex).tube([[0, -0.75, 0], [0, 0.75, 0]], 0.18, 8, true);
    pod.get("armor_dark").colorHex(pal.darkHex).box(-0.19, -0.68, -0.19, 0.19, 0.68, 0.19);
    B.appendEuler(pod, sx * 1.98, 1.16, 0.65, Math.PI * 0.5, 0, 0);
    // Wingtip red (port = +X left looking forward? local +Z fwd => port left is +X, stbd right is -X)
    Emissive.colorHex(sx > 0 ? 0xff3838 : 0x38ff6c);
    Emissive.box(sx * 2.2 - 0.05, 1.42, 0.62, sx * 2.2 + 0.05, 1.52, 0.76);
  }

  // Tricycle landing gear struts & wheels resting at local y = 0
  for (const sx of [-1, 1]) {
    Steel.beam([sx * 0.52, 1.12, 2.25], [sx * 0.96, 0.28, 2.25], 0.08, 0.08);
    addWheel(B, pal, sx * 1.04, 0.28, 2.25, 0.28, 0.2, sx > 0);
  }
  Steel.beam([0, 1.4, -5.65], [0, 0.18, -5.85], 0.06, 0.06);
  addWheel(B, pal, 0, 0.18, -5.85, 0.18, 0.14, true);

  // Main 5-blade rotor + hub at y ~ 3.55 + tail rotor + white tail strobe
  Steel.lathe([[0.22, 0], [0.22, 0.58], [0.34, 0.68], [0.16, 0.92]], 10, 0, 2.75, 0.55, 3);
  for (let b = 0; b < 5; b += 1) {
    const yaw = 0.22 + (b / 5) * Math.PI * 2;
    const Blade = new EquipmentBuckets();
    Blade.get("armor_dark").colorHex(pal.darkHex).box(-0.14, -0.025, 0.22, 0.14, 0.025, 5.15);
    Blade.get("armor_paint").colorHex(0xd4a438).box(-0.14, -0.028, 4.88, 0.14, 0.028, 5.2);
    B.appendEuler(Blade, 0, 3.42, 0.55, 0, yaw, 0);
  }
  for (let b = 0; b < 4; b += 1) {
    const pitch = 0.35 + (b / 4) * Math.PI * 2;
    const TBlade = new EquipmentBuckets();
    TBlade.get("armor_dark").colorHex(pal.darkHex).box(-0.02, -0.06, 0.1, 0.02, 0.06, 0.95);
    B.appendEuler(TBlade, 0.16, 2.95, -6.28, pitch, 0, 0);
  }
  Emissive.colorHex(0xfff2cc).box(-0.04, 3.36, -6.58, 0.04, 3.46, -6.48);
}

/** 8. Armed Reconnaissance UAV Wing-Loong Style (PROC_RECON_UAV) — 9.2 x 14.0 x 2.7 m */
function buildReconUav(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex, 1.05);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.2);
  const Emissive = B.get("emissive_light");

  // Streamlined UAV fuselage + dorsal satcom radome lofted along Z (z = -4.5..+4.5)
  Paint.loft(
    [
      makeLoftRing(-4.45, 1.38, 0.04, 0.04, 10),
      makeLoftRing(-3.0, 1.32, 0.22, 0.22, 10),
      makeLoftRing(-1.2, 1.3, 0.34, 0.32, 10),
      makeLoftRing(0.8, 1.34, 0.42, 0.38, 10),
      makeLoftRing(2.4, 1.56, 0.44, 0.56, 10, 0.9, 1.1),
      makeLoftRing(3.55, 1.48, 0.36, 0.46, 10),
      makeLoftRing(4.25, 1.24, 0.2, 0.24, 10),
      makeLoftRing(4.55, 1.15, 0.03, 0.04, 10),
    ],
    3,
    false,
  );
  Accent.loft(
    [
      makeLoftRing(1.3, 1.72, 0.22, 0.14, 8),
      makeLoftRing(2.35, 1.98, 0.36, 0.24, 8),
      makeLoftRing(3.35, 1.76, 0.24, 0.16, 8),
    ],
    3,
    false,
  );

  // High-aspect-ratio tapered main wings lofted along +/-X (total span ~ 13.8 m)
  const makeWingRib = (x: number, zLe: number, chord: number, y: number, thick: number): Vec3[] => [
    [x, y, zLe],
    [x, y + thick, zLe - chord * 0.28],
    [x, y + thick * 0.45, zLe - chord * 0.72],
    [x, y - thick * 0.2, zLe - chord],
    [x, y - thick * 0.45, zLe - chord * 0.55],
    [x, y - thick * 0.5, zLe - chord * 0.18],
  ];
  for (const sx of [-1, 1]) {
    Paint.loft(
      [
        makeWingRib(sx * 0.32, 0.78, 1.35, 1.36, 0.1),
        makeWingRib(sx * 3.6, 0.45, 0.95, 1.44, 0.075),
        makeWingRib(sx * 6.85, 0.08, 0.48, 1.54, 0.045),
      ],
      3,
      true,
    );
    // Upturned winglet + wingtip nav light (port red / starboard green)
    Accent.quad(
      [sx * 6.82, 1.54, 0.08],
      [sx * 6.82, 1.54, -0.4],
      [sx * 7.0, 1.88, -0.48],
      [sx * 7.0, 1.88, -0.08],
      [sx, 0.3, 0],
    );
    Emissive.colorHex(sx > 0 ? 0xff3838 : 0x38ff6c);
    Emissive.box(sx * 6.96 - 0.06, 1.84, -0.18, sx * 6.96 + 0.06, 1.94, -0.04);

    // 2 under-wing pylons + guided air-to-surface missiles per side
    for (const [px, mz] of [
      [sx * 1.9, -0.2],
      [sx * 3.2, -0.35],
    ]) {
      Dark.box(px - 0.04, 1.14, mz - 0.38, px + 0.04, 1.4, mz + 0.35);
      const Msl = new EquipmentBuckets();
      Msl.get("gunmetal").colorHex(0xd6dcd8).lathe([[0.01, -0.78], [0.08, -0.58], [0.08, 0.62], [0.01, 0.8]], 8, 0, 0, 0, 3);
      B.appendEuler(Msl, px, 1.06, mz, Math.PI * 0.5, 0, 0);
    }

    // V-tail stabilizers
    const VTail = new EquipmentBuckets();
    VTail.get("armor_paint").colorHex(pal.paintAccentHex).box(-0.04, 0, -0.38, 0.04, 1.32, 0.32);
    B.appendEuler(VTail, sx * 0.14, 1.44, -4.02, -0.12, 0, sx * 0.62);
  }

  // Belly EO/IR turret + dorsal strobe + rear 3-blade pusher prop
  Steel.lathe([[0.22, 0], [0.22, 0.2]], 10, 0, 0.84, 2.25, 3);
  Glass.box(-0.14, 0.72, 2.38, 0.14, 0.92, 2.52, "nz");
  Emissive.colorHex(0xfff2cc).box(-0.05, 2.18, 2.28, 0.05, 2.26, 2.38);

  Steel.lathe([[0.11, 0], [0.06, 0.25]], 8, 0, 1.38, -4.65, 3);
  for (let p = 0; p < 3; p += 1) {
    const roll = 0.25 + (p / 3) * Math.PI * 2;
    const Prop = new EquipmentBuckets();
    Prop.get("armor_dark").colorHex(pal.darkHex).box(-0.05, 0.08, -0.02, 0.05, 0.92, 0.02);
    B.appendEuler(Prop, 0, 1.38, -4.62, 0, 0, roll);
  }

  // Tricycle landing gear struts & lathe wheels resting at local y = 0
  Steel.beam([0, 1.05, 2.55], [0, 0.2, 2.85], 0.06, 0.06);
  addWheel(B, pal, 0, 0.2, 2.85, 0.2, 0.12, true);
  for (const sx of [-1, 1]) {
    Steel.beam([sx * 0.35, 1.08, -0.75], [sx * 0.92, 0.24, -0.82], 0.06, 0.06);
    addWheel(B, pal, sx * 0.98, 0.24, -0.82, 0.24, 0.14, sx > 0);
  }
}

/** 9. Heavy 10x10 Strategic Missile TEL (PROC_MISSILE_TEL) — 12.6 x 3.1 x 4.3 m */
function buildMissileTel(B: EquipmentBuckets, pal: LiveryPalette): void {
  const Paint = B.get("armor_paint").colorHex(pal.paintHex);
  const Accent = B.get("armor_paint").colorHex(pal.paintAccentHex);
  const Dark = B.get("armor_dark").colorHex(pal.darkHex);
  const Steel = B.get("gunmetal").colorHex(pal.metalHex, 1.05);
  const Glass = B.get("glass").colorHex(pal.glassHex, 1.15);
  const Emissive = B.get("emissive_light");

  // 5 axles × 2 wheels
  for (const z of [-4.6, -2.6, -0.5, 2.2, 4.3]) {
    addWheel(B, pal, 1.28, 0.62, z, 0.62, 0.44, true);
    addWheel(B, pal, -1.28, 0.62, z, 0.62, 0.44, false);
  }

  // Heavy chassis spine & rear hydraulic stabilizer jacks
  Dark.slab(-1.38, 0.84, -6.15, 1.38, 1.34, 5.95, 0.04, false);
  Dark.slab(-1.44, 0.82, 5.75, 1.44, 1.18, 6.22, 0.04, false);
  for (const [ox, oz] of [
    [-1.44, -5.65],
    [1.44, -5.65],
    [-1.44, 0.4],
    [1.44, 0.4],
  ]) {
    Steel.beam([ox * 0.82, 1.06, oz], [ox, 0.05, oz], 0.16, 0.16);
    Dark.slab(ox - 0.2, 0, oz - 0.2, ox + 0.2, 0.08, oz + 0.2, 0.02, false);
  }

  // Twin armored cab pods flanking central missile spine (z = 2.6..5.95)
  for (const sx of [-1, 1]) {
    const cx = sx * 0.94;
    Paint.slab(cx - 0.48, 1.34, 2.65, cx + 0.48, 2.52, 5.88, 0.05, false);
    Glass.box(cx - 0.38, 1.88, 5.84, cx + 0.38, 2.34, 5.94, "nz");
    Dark.box(cx - 0.49, 1.85, 3.2, cx + 0.49, 2.28, 4.95);
  }
  Accent.slab(-1.32, 1.34, -5.9, 1.32, 1.72, 2.6, 0.04, false);

  // Elevated (18 deg) lofted cylindrical-conical strategic missile canister
  const Canister = new EquipmentBuckets();
  const CP = Canister.get("armor_paint").colorHex(pal.paintAccentHex);
  const CD = Canister.get("armor_dark").colorHex(pal.darkHex);
  const CS = Canister.get("gunmetal").colorHex(pal.metalHex, 1.05);
  CP.loft(
    [
      makeLoftRing(-5.6, 0, 0.62, 0.62, 12),
      makeLoftRing(0.0, 0, 0.64, 0.64, 12),
      makeLoftRing(3.9, 0, 0.62, 0.62, 12),
      makeLoftRing(5.1, 0, 0.44, 0.44, 12),
      makeLoftRing(5.95, 0, 0.1, 0.1, 12),
    ],
    3,
    false,
  );
  for (const rz of [-4.2, -1.8, 0.6, 2.9]) {
    CD.box(-0.68, -0.68, rz - 0.12, 0.68, 0.68, rz + 0.12);
  }
  CS.box(-0.22, -0.82, -5.4, 0.22, -0.58, 3.5);
  B.appendEuler(Canister, 0, 2.25, -0.6, -0.32, 0, 0);

  // Twin hydraulic elevation rams + launch-control cyan beacon + vehicle lights
  for (const sx of [-0.58, 0.58]) {
    Steel.beam([sx, 1.5, -2.5], [sx, 2.8, -0.2], 0.13, 0.13);
  }
  Emissive.colorHex(0x38d8ff).box(0.88, 2.52, 3.25, 1.0, 2.62, 3.37);
  addVehicleLights(B, 6.22, -6.16, 1.0, 1.06, 1.08);
}

/** Shift all buckets vertically so ground contact sits strictly at minY = 0, and apply subtle metallic AO. */
function finalizeEquipmentBuckets(buckets: EquipmentBuckets): {
  batches: Array<{ slot: EquipmentMaterialSlot; buffers: RawMeshBuffers }>;
  bounds: { min: [number, number, number]; max: [number, number, number] };
  triangles: number;
} {
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (const builder of buckets.map.values()) {
    for (let i = 0; i < builder.p.length; i += 3) {
      const x = builder.p[i];
      const y = builder.p[i + 1];
      const z = builder.p[i + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  }

  const yOffset = Number.isFinite(minY) ? -minY : 0;
  const totalH = Math.max(0.5, maxY - minY);

  for (const [slot, builder] of buckets.map) {
    const count = builder.vertices;
    for (let i = 0; i < count; i += 1) {
      const i3 = i * 3;
      const x = builder.p[i3];
      const y = builder.p[i3 + 1] + yOffset;
      const z = builder.p[i3 + 2];
      builder.p[i3 + 1] = y;
      const ny = builder.n[i3 + 1];

      if (slot !== "glass" && slot !== "emissive_light") {
        // Subtle undercarriage / road-wheel AO + slight paint weathering variation
        const groundAo = 0.78 + 0.22 * smoothstep(0, totalH * 0.45, y);
        const topHighlight = ny > 0.7 ? 1.04 : ny < -0.4 ? 0.74 : 1.0;
        const streak = 0.95 + 0.08 * (0.5 + 0.5 * noise2(x * 1.4, z * 1.4, 37));
        const gain = clamp(groundAo * topHighlight * streak, 0.58, 1.08);
        builder.c[i3] *= gain;
        builder.c[i3 + 1] *= gain;
        builder.c[i3 + 2] *= gain;
      }
    }
  }

  const batches: Array<{ slot: EquipmentMaterialSlot; buffers: RawMeshBuffers }> = [];
  let triangles = 0;
  for (const slot of EQUIPMENT_MATERIAL_SLOTS) {
    const b = buckets.map.get(slot);
    if (b && b.p.length > 0) {
      const buffers = b.toBuffers();
      triangles += buffers.triangleCount;
      batches.push({ slot, buffers });
    }
  }

  return {
    batches,
    bounds: {
      min: [minX, 0, minZ],
      max: [maxX, maxY + yOffset, maxZ],
    },
    triangles,
  };
}

/** Build merged multi-material PBR buffers for any of the 6 parametric equipment classes. */
export function buildProceduralEquipmentBuffers(
  code: string,
  livery: EquipmentLiveryId = "olive_drab",
): {
  def: ProceduralEquipmentDef;
  livery: EquipmentLiveryId;
  batches: Array<{ slot: EquipmentMaterialSlot; buffers: RawMeshBuffers }>;
  stats: {
    triangles: number;
    drawCalls: number;
    bounds: { min: [number, number, number]; max: [number, number, number] };
  };
} {
  const def = PROCEDURAL_EQUIPMENT_DEFS.find((d) => d.code === code) ?? PROCEDURAL_EQUIPMENT_DEFS[0];
  const pal = LIVERY_PALETTES[livery] ?? LIVERY_PALETTES.olive_drab;
  const buckets = new EquipmentBuckets();

  switch (def.code) {
    case "PROC_IFV_8X8":
      buildIfv8x8(buckets, pal);
      break;
    case "PROC_RADAR_TRUCK":
      buildRadarTruck(buckets, pal);
      break;
    case "PROC_SAM_LAUNCHER":
      buildSamLauncher(buckets, pal);
      break;
    case "PROC_MIL_TRUCK":
      buildMilitaryTruck(buckets, pal);
      break;
    case "PROC_RECON_JEEP":
      buildReconJeep(buckets, pal);
      break;
    case "PROC_ATTACK_HELI":
      buildAttackHeli(buckets, pal);
      break;
    case "PROC_RECON_UAV":
      buildReconUav(buckets, pal);
      break;
    case "PROC_MISSILE_TEL":
      buildMissileTel(buckets, pal);
      break;
    case "PROC_MBT_T99":
    default:
      buildMbtT99(buckets, pal);
      break;
  }

  const { batches, bounds, triangles } = finalizeEquipmentBuckets(buckets);
  return {
    def,
    livery,
    batches,
    stats: {
      triangles,
      drawCalls: batches.length,
      bounds,
    },
  };
}
