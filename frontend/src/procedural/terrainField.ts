/** Analytic heightfield, road/plaza distance fields, OBB layout solver, and audit logic adapted from majo-no-tabitabi. */

import { clamp, distToPolyline2D, fbm2, lerp, mulberry32, noise2, ridged2, smoothstep } from "./noise";

export type ProceduralPresetId = "village_courtyard" | "town_canyon" | "mountain_pass";

export type ProceduralSceneSpec = {
  preset: ProceduralPresetId;
  seed: number;
  sizeM: number;
  density: number;
  relief: number;
  roadWidthM: number;
  vegetation: number;
};

export const DEFAULT_PROCEDURAL_SPEC: ProceduralSceneSpec = {
  preset: "village_courtyard",
  seed: 2026,
  sizeM: 160,
  density: 0.72,
  relief: 0.65,
  roadWidthM: 7.5,
  vegetation: 0.6,
};

export type ProceduralPresetMeta = {
  id: ProceduralPresetId;
  label: string;
  badge: string;
  summary: string;
};

export const PROCEDURAL_PRESET_LIST: readonly ProceduralPresetMeta[] = [
  {
    id: "village_courtyard",
    label: "乡村院落聚落",
    badge: "村落聚落",
    summary: "蜿蜒乡村沥青路与岔路广场，沿街分布红瓦/石板民居、围墙院落、农田与电线杆",
  },
  {
    id: "town_canyon",
    label: "密集城镇街巷",
    badge: "城镇街巷",
    summary: "仿魔女之旅高差街区：石板广场、十字主街、2-4 层阶梯山墙/半木联排楼与街灯遮棚",
  },
  {
    id: "mountain_pass",
    label: "山地公路隘口",
    badge: "山地隘口",
    summary: "双侧峡谷山脊与 S 形盘山公路，含垭口检查站平台、石砌碉楼、路障与针叶林岩堆",
  },
];

export type RoadPolyline = {
  id: string;
  kind: "asphalt" | "cobble" | "dirt";
  widthM: number;
  points: Array<[number, number]>;
};

export type PlazaZone = {
  id: string;
  kind: "cobble" | "gravel" | "tarmac";
  x: number;
  z: number;
  r: number;
};

export type BuildingStyleKind = "courtyard" | "townhouse" | "stepped_gable" | "tower_house" | "watchtower";

export type BuildingFootprint = {
  id: string;
  style: BuildingStyleKind;
  x: number;
  z: number;
  baseY: number;
  /** Core building half-width (local X). */
  hw: number;
  /** Core building half-depth (local Z). */
  hd: number;
  /** Total collision/clearance half-width including attached courtyard wall. */
  occHw: number;
  /** Total collision/clearance half-depth including attached courtyard wall. */
  occHd: number;
  /** Local offset from (x, z) to occupancy box center along local Z. */
  occOffsetZ: number;
  /** Yaw rotation around +Y in radians (+Z front points along (sin(rot), cos(rot))). */
  rot: number;
  wallHeight: number;
  stories: number;
  seed: number;
};

export type SpawnPoint = {
  x: number;
  y: number;
  z: number;
  yaw: number;
  surface: "road" | "plaza" | "turnout";
};

export type LayoutAudit = {
  roadIntrusions: number;
  buildingOverlaps: number;
  valid: boolean;
};

export type RoadQuery = {
  dist: number;
  halfWidth: number;
  kind: "asphalt" | "cobble" | "dirt";
  along: number;
  cx: number;
  cz: number;
  tangentX: number;
  tangentZ: number;
  isMain: boolean;
};

export type TerrainField = {
  spec: ProceduralSceneSpec;
  halfExtent: number;
  roads: RoadPolyline[];
  plazas: PlazaZone[];
  footprints: BuildingFootprint[];
  spawnPoints: SpawnPoint[];
  heightAt: (x: number, z: number) => number;
  naturalHeightAt: (x: number, z: number) => number;
  normalAt: (x: number, z: number) => [number, number, number];
  slopeAt: (x: number, z: number) => number;
  roadInfoAt: (x: number, z: number) => RoadQuery;
  plazaFactorAt: (x: number, z: number) => { factor: number; kind: PlazaZone["kind"] };
  wallShadeAt: (x: number, z: number) => number;
  isReserved: (x: number, z: number, pad?: number) => boolean;
  auditLayout: () => LayoutAudit;
};

const PRESET_SET = new Set<ProceduralPresetId>(["village_courtyard", "town_canyon", "mountain_pass"]);

export function normalizeProceduralSpec(raw?: Partial<ProceduralSceneSpec> | null): ProceduralSceneSpec {
  const preset: ProceduralPresetId = raw?.preset && PRESET_SET.has(raw.preset) ? raw.preset : DEFAULT_PROCEDURAL_SPEC.preset;
  const seedRaw = Number(raw?.seed);
  const seed = Number.isFinite(seedRaw) ? Math.max(1, Math.min(999999, Math.trunc(Math.abs(seedRaw)) || 1)) : DEFAULT_PROCEDURAL_SPEC.seed;
  const sizeRaw = Number(raw?.sizeM);
  const sizeM = Number.isFinite(sizeRaw) ? clamp(Math.round(sizeRaw), 100, 260) : DEFAULT_PROCEDURAL_SPEC.sizeM;
  const densityRaw = Number(raw?.density);
  const density = Number.isFinite(densityRaw) ? clamp(Number(densityRaw.toFixed(2)), 0.15, 1.0) : DEFAULT_PROCEDURAL_SPEC.density;
  const reliefRaw = Number(raw?.relief);
  const relief = Number.isFinite(reliefRaw) ? clamp(Number(reliefRaw.toFixed(2)), 0.0, 1.0) : DEFAULT_PROCEDURAL_SPEC.relief;
  const roadRaw = Number(raw?.roadWidthM);
  const roadWidthM = Number.isFinite(roadRaw) ? clamp(Number(roadRaw.toFixed(1)), 4.5, 12.0) : DEFAULT_PROCEDURAL_SPEC.roadWidthM;
  const vegRaw = Number(raw?.vegetation);
  const vegetation = Number.isFinite(vegRaw) ? clamp(Number(vegRaw.toFixed(2)), 0.0, 1.0) : DEFAULT_PROCEDURAL_SPEC.vegetation;
  return { preset, seed, sizeM, density, relief, roadWidthM, vegetation };
}

export function encodeProceduralTag(spec: ProceduralSceneSpec): string {
  const s = normalizeProceduralSpec(spec);
  return `proc:preset=${s.preset}&seed=${s.seed}&size=${s.sizeM}&density=${s.density.toFixed(2)}&relief=${s.relief.toFixed(2)}&road=${s.roadWidthM.toFixed(1)}&veg=${s.vegetation.toFixed(2)}`;
}

export function decodeProceduralTag(tag: string | null | undefined): ProceduralSceneSpec | null {
  if (!tag || !tag.startsWith("proc:")) return null;
  const params = new URLSearchParams(tag.slice("proc:".length));
  const presetParam = params.get("preset");
  const preset = presetParam && PRESET_SET.has(presetParam as ProceduralPresetId) ? (presetParam as ProceduralPresetId) : undefined;
  return normalizeProceduralSpec({
    preset,
    seed: params.has("seed") ? Number(params.get("seed")) : undefined,
    sizeM: params.has("size") ? Number(params.get("size")) : undefined,
    density: params.has("density") ? Number(params.get("density")) : undefined,
    relief: params.has("relief") ? Number(params.get("relief")) : undefined,
    roadWidthM: params.has("road") ? Number(params.get("road")) : undefined,
    vegetation: params.has("veg") ? Number(params.get("veg")) : undefined,
  });
}

function buildRoadNetwork(spec: ProceduralSceneSpec, rnd: () => number): { roads: RoadPolyline[]; plazas: PlazaZone[] } {
  const half = spec.sizeM * 0.5;
  const reach = half + 12;
  const roads: RoadPolyline[] = [];
  const plazas: PlazaZone[] = [];

  if (spec.preset === "village_courtyard") {
    const phase = (rnd() - 0.5) * 1.4;
    const amp = half * (0.14 + rnd() * 0.08);
    const mainPts: Array<[number, number]> = [];
    for (let i = 0; i <= 14; i += 1) {
      const t = i / 14;
      const x = lerp(-reach, reach, t);
      const z = Math.sin(t * Math.PI * 1.7 + phase) * amp;
      mainPts.push([x, z]);
    }
    roads.push({ id: "main", kind: "asphalt", widthM: spec.roadWidthM, points: mainPts });

    const plazaZ = Math.sin(0.5 * Math.PI * 1.7 + phase) * amp;
    plazas.push({ id: "village_square", kind: "cobble", x: 0, z: plazaZ, r: Math.max(9.5, spec.roadWidthM * 1.45) });

    // North and south rural spur lanes.
    const nx = (rnd() - 0.5) * half * 0.25;
    const nzJoin = Math.sin(((nx + reach) / (2 * reach)) * Math.PI * 1.7 + phase) * amp;
    roads.push({
      id: "lane_north",
      kind: "dirt",
      widthM: Math.max(3.8, spec.roadWidthM * 0.58),
      points: [
        [nx, nzJoin],
        [nx + (rnd() - 0.5) * 8, nzJoin - half * 0.45],
        [nx + (rnd() - 0.5) * 14, -reach],
      ],
    });
    const sx = (rnd() - 0.5) * half * 0.28;
    const szJoin = Math.sin(((sx + reach) / (2 * reach)) * Math.PI * 1.7 + phase) * amp;
    roads.push({
      id: "lane_south",
      kind: "dirt",
      widthM: Math.max(3.8, spec.roadWidthM * 0.58),
      points: [
        [sx, szJoin],
        [sx + (rnd() - 0.5) * 8, szJoin + half * 0.45],
        [sx + (rnd() - 0.5) * 14, reach],
      ],
    });
  } else if (spec.preset === "town_canyon") {
    const jitter = (rnd() - 0.5) * 4;
    const mainPts: Array<[number, number]> = [
      [-reach, jitter * 0.5],
      [-half * 0.4, 0],
      [0, 0],
      [half * 0.4, 0],
      [reach, -jitter * 0.5],
    ];
    roads.push({ id: "main", kind: "cobble", widthM: spec.roadWidthM, points: mainPts });
    roads.push({
      id: "cross_center",
      kind: "cobble",
      widthM: Math.max(5.0, spec.roadWidthM * 0.85),
      points: [
        [0, -reach],
        [jitter * 0.25, -half * 0.35],
        [0, 0],
        [-jitter * 0.25, half * 0.35],
        [0, reach],
      ],
    });
    const ringOff = half * 0.58;
    roads.push({
      id: "side_west",
      kind: "cobble",
      widthM: Math.max(4.4, spec.roadWidthM * 0.68),
      points: [
        [-ringOff, -reach],
        [-ringOff, 0],
        [-ringOff, reach],
      ],
    });
    roads.push({
      id: "side_east",
      kind: "cobble",
      widthM: Math.max(4.4, spec.roadWidthM * 0.68),
      points: [
        [ringOff, -reach],
        [ringOff, 0],
        [ringOff, reach],
      ],
    });
    plazas.push({ id: "market", kind: "cobble", x: 0, z: 0, r: Math.max(11.5, spec.roadWidthM * 1.65) });
  } else {
    // mountain_pass: winding S-curve canyon highway + checkpoint turnout plateau.
    const dir = rnd() < 0.5 ? 1 : -1;
    const amp = half * 0.32;
    const mainPts: Array<[number, number]> = [];
    for (let i = 0; i <= 16; i += 1) {
      const t = i / 16;
      const x = lerp(-reach, reach, t);
      const z = dir * Math.sin((t - 0.5) * Math.PI * 1.65) * amp;
      mainPts.push([x, z]);
    }
    roads.push({ id: "main", kind: "asphalt", widthM: spec.roadWidthM, points: mainPts });
    plazas.push({ id: "checkpoint_turnout", kind: "tarmac", x: 0, z: 0, r: Math.max(10.5, spec.roadWidthM * 1.55) });
    roads.push({
      id: "patrol_spur",
      kind: "dirt",
      widthM: Math.max(4.2, spec.roadWidthM * 0.6),
      points: [
        [0, 0],
        [-dir * 6, 10],
        [-dir * 12, Math.min(reach, 26)],
      ],
    });
  }

  return { roads, plazas };
}

/** Separating Axis Theorem check for two oriented rectangles in XZ with clearance `pad`. */
function obbOverlap(
  ax: number,
  az: number,
  ahw: number,
  ahd: number,
  arot: number,
  bx: number,
  bz: number,
  bhw: number,
  bhd: number,
  brot: number,
  pad = 0,
): boolean {
  const ca = Math.cos(arot);
  const sa = Math.sin(arot);
  const cb = Math.cos(brot);
  const sb = Math.sin(brot);
  const axes: ReadonlyArray<readonly [number, number]> = [
    [ca, -sa],
    [sa, ca],
    [cb, -sb],
    [sb, cb],
  ];
  const dx = bx - ax;
  const dz = bz - az;
  const eahw = ahw + pad * 0.5;
  const eahd = ahd + pad * 0.5;
  const ebhw = bhw + pad * 0.5;
  const ebhd = bhd + pad * 0.5;

  for (const [ux, uz] of axes) {
    const distProj = Math.abs(dx * ux + dz * uz);
    const ra = Math.abs(ca * ux - sa * uz) * eahw + Math.abs(sa * ux + ca * uz) * eahd;
    const rb = Math.abs(cb * ux - sb * uz) * ebhw + Math.abs(sb * ux + cb * uz) * ebhd;
    if (distProj >= ra + rb) return false;
  }
  return true;
}

function footprintWorldCenter(fp: Pick<BuildingFootprint, "x" | "z" | "rot" | "occOffsetZ">): [number, number] {
  const s = Math.sin(fp.rot);
  const c = Math.cos(fp.rot);
  return [fp.x + fp.occOffsetZ * s, fp.z + fp.occOffsetZ * c];
}

function minRoadDistanceToBox(
  cx: number,
  cz: number,
  hw: number,
  hd: number,
  rot: number,
  roads: ReadonlyArray<RoadPolyline>,
  plazas: ReadonlyArray<PlazaZone>,
): number {
  const c = Math.cos(rot);
  const s = Math.sin(rot);
  let minClearance = Infinity;
  for (let ix = -2; ix <= 2; ix += 1) {
    for (let iz = -2; iz <= 2; iz += 1) {
      const lx = (hw * ix) / 2;
      const lz = (hd * iz) / 2;
      const wx = cx + lx * c + lz * s;
      const wz = cz - lx * s + lz * c;
      for (const road of roads) {
        const hit = distToPolyline2D(wx, wz, road.points);
        minClearance = Math.min(minClearance, hit.dist - road.widthM * 0.5);
      }
      for (const plaza of plazas) {
        minClearance = Math.min(minClearance, Math.hypot(wx - plaza.x, wz - plaza.z) - plaza.r);
      }
    }
  }
  return minClearance;
}

export function createTerrainField(rawSpec: Partial<ProceduralSceneSpec> = {}): TerrainField {
  const spec = normalizeProceduralSpec(rawSpec);
  const halfExtent = spec.sizeM * 0.5;
  const rnd = mulberry32(spec.seed);
  const { roads, plazas } = buildRoadNetwork(spec, rnd);

  const roadInfoAt = (x: number, z: number): RoadQuery => {
    let bestScore = Infinity;
    let best: RoadQuery = {
      dist: Infinity,
      halfWidth: spec.roadWidthM * 0.5,
      kind: "asphalt",
      along: 0,
      cx: x,
      cz: z,
      tangentX: 1,
      tangentZ: 0,
      isMain: true,
    };
    for (let i = 0; i < roads.length; i += 1) {
      const r = roads[i];
      const hw = r.widthM * 0.5;
      const hit = distToPolyline2D(x, z, r.points);
      const edgeDist = hit.dist - hw;
      if (edgeDist < bestScore) {
        bestScore = edgeDist;
        best = {
          dist: hit.dist,
          halfWidth: hw,
          kind: r.kind,
          along: hit.along,
          cx: hit.cx,
          cz: hit.cz,
          tangentX: hit.tangentX,
          tangentZ: hit.tangentZ,
          isMain: i === 0,
        };
      }
    }
    return best;
  };

  const plazaFactorAt = (x: number, z: number): { factor: number; kind: PlazaZone["kind"] } => {
    let factor = 0;
    let kind: PlazaZone["kind"] = "cobble";
    for (const p of plazas) {
      const d = Math.hypot(x - p.x, z - p.z);
      const w = smoothstep(p.r + 3.5, Math.max(0.1, p.r - 0.5), d);
      if (w > factor) {
        factor = w;
        kind = p.kind;
      }
    }
    return { factor, kind };
  };

  const naturalHeightAt = (x: number, z: number): number => {
    const s = spec.seed;
    const rel = spec.relief;
    if (spec.preset === "village_courtyard") {
      const broad = fbm2(x * 0.012, z * 0.012, 4, s + 11) * (2.6 + 6.5 * rel);
      const micro = noise2(x * 0.055, z * 0.055, s + 37) * (0.25 + 0.45 * rel);
      const edgeDist = Math.max(0, Math.hypot(x, z) - halfExtent * 0.48);
      const rimRise = smoothstep(0, halfExtent * 0.62, edgeDist) * (2.5 + 8.0 * rel);
      return broad + micro + rimRise;
    }

    if (spec.preset === "town_canyon") {
      // Raised town terrace with gentle northern inner rise and slight outer skirt slope.
      const base = 1.2 + fbm2(x * 0.01, z * 0.01, 3, s + 19) * (0.8 + 1.8 * rel);
      const coreBoost = smoothstep(halfExtent * 0.65, halfExtent * 0.2, Math.hypot(x, z + halfExtent * 0.25)) * (1.2 + 2.4 * rel);
      const outerDrop = smoothstep(halfExtent * 0.72, halfExtent * 1.05, Math.max(Math.abs(x), Math.abs(z))) * (1.5 + 3.0 * rel);
      return base + coreBoost - outerDrop;
    }

    // mountain_pass: steep canyon walls flanking the pass highway, inspired by majo's ridge/horn formula.
    const mainHit = distToPolyline2D(x, z, roads[0].points);
    const valleyFloor = Math.sin(x * 0.025 + s * 0.1) * (1.2 + 2.2 * rel);
    const canyonWall = smoothstep(spec.roadWidthM * 0.7 + 4, spec.roadWidthM * 0.7 + 34, mainHit.dist);
    const ridge = ridged2(x * 0.026, z * 0.026, 4, s + 53);
    const detail = fbm2(x * 0.06, z * 0.06, 3, s + 79) * 1.6;
    const ridgeGain = 5.5 + 22.0 * rel;
    return valleyFloor + canyonWall * (ridge * ridgeGain + 3.0 * rel + detail);
  };

  // Level height along roads and plazas before solving building placement.
  const roadLevelHeightAt = (x: number, z: number): number => {
    let h = naturalHeightAt(x, z);
    const rq = roadInfoAt(x, z);
    const roadGrade = naturalHeightAt(rq.cx, rq.cz) * (spec.preset === "town_canyon" ? 0.55 : 0.78);
    const roadWeight = smoothstep(rq.halfWidth + 8.5, rq.halfWidth + 0.8, rq.dist);
    h = lerp(h, roadGrade, roadWeight);

    for (const p of plazas) {
      const d = Math.hypot(x - p.x, z - p.z);
      const pw = smoothstep(p.r + 10, p.r + 0.5, d);
      if (pw > 0) {
        const plazaY = spec.preset === "town_canyon" ? 1.4 : naturalHeightAt(p.x, p.z) * 0.5;
        h = lerp(h, plazaY, pw);
      }
    }
    return h;
  };

  // Solve non-overlapping building footprints along roads and inner blocks.
  const footprints: BuildingFootprint[] = [];
  const tryPlaceFootprint = (cand: Omit<BuildingFootprint, "baseY">, minRoadClearance = 1.6): boolean => {
    const [cx, cz] = footprintWorldCenter(cand);
    if (Math.abs(cx) + cand.occHw > halfExtent - 4 || Math.abs(cz) + cand.occHd > halfExtent - 4) {
      return false;
    }
    const roadClear = minRoadDistanceToBox(cx, cz, cand.occHw, cand.occHd, cand.rot, roads, plazas);
    if (roadClear < minRoadClearance) return false;

    for (const existing of footprints) {
      const [ex, ez] = footprintWorldCenter(existing);
      if (
        obbOverlap(
          cx,
          cz,
          cand.occHw,
          cand.occHd,
          cand.rot,
          ex,
          ez,
          existing.occHw,
          existing.occHd,
          existing.rot,
          1.45,
        )
      ) {
        return false;
      }
    }

    const baseY = roadLevelHeightAt(cand.x, cand.z);
    footprints.push({ ...cand, baseY });
    return true;
  };

  if (spec.preset === "mountain_pass") {
    // Checkpoint watchtower + guardhouse near the turnout plaza, plus roadside outpost cabins.
    const turnout = plazas[0];
    tryPlaceFootprint(
      {
        id: "b_watchtower_main",
        style: "watchtower",
        x: turnout.x - turnout.r - 4.8,
        z: turnout.z - 5.2,
        hw: 2.6,
        hd: 2.6,
        occHw: 3.1,
        occHd: 3.1,
        occOffsetZ: 0,
        rot: Math.PI * 0.22,
        wallHeight: 8.6,
        stories: 2,
        seed: spec.seed + 101,
      },
      1.8,
    );
    tryPlaceFootprint(
      {
        id: "b_checkpoint_hq",
        style: "courtyard",
        x: turnout.x + turnout.r + 5.8,
        z: turnout.z + 3.5,
        hw: 4.5,
        hd: 3.4,
        occHw: 4.8,
        occHd: 5.4,
        occOffsetZ: 1.9,
        rot: -Math.PI * 0.65,
        wallHeight: 4.4,
        stories: 1,
        seed: spec.seed + 107,
      },
      1.8,
    );

    const mainPts = roads[0].points;
    const targetCount = Math.max(6, Math.round(6 + spec.density * 10 * (spec.sizeM / 160)));
    let attempts = 0;
    while (footprints.length < targetCount && attempts < targetCount * 16) {
      attempts += 1;
      const segIdx = Math.floor(rnd() * (mainPts.length - 1));
      const t = 0.15 + rnd() * 0.7;
      const [ax, az] = mainPts[segIdx];
      const [bx, bz] = mainPts[segIdx + 1];
      const rx = lerp(ax, bx, t);
      const rz = lerp(az, bz, t);
      const tx = bx - ax;
      const tz = bz - az;
      const len = Math.hypot(tx, tz) || 1;
      const nx = -tz / len;
      const nz = tx / len;
      const side = rnd() < 0.5 ? 1 : -1;
      const hw = 3.2 + rnd() * 1.4;
      const hd = 2.8 + rnd() * 1.1;
      const dist = spec.roadWidthM * 0.5 + hd + 3.2 + rnd() * 6.5;
      const px = rx + nx * side * dist;
      const pz = rz + nz * side * dist;
      const faceX = -nx * side;
      const faceZ = -nz * side;
      const rot = Math.atan2(faceX, faceZ);
      const isTower = rnd() < 0.28;
      tryPlaceFootprint(
        {
          id: `b_pass_${footprints.length + 1}`,
          style: isTower ? "watchtower" : "townhouse",
          x: px,
          z: pz,
          hw: isTower ? 2.4 : hw,
          hd: isTower ? 2.4 : hd,
          occHw: isTower ? 2.7 : hw + 0.3,
          occHd: isTower ? 2.7 : hd + 0.3,
          occOffsetZ: 0,
          rot,
          wallHeight: isTower ? 7.4 + rnd() * 2.2 : 3.8 + rnd() * 1.8,
          stories: isTower ? 2 : 1,
          seed: spec.seed + attempts * 19,
        },
        1.8,
      );
    }
  } else {
    // Walk along all roads to place street-fronting buildings cleanly on both sides, then infill blocks.
    const isTown = spec.preset === "town_canyon";
    const stepSpacing = isTown ? lerp(15.5, 9.5, spec.density) : lerp(22.0, 12.2, spec.density);

    for (let rIdx = 0; rIdx < roads.length; rIdx += 1) {
      const road = roads[rIdx];
      for (let sIdx = 0; sIdx < road.points.length - 1; sIdx += 1) {
        const [ax, az] = road.points[sIdx];
        const [bx, bz] = road.points[sIdx + 1];
        const segLen = Math.hypot(bx - ax, bz - az);
        const steps = Math.max(1, Math.floor(segLen / stepSpacing));
        const ux = (bx - ax) / (segLen || 1);
        const uz = (bz - az) / (segLen || 1);
        const nx = -uz;
        const nz = ux;

        for (let k = 0; k < steps; k += 1) {
          const frac = (k + 0.5) / steps + (rnd() - 0.5) * 0.14;
          const rx = lerp(ax, bx, clamp(frac, 0.08, 0.92));
          const rz = lerp(az, bz, clamp(frac, 0.08, 0.92));

          for (const side of [-1, 1] as const) {
            if (rnd() > 0.35 + spec.density * 0.65) continue;
            const styleRoll = rnd();
            let style: BuildingStyleKind = "townhouse";
            let hw = 3.8 + rnd() * 1.8;
            let hd = 3.2 + rnd() * 1.3;
            let occHw = hw + 0.35;
            let occHd = hd + 0.35;
            let occOffsetZ = 0;
            let stories = 2;
            let wallHeight = 5.4 + rnd() * 1.6;

            if (isTown) {
              if (styleRoll < 0.22) {
                style = "tower_house";
                hw = 3.1 + rnd() * 0.9;
                hd = 3.1 + rnd() * 0.9;
                occHw = hw + 0.35;
                occHd = hd + 0.35;
                stories = 3 + (rnd() < 0.45 ? 1 : 0);
                wallHeight = stories * 2.9 + 1.2;
              } else if (styleRoll < 0.56) {
                style = "stepped_gable";
                hw = 3.6 + rnd() * 1.4;
                hd = 3.6 + rnd() * 1.4;
                occHw = hw + 0.35;
                occHd = hd + 0.35;
                stories = 2 + (rnd() < 0.55 ? 1 : 0);
                wallHeight = stories * 2.8 + 0.6;
              } else {
                style = "townhouse";
                stories = 2 + (rnd() < 0.4 ? 1 : 0);
                wallHeight = stories * 2.8 + 0.4;
              }
            } else {
              // village_courtyard
              if (styleRoll < 0.55) {
                style = "courtyard";
                hw = 4.2 + rnd() * 1.6;
                hd = 3.0 + rnd() * 1.1;
                const yardDepth = 3.2 + rnd() * 1.4;
                occHw = hw + 0.45;
                occHd = hd + yardDepth * 0.5 + 0.35;
                occOffsetZ = yardDepth * 0.5;
                stories = rnd() < 0.35 ? 2 : 1;
                wallHeight = stories === 2 ? 5.2 + rnd() * 0.8 : 3.2 + rnd() * 0.7;
              } else {
                style = "townhouse";
                hw = 3.6 + rnd() * 1.5;
                hd = 3.1 + rnd() * 1.1;
                occHw = hw + 0.35;
                occHd = hd + 0.35;
                stories = rnd() < 0.65 ? 2 : 1;
                wallHeight = stories === 2 ? 5.2 + rnd() * 1.1 : 3.4 + rnd() * 0.7;
              }
            }

            const setback = isTown ? 1.8 + rnd() * 1.3 : 2.3 + rnd() * 2.8;
            const centerDist =
              road.widthM * 0.5 +
              setback +
              (style === "courtyard" ? occHd + occOffsetZ : hd);
            const px = rx + nx * side * centerDist;
            const pz = rz + nz * side * centerDist;
            const faceX = -nx * side;
            const faceZ = -nz * side;
            const rot = Math.atan2(faceX, faceZ) + (isTown ? 0 : (rnd() - 0.5) * 0.1);

            tryPlaceFootprint(
              {
                id: `b_${rIdx}_${sIdx}_${k}_${side > 0 ? "p" : "n"}`,
                style,
                x: px,
                z: pz,
                hw,
                hd,
                occHw,
                occHd,
                occOffsetZ,
                rot,
                wallHeight,
                stories,
                seed: spec.seed + footprints.length * 31 + rIdx * 7 + k * 3,
              },
              isTown ? 1.35 : 1.75,
            );
          }
        }
      }
    }

    // Secondary interior block infill so high density fills courtyards behind front-row buildings.
    const infillTarget = Math.round((isTown ? 32 : 22) * spec.density * (spec.sizeM / 160));
    let guard = 0;
    while (footprints.length < Math.max(8, infillTarget) && guard < 420) {
      guard += 1;
      const px = (rnd() - 0.5) * (spec.sizeM - 22);
      const pz = (rnd() - 0.5) * (spec.sizeM - 22);
      const hw = 3.4 + rnd() * 1.6;
      const hd = 2.9 + rnd() * 1.3;
      const rot = isTown ? Math.floor(rnd() * 4) * (Math.PI * 0.5) : rnd() * Math.PI * 2;
      const style: BuildingStyleKind = isTown
        ? rnd() < 0.35
          ? "stepped_gable"
          : "townhouse"
        : rnd() < 0.45
          ? "courtyard"
          : "townhouse";
      const stories = isTown ? 2 + (rnd() < 0.35 ? 1 : 0) : rnd() < 0.5 ? 2 : 1;
      tryPlaceFootprint(
        {
          id: `b_infill_${footprints.length + 1}`,
          style,
          x: px,
          z: pz,
          hw,
          hd,
          occHw: hw + 0.4,
          occHd: style === "courtyard" ? hd + 1.8 : hd + 0.4,
          occOffsetZ: style === "courtyard" ? 1.4 : 0,
          rot,
          wallHeight: stories * 2.8 + 0.5,
          stories,
          seed: spec.seed + guard * 43,
        },
        1.8,
      );
    }
  }

  // Spatial bucket index over footprints for O(1) pad leveling and wallShadeAt queries.
  const CELL = 16;
  const fpGrid = new Map<number, BuildingFootprint[]>();
  const fpKey = (ix: number, iz: number) => (ix + 512) * 1024 + (iz + 512);
  for (const fp of footprints) {
    const [cx, cz] = footprintWorldCenter(fp);
    const r = Math.hypot(fp.occHw, fp.occHd) + 8;
    for (let ix = Math.floor((cx - r) / CELL); ix <= Math.floor((cx + r) / CELL); ix += 1) {
      for (let iz = Math.floor((cz - r) / CELL); iz <= Math.floor((cz + r) / CELL); iz += 1) {
        const k = fpKey(ix, iz);
        let arr = fpGrid.get(k);
        if (!arr) {
          arr = [];
          fpGrid.set(k, arr);
        }
        arr.push(fp);
      }
    }
  }

  const heightAt = (x: number, z: number): number => {
    let h = roadLevelHeightAt(x, z);
    const near = fpGrid.get(fpKey(Math.floor(x / CELL), Math.floor(z / CELL)));
    if (near) {
      for (let i = 0; i < near.length; i += 1) {
        const fp = near[i];
        const dx = x - fp.x;
        const dz = z - fp.z;
        const c = Math.cos(fp.rot);
        const s = Math.sin(fp.rot);
        const lx = dx * c - dz * s;
        const lz = dx * s + dz * c - fp.occOffsetZ;
        const edgeDist = Math.max(Math.abs(lx) - fp.occHw, Math.abs(lz) - fp.occHd);
        if (edgeDist < 4.5) {
          const w = smoothstep(4.5, 0.2, edgeDist);
          h = lerp(h, fp.baseY, w);
        }
      }
    }
    return h;
  };

  const normalAt = (x: number, z: number): [number, number, number] => {
    const e = 0.6;
    const hx = heightAt(x + e, z) - heightAt(x - e, z);
    const hz = heightAt(x, z + e) - heightAt(x, z - e);
    const nx = -hx;
    const ny = 2 * e;
    const nz = -hz;
    const len = Math.hypot(nx, ny, nz) || 1;
    return [nx / len, ny / len, nz / len];
  };

  const slopeAt = (x: number, z: number): number => {
    const [, ny] = normalAt(x, z);
    return Math.acos(clamp(ny, -1, 1));
  };

  const wallShadeAt = (x: number, z: number): number => {
    const near = fpGrid.get(fpKey(Math.floor(x / CELL), Math.floor(z / CELL)));
    if (!near) return 0;
    let best = 0;
    for (let i = 0; i < near.length; i += 1) {
      const fp = near[i];
      const dx = x - fp.x;
      const dz = z - fp.z;
      const c = Math.cos(fp.rot);
      const s = Math.sin(fp.rot);
      const lx = dx * c - dz * s;
      const lz = dx * s + dz * c - fp.occOffsetZ;
      const d = Math.max(Math.abs(lx) - fp.occHw, Math.abs(lz) - fp.occHd);
      if (d < 3.4) {
        best = Math.max(best, smoothstep(3.4, -0.2, d));
      }
    }
    return best;
  };

  const isReserved = (x: number, z: number, pad = 1.2): boolean => {
    const rq = roadInfoAt(x, z);
    if (rq.dist < rq.halfWidth + pad) return true;
    for (const p of plazas) {
      if (Math.hypot(x - p.x, z - p.z) < p.r + pad) return true;
    }
    const near = fpGrid.get(fpKey(Math.floor(x / CELL), Math.floor(z / CELL)));
    if (near) {
      for (let i = 0; i < near.length; i += 1) {
        const fp = near[i];
        const dx = x - fp.x;
        const dz = z - fp.z;
        const c = Math.cos(fp.rot);
        const s = Math.sin(fp.rot);
        const lx = dx * c - dz * s;
        const lz = dx * s + dz * c - fp.occOffsetZ;
        if (Math.abs(lx) <= fp.occHw + pad && Math.abs(lz) <= fp.occHd + pad) return true;
      }
    }
    return false;
  };

  const auditLayout = (): LayoutAudit => {
    let roadIntrusions = 0;
    let buildingOverlaps = 0;
    for (let i = 0; i < footprints.length; i += 1) {
      const a = footprints[i];
      const [ax, az] = footprintWorldCenter(a);
      if (minRoadDistanceToBox(ax, az, a.occHw, a.occHd, a.rot, roads, plazas) < 0.75) {
        roadIntrusions += 1;
      }
      for (let j = i + 1; j < footprints.length; j += 1) {
        const b = footprints[j];
        const [bx, bz] = footprintWorldCenter(b);
        if (obbOverlap(ax, az, a.occHw, a.occHd, a.rot, bx, bz, b.occHw, b.occHd, b.rot, 0.5)) {
          buildingOverlaps += 1;
        }
      }
    }
    return { roadIntrusions, buildingOverlaps, valid: roadIntrusions === 0 && buildingOverlaps === 0 };
  };

  // Compute clear, level spawn points on roads and plazas for placing vehicles/equipment.
  const spawnPoints: SpawnPoint[] = [];
  const mainRoad = roads[0];
  for (const frac of [0.5, 0.35, 0.65, 0.22, 0.78, 0.42, 0.58]) {
    const idxF = frac * (mainRoad.points.length - 1);
    const i0 = Math.min(mainRoad.points.length - 2, Math.floor(idxF));
    const t = idxF - i0;
    const [ax, az] = mainRoad.points[i0];
    const [bx, bz] = mainRoad.points[i0 + 1];
    const x = lerp(ax, bx, t);
    const z = lerp(az, bz, t);
    const yaw = Math.atan2(bx - ax, bz - az);
    const nearPlaza = plazaFactorAt(x, z).factor > 0.5;
    spawnPoints.push({
      x: Number(x.toFixed(2)),
      y: Number(heightAt(x, z).toFixed(3)),
      z: Number(z.toFixed(2)),
      yaw: Number(yaw.toFixed(3)),
      surface: nearPlaza ? (spec.preset === "mountain_pass" ? "turnout" : "plaza") : "road",
    });
  }
  for (const p of plazas) {
    for (const [dx, dz] of [
      [0, 0],
      [p.r * 0.35, -p.r * 0.25],
      [-p.r * 0.35, p.r * 0.25],
    ]) {
      const sx = p.x + dx;
      const sz = p.z + dz;
      spawnPoints.push({
        x: Number(sx.toFixed(2)),
        y: Number(heightAt(sx, sz).toFixed(3)),
        z: Number(sz.toFixed(2)),
        yaw: Number((0.4 + dx * 0.05).toFixed(3)),
        surface: spec.preset === "mountain_pass" ? "turnout" : "plaza",
      });
    }
  }

  return {
    spec,
    halfExtent,
    roads,
    plazas,
    footprints,
    spawnPoints,
    heightAt,
    naturalHeightAt,
    normalAt,
    slopeAt,
    roadInfoAt,
    plazaFactorAt,
    wallShadeAt,
    isReserved,
    auditLayout,
  };
}
