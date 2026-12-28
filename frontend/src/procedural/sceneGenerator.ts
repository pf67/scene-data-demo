/** Complete procedural 3D scene generator combining terrain mesh, baked 1024px ground splat, buildings, and dressing. */

import {
  addCrateGeometry,
  addDrumGeometry,
  buildBarricade,
  buildBuildingForFootprint,
  buildFacetedRock,
  buildMarketStall,
  buildParkedCivilianCar,
  buildPlazaWell,
  buildRoadsideShrub,
  buildStreetLamp,
  buildStreetUtilityCluster,
  buildTree,
  buildUtilityPoleLine,
} from "./buildings";
import {
  applyBakedVertexShading,
  MaterialBuckets,
  type MaterialFamily,
  type RawMeshBuffers,
} from "./geoBuilder";
import { clamp, hash01, lerp, mulberry32, noise2, smoothstep } from "./noise";
import {
  createTerrainField,
  encodeProceduralTag,
  PROCEDURAL_PRESET_LIST,
  type BuildingFootprint,
  type LayoutAudit,
  type ProceduralSceneSpec,
  type SpawnPoint,
  type TerrainField,
} from "./terrainField";

export type TerrainMeshData = {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
};

export type ProceduralBatchData = {
  family: MaterialFamily;
  buffers: RawMeshBuffers;
};

export type ProceduralSceneStats = {
  buildingCount: number;
  treeCount: number;
  rockCount: number;
  propCount: number;
  triangleCount: number;
  drawCalls: number;
  audit: LayoutAudit;
};

export type ProceduralSceneData = {
  spec: ProceduralSceneSpec;
  tag: string;
  label: string;
  completionNote: string;
  terrain: TerrainMeshData;
  groundSplatRgba: Uint8Array;
  groundHeightGray: Uint8Array;
  textureSize: number;
  batches: ProceduralBatchData[];
  stats: ProceduralSceneStats;
  spawnPoints: SpawnPoint[];
  footprints: BuildingFootprint[];
  roads: Array<{ points: Array<[number, number]>; widthM: number }>;
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
  };
};

function buildTerrainGridMesh(field: TerrainField, segs = 128): TerrainMeshData {
  const stride = segs + 1;
  const vertexCount = stride * stride;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const size = field.spec.sizeM;
  const half = field.halfExtent;

  for (let iz = 0; iz <= segs; iz += 1) {
    const tz = iz / segs;
    const z = -half + tz * size;
    for (let ix = 0; ix <= segs; ix += 1) {
      const tx = ix / segs;
      const x = -half + tx * size;
      const idx = iz * stride + ix;
      const y = field.heightAt(x, z);
      const n = field.normalAt(x, z);
      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = z;
      normals[idx * 3] = n[0];
      normals[idx * 3 + 1] = n[1];
      normals[idx * 3 + 2] = n[2];
      // CanvasTexture flipY=true maps v=1 to top image row (z=-half) and v=0 to bottom row (z=+half).
      uvs[idx * 2] = tx;
      uvs[idx * 2 + 1] = 1 - tz;
    }
  }

  const indices = new Uint32Array(segs * segs * 6);
  let ptr = 0;
  for (let iz = 0; iz < segs; iz += 1) {
    for (let ix = 0; ix < segs; ix += 1) {
      const i00 = iz * stride + ix;
      const i01 = (iz + 1) * stride + ix;
      const i11 = (iz + 1) * stride + (ix + 1);
      const i10 = iz * stride + (ix + 1);
      // CCW winding viewed from +Y ensures geometric face normal.y > 0 for raycast surfaceAt().
      indices[ptr++] = i00;
      indices[ptr++] = i01;
      indices[ptr++] = i11;
      indices[ptr++] = i00;
      indices[ptr++] = i11;
      indices[ptr++] = i10;
    }
  }

  return {
    positions,
    normals,
    uvs,
    indices,
    vertexCount,
    triangleCount: segs * segs * 2,
  };
}

/**
 * Bake ground albedo RGBA + height grayscale texture via a fast 257x257 precomputed spatial grid
 * combined with per-texel crisp road striping, cobble stones, crop furrows, and cliff strata.
 */
function bakeGroundTextures(
  field: TerrainField,
  texSize = 1024,
): { rgba: Uint8Array; heightGray: Uint8Array } {
  const coarseN = 257;
  const cCount = coarseN * coarseN;
  const gHeight = new Float32Array(cCount);
  const gSlope = new Float32Array(cCount);
  const gRoadDist = new Float32Array(cCount);
  const gRoadHalf = new Float32Array(cCount);
  const gRoadAlong = new Float32Array(cCount);
  const gRoadKind = new Uint8Array(cCount); // 0=asphalt, 1=cobble, 2=dirt
  const gPlaza = new Float32Array(cCount);
  const gPlazaKind = new Uint8Array(cCount); // 0=cobble, 1=gravel, 2=tarmac
  const gWallShade = new Float32Array(cCount);

  const size = field.spec.sizeM;
  const half = field.halfExtent;
  for (let iz = 0; iz < coarseN; iz += 1) {
    const z = -half + (iz / (coarseN - 1)) * size;
    for (let ix = 0; ix < coarseN; ix += 1) {
      const x = -half + (ix / (coarseN - 1)) * size;
      const k = iz * coarseN + ix;
      gHeight[k] = field.heightAt(x, z);
      gSlope[k] = field.slopeAt(x, z);
      const rq = field.roadInfoAt(x, z);
      gRoadDist[k] = rq.dist;
      gRoadHalf[k] = rq.halfWidth;
      gRoadAlong[k] = rq.along;
      gRoadKind[k] = rq.kind === "asphalt" ? 0 : rq.kind === "cobble" ? 1 : 2;
      const pf = field.plazaFactorAt(x, z);
      gPlaza[k] = pf.factor;
      gPlazaKind[k] = pf.kind === "cobble" ? 0 : pf.kind === "gravel" ? 1 : 2;
      gWallShade[k] = field.wallShadeAt(x, z);
    }
  }

  const bilerp = (arr: Float32Array, gx: number, gz: number): number => {
    const ix = Math.min(coarseN - 2, Math.floor(gx));
    const iz = Math.min(coarseN - 2, Math.floor(gz));
    const tx = gx - ix;
    const tz = gz - iz;
    const k = iz * coarseN + ix;
    return (
      (arr[k] * (1 - tx) + arr[k + 1] * tx) * (1 - tz) +
      (arr[k + coarseN] * (1 - tx) + arr[k + coarseN + 1] * tx) * tz
    );
  };

  const rgba = new Uint8Array(texSize * texSize * 4);
  const heightGray = new Uint8Array(texSize * texSize);
  const isVillage = field.spec.preset === "village_courtyard";
  const isPass = field.spec.preset === "mountain_pass";
  const isTown = field.spec.preset === "town_canyon";

  for (let py = 0; py < texSize; py += 1) {
    const v = py / (texSize - 1);
    const z = -half + v * size;
    const gz = v * (coarseN - 1);

    for (let px = 0; px < texSize; px += 1) {
      const u = px / (texSize - 1);
      const x = -half + u * size;
      const gx = u * (coarseN - 1);

      const h = bilerp(gHeight, gx, gz);
      const slope = bilerp(gSlope, gx, gz);
      const roadDist = bilerp(gRoadDist, gx, gz);
      const roadHalf = bilerp(gRoadHalf, gx, gz);
      const roadAlong = bilerp(gRoadAlong, gx, gz);
      const plaza = bilerp(gPlaza, gx, gz);
      const wallShade = bilerp(gWallShade, gx, gz);

      const nIdx = Math.min(coarseN - 1, Math.round(gz)) * coarseN + Math.min(coarseN - 1, Math.round(gx));
      const roadKind = gRoadKind[nIdx];
      const plazaKind = gPlazaKind[nIdx];

      const grain = (hash01(px, py, 7) - 0.5) * 14;
      const macro = 0.5 + 0.5 * noise2(x * 0.055, z * 0.055, field.spec.seed + 9);
      const micro = 0.5 + 0.5 * noise2(x * 0.35, z * 0.35, field.spec.seed + 23);

      // Base meadow/earth albedo.
      let r = isPass ? lerp(78, 108, macro) : lerp(74, 102, macro);
      let g = isPass ? lerp(88, 112, macro) : lerp(98, 124, macro);
      let b = isPass ? lerp(58, 72, macro) : lerp(52, 68, macro);
      let surfH = 115 + micro * 35;

      // Subtle agricultural row strips in outer rural areas of village_courtyard.
      if (isVillage && roadDist > roadHalf + 8 && plaza < 0.05 && slope < 0.25) {
        const cellX = Math.floor((x + 256) / 18);
        const cellZ = Math.floor((z + 256) / 22);
        const cropPick = hash01(cellX, cellZ, field.spec.seed + 71);
        if (cropPick > 0.42) {
          const rot = (cellX + cellZ) % 2 === 0;
          const coord = rot ? x : z;
          const stripe = 0.5 + 0.5 * Math.sin(coord * 3.8);
          if (cropPick > 0.72) {
            // Tilled soil rows.
            r = lerp(86, 112, stripe);
            g = lerp(70, 92, stripe);
            b = lerp(52, 66, stripe);
          } else {
            // Lush crop strips.
            r = lerp(76, 98, stripe);
            g = lerp(104, 128, stripe);
            b = lerp(50, 62, stripe);
          }
          surfH = 110 + stripe * 40;
        }
      }

      // Stratified cliff rock on slopes above ~28 deg (adapted from majo-no-tabitabi).
      const rockBlend = smoothstep(0.42, 0.7, slope);
      if (rockBlend > 0.01) {
        const strata = 0.5 + 0.5 * Math.sin(h * 2.2 + noise2(x * 0.14, z * 0.14, 15) * 2.8);
        const rr = lerp(92, 134, strata);
        const rg = lerp(89, 128, strata);
        const rb = lerp(84, 118, strata);
        r = lerp(r, rr, rockBlend);
        g = lerp(g, rg, rockBlend);
        b = lerp(b, rb, rockBlend);
        surfH = lerp(surfH, 130 + strata * 75, rockBlend);
      }

      // Plaza flagstones / tarmac.
      if (plaza > 0.02) {
        let pr = 148;
        let pg = 142;
        let pb = 130;
        let ph = 138;
        if (plazaKind === 0) {
          // Cobble / flagstones with mortar joints.
          const gxTile = ((x * 0.95) % 1 + 1) % 1;
          const gzTile = ((z * 0.95) % 1 + 1) % 1;
          const joint = gxTile < 0.08 || gzTile < 0.08 ? 1 : 0;
          const tone = 0.9 + 0.2 * hash01(Math.floor(x * 0.95), Math.floor(z * 0.95), 3);
          pr = joint ? 96 : 154 * tone;
          pg = joint ? 92 : 148 * tone;
          pb = joint ? 86 : 136 * tone;
          ph = joint ? 72 : 148;
        } else if (plazaKind === 2) {
          pr = 92 + micro * 16;
          pg = 94 + micro * 16;
          pb = 96 + micro * 16;
          ph = 128 + micro * 18;
        }
        r = lerp(r, pr, plaza);
        g = lerp(g, pg, plaza);
        b = lerp(b, pb, plaza);
        surfH = lerp(surfH, ph, plaza);
      }

      // Road shoulder & road surface (asphalt / cobble / dirt).
      const shoulderW = roadHalf + 1.45;
      if (roadDist < shoulderW) {
        const edgeJitter = (micro - 0.5) * 0.45;
        const dEff = roadDist + edgeJitter;
        const shoulderAlpha = smoothstep(shoulderW, roadHalf + 0.15, dEff);
        const roadAlpha = smoothstep(roadHalf + 0.2, roadHalf - 0.35, dEff);

        // Gravel shoulder.
        const sr = 136 + micro * 22;
        const sg = 127 + micro * 20;
        const sb = 108 + micro * 16;
        r = lerp(r, sr, shoulderAlpha);
        g = lerp(g, sg, shoulderAlpha);
        b = lerp(b, sb, shoulderAlpha);
        surfH = lerp(surfH, 128 + micro * 30, shoulderAlpha);

        if (roadAlpha > 0.01) {
          let rr = 82;
          let rg = 85;
          let rb = 88;
          let rh = 126;
          if (roadKind === 0) {
            // Asphalt with tire tracks & dashed centerline.
            const rut = Math.exp(-Math.pow((Math.abs(roadDist) - roadHalf * 0.42) / 0.65, 2));
            const wear = 0.88 + 0.12 * micro - 0.08 * rut;
            rr = 78 * wear;
            rg = 81 * wear;
            rb = 85 * wear;
            rh = 122 + micro * 14;
            if (roadDist < 0.12 && ((roadAlong % 6.0) + 6.0) % 6.0 < 2.8) {
              rr = 212;
              rg = 204;
              rb = 178;
            } else if (roadDist > roadHalf - 0.38 && roadDist < roadHalf - 0.22) {
              rr = 194;
              rg = 190;
              rb = 178;
            }
          } else if (roadKind === 1) {
            // Cobblestone street.
            const cxTile = ((x * 1.15) % 1 + 1) % 1;
            const czTile = ((z * 1.15) % 1 + 1) % 1;
            const joint = cxTile < 0.1 || czTile < 0.1;
            const tTone = 0.88 + 0.22 * hash01(Math.floor(x * 1.15), Math.floor(z * 1.15), 11);
            rr = joint ? 86 : 138 * tTone;
            rg = joint ? 83 : 133 * tTone;
            rb = joint ? 78 : 124 * tTone;
            rh = joint ? 68 : 146;
          } else {
            // Dirt / gravel lane with twin ruts.
            const rut = Math.exp(-Math.pow((Math.abs(roadDist) - roadHalf * 0.38) / 0.5, 2));
            rr = lerp(136, 108, rut) + micro * 12;
            rg = lerp(118, 92, rut) + micro * 10;
            rb = lerp(92, 70, rut) + micro * 8;
            rh = 112 + micro * 24 - rut * 12;
          }
          r = lerp(r, rr, roadAlpha);
          g = lerp(g, rg, roadAlpha);
          b = lerp(b, rb, roadAlpha);
          surfH = lerp(surfH, rh, roadAlpha);
        }
      }

      // Ground contact darkening around buildings (majo-no-tabitabi wallMask style).
      if (wallShade > 0.01) {
        const k = 1 - (isTown ? 0.3 : 0.24) * wallShade;
        r *= k;
        g *= k;
        b *= k * 0.96;
      }

      const idx = (py * texSize + px) * 4;
      rgba[idx] = clamp(Math.round(r + grain), 0, 255);
      rgba[idx + 1] = clamp(Math.round(g + grain), 0, 255);
      rgba[idx + 2] = clamp(Math.round(b + grain * 0.9), 0, 255);
      rgba[idx + 3] = 255;
      heightGray[py * texSize + px] = clamp(Math.round(surfH), 0, 255);
    }
  }

  return { rgba, heightGray };
}

/** Generate a complete procedural 3D scene ready for rendering, GLB export, and dataset annotation. */
export function generateProceduralScene(rawSpec: Partial<ProceduralSceneSpec> = {}): ProceduralSceneData {
  const field = createTerrainField(rawSpec);
  const { spec, halfExtent, roads, plazas, footprints } = field;
  const rnd = mulberry32(spec.seed + 503);
  const B = new MaterialBuckets();

  // 1. Build all architectural footprints.
  for (const fp of footprints) {
    buildBuildingForFootprint(B, fp);
  }

  let propCount = 0;
  let treeCount = 0;
  let rockCount = 0;

  // 2. Street furniture & utility lines tailored per preset.
  const mainRoad = roads[0];
  if (spec.preset === "village_courtyard") {
    buildUtilityPoleLine(B, mainRoad.points, mainRoad.widthM * 0.5, field.heightAt, 26, 1);
    propCount += Math.floor(spec.sizeM / 26);
    if (plazas[0]) {
      const p = plazas[0];
      const wx = p.x + p.r * 0.42;
      const wz = p.z - p.r * 0.35;
      buildPlazaWell(B, wx, field.heightAt(wx, wz), wz);
      propCount += 1;
    }
  } else if (spec.preset === "town_canyon") {
    // Street lamps + central plaza well + market stalls.
    for (const road of roads.slice(0, 2)) {
      for (let i = 0; i < road.points.length - 1; i += 1) {
        const [ax, az] = road.points[i];
        const [bx, bz] = road.points[i + 1];
        const segLen = Math.hypot(bx - ax, bz - az);
        const steps = Math.max(1, Math.floor(segLen / 18));
        const ux = (bx - ax) / (segLen || 1);
        const uz = (bz - az) / (segLen || 1);
        const nx = -uz;
        const nz = ux;
        for (let k = 0; k < steps; k += 1) {
          const t = (k + 0.5) / steps;
          const side = k % 2 === 0 ? 1 : -1;
          const lx = lerp(ax, bx, t) + nx * side * (road.widthM * 0.5 + 0.55);
          const lz = lerp(az, bz, t) + nz * side * (road.widthM * 0.5 + 0.55);
          if (Math.hypot(lx, lz) < plazas[0].r + 1.5) continue;
          const yaw = Math.atan2(-nx * side, -nz * side);
          buildStreetLamp(B, lx, field.heightAt(lx, lz), lz, yaw);
          propCount += 1;
        }
      }
    }
    if (plazas[0]) {
      const p = plazas[0];
      buildPlazaWell(B, p.x - 3.6, field.heightAt(p.x - 3.6, p.z - 3.2), p.z - 3.2);
      buildMarketStall(B, p.x + 5.2, field.heightAt(p.x + 5.2, p.z - 4.4), p.z - 4.4, -0.5, spec.seed + 11);
      buildMarketStall(B, p.x - 5.4, field.heightAt(p.x - 5.4, p.z + 4.8), p.z + 4.8, 2.3, spec.seed + 19);
      propCount += 3;
    }
  } else {
    // mountain_pass: checkpoint barricades, supply crates/drums, and utility poles.
    buildUtilityPoleLine(B, mainRoad.points, mainRoad.widthM * 0.5, field.heightAt, 28, -1);
    const turnout = plazas[0];
    if (turnout) {
      const b1x = turnout.x - turnout.r * 0.58;
      const b1z = turnout.z - turnout.r * 0.52;
      buildBarricade(B, b1x, field.heightAt(b1x, b1z), b1z, 0.35);

      const b2x = turnout.x + turnout.r * 0.58;
      const b2z = turnout.z + turnout.r * 0.52;
      buildBarricade(B, b2x, field.heightAt(b2x, b2z), b2z, -2.7);

      const dx = turnout.x + turnout.r * 0.72;
      const dz = turnout.z - turnout.r * 0.38;
      const dy = field.heightAt(dx, dz);
      addCrateGeometry(B, dx, dy, dz, 1.3, 1.0, 1.3, 0.25);
      addDrumGeometry(B, dx + 1.25, dy, dz + 0.35, 0.3, 0.88);
      addDrumGeometry(B, dx + 0.9, dy, dz - 0.55, 0.3, 0.88);
      propCount += 5;
    }
  }

  // 2b. Street-corner micro-props, parked civilian cars & roadside hedgerow shrubs.
  const isNearAnySpawn = (x: number, z: number, minDist: number): boolean => {
    for (const sp of field.spawnPoints) {
      if (Math.hypot(x - sp.x, z - sp.z) < minDist) return true;
    }
    return false;
  };
  const hitsAnyFootprint = (x: number, z: number, pad: number): boolean => {
    for (const fp of footprints) {
      const dx = x - fp.x;
      const dz = z - fp.z;
      const c = Math.cos(fp.rot);
      const s = Math.sin(fp.rot);
      const lx = dx * c - dz * s;
      const lz = dx * s + dz * c - fp.occOffsetZ;
      if (Math.abs(lx) <= fp.occHw + pad && Math.abs(lz) <= fp.occHd + pad) return true;
    }
    return false;
  };

  const propMargin = halfExtent - 8;
  const placedCars: Array<[number, number]> = [];
  if (spec.preset === "village_courtyard" || spec.preset === "town_canyon") {
    const carTarget = Math.min(
      9,
      Math.round((spec.preset === "town_canyon" ? 6 : 5) * (0.55 + 0.45 * spec.density) * Math.max(0.7, spec.sizeM / 160)),
    );
    let sideFlip = 0;
    for (const road of roads) {
      if (placedCars.length >= carTarget) break;
      for (let i = 0; i < road.points.length - 1 && placedCars.length < carTarget; i += 1) {
        const [ax, az] = road.points[i];
        const [bx, bz] = road.points[i + 1];
        const segLen = Math.hypot(bx - ax, bz - az);
        if (segLen < 8) continue;
        const ux = (bx - ax) / segLen;
        const uz = (bz - az) / segLen;
        const nx = -uz;
        const nz = ux;
        const samples = Math.max(1, Math.floor(segLen / 14));
        for (let k = 0; k < samples && placedCars.length < carTarget; k += 1) {
          sideFlip += 1;
          const t = (k + 0.35 + rnd() * 0.3) / samples;
          const side = sideFlip % 2 === 0 ? 1 : -1;
          const cx = lerp(ax, bx, t) + nx * side * (road.widthM * 0.5 + 1.35);
          const cz = lerp(az, bz, t) + nz * side * (road.widthM * 0.5 + 1.35);
          if (Math.abs(cx) > propMargin || Math.abs(cz) > propMargin) continue;
          const rq = field.roadInfoAt(cx, cz);
          if (rq.dist < rq.halfWidth + 0.95) continue;
          if (field.plazaFactorAt(cx, cz).factor >= 0.1) continue;
          if (hitsAnyFootprint(cx, cz, 1.55)) continue;
          if (isNearAnySpawn(cx, cz, 5.8)) continue;
          if (field.slopeAt(cx, cz) >= 0.24) continue;
          if (placedCars.some(([px, pz]) => Math.hypot(cx - px, cz - pz) < 9.0)) continue;
          const yaw = Math.atan2(ux, uz) + (rnd() < 0.5 ? 0 : Math.PI);
          buildParkedCivilianCar(B, cx, field.heightAt(cx, cz), cz, yaw, spec.seed + placedCars.length * 73);
          placedCars.push([cx, cz]);
          propCount += 1;
        }
      }
    }
  }

  const clusterTarget = clamp(Math.round((spec.preset === "mountain_pass" ? 4 : 6) * (spec.sizeM / 160)), 3, 8);
  const placedClusters: Array<[number, number]> = [];
  for (const p of plazas) {
    if (placedClusters.length >= clusterTarget) break;
    for (let a = 0; a < 4 && placedClusters.length < clusterTarget; a += 1) {
      const ang = a * (Math.PI * 0.5) + 0.65;
      const ux = p.x + Math.cos(ang) * (p.r + 1.55);
      const uz = p.z + Math.sin(ang) * (p.r + 1.55);
      if (Math.abs(ux) > propMargin || Math.abs(uz) > propMargin) continue;
      if (field.isReserved(ux, uz, 1.25)) continue;
      if (isNearAnySpawn(ux, uz, 5.2)) continue;
      if (field.slopeAt(ux, uz) >= 0.32) continue;
      if (placedClusters.some(([px, pz]) => Math.hypot(ux - px, uz - pz) < 10)) continue;
      if (placedCars.some(([px, pz]) => Math.hypot(ux - px, uz - pz) < 4)) continue;
      buildStreetUtilityCluster(B, ux, field.heightAt(ux, uz), uz, ang + Math.PI, spec.seed + placedClusters.length * 41);
      placedClusters.push([ux, uz]);
      propCount += 1;
    }
  }
  for (const road of roads) {
    if (placedClusters.length >= clusterTarget) break;
    for (let i = 0; i < road.points.length - 1 && placedClusters.length < clusterTarget; i += 1) {
      const [ax, az] = road.points[i];
      const [bx, bz] = road.points[i + 1];
      const segLen = Math.hypot(bx - ax, bz - az);
      if (segLen < 10) continue;
      const uxDir = (bx - ax) / segLen;
      const uzDir = (bz - az) / segLen;
      const nx = -uzDir;
      const nz = uxDir;
      const side = (i + placedClusters.length) % 2 === 0 ? 1 : -1;
      const t = 0.25 + rnd() * 0.5;
      const ux = lerp(ax, bx, t) + nx * side * (road.widthM * 0.5 + 2.15);
      const uz = lerp(az, bz, t) + nz * side * (road.widthM * 0.5 + 2.15);
      if (Math.abs(ux) > propMargin || Math.abs(uz) > propMargin) continue;
      if (field.isReserved(ux, uz, 1.25)) continue;
      if (isNearAnySpawn(ux, uz, 5.2)) continue;
      if (field.slopeAt(ux, uz) >= 0.32) continue;
      if (placedClusters.some(([px, pz]) => Math.hypot(ux - px, uz - pz) < 10)) continue;
      if (placedCars.some(([px, pz]) => Math.hypot(ux - px, uz - pz) < 4)) continue;
      const yaw = Math.atan2(-nx * side, -nz * side);
      buildStreetUtilityCluster(B, ux, field.heightAt(ux, uz), uz, yaw, spec.seed + placedClusters.length * 41);
      placedClusters.push([ux, uz]);
      propCount += 1;
    }
  }

  // Roadside & courtyard-corner shrubs.
  const shrubAreaFactor = (spec.sizeM / 160) * (spec.sizeM / 160);
  const shrubTarget = Math.round((spec.preset === "town_canyon" ? 16 : 30) * Math.max(0.35, spec.vegetation) * shrubAreaFactor);
  const placedShrubs: Array<[number, number]> = [];
  const canPlaceShrub = (sx: number, sz: number, resPad: number, spawnPad: number): boolean => {
    if (Math.abs(sx) > halfExtent - 6 || Math.abs(sz) > halfExtent - 6) return false;
    if (field.isReserved(sx, sz, resPad)) return false;
    if (isNearAnySpawn(sx, sz, spawnPad)) return false;
    if (field.slopeAt(sx, sz) >= 0.45) return false;
    if (placedCars.some(([px, pz]) => Math.hypot(sx - px, sz - pz) < 2.6)) return false;
    if (placedClusters.some(([px, pz]) => Math.hypot(sx - px, sz - pz) < 2.2)) return false;
    if (placedShrubs.some(([px, pz]) => Math.hypot(sx - px, sz - pz) < 2.0)) return false;
    return true;
  };
  for (let i = 0; i < footprints.length && placedShrubs.length < shrubTarget; i += 2) {
    const fp = footprints[i];
    const c = Math.cos(fp.rot);
    const s = Math.sin(fp.rot);
    const lx = (i % 4 === 0 ? 1 : -1) * (fp.occHw + 1.15);
    const lz = fp.occOffsetZ + fp.occHd + 1.05;
    const sx = fp.x + lx * c + lz * s;
    const sz = fp.z - lx * s + lz * c;
    if (!canPlaceShrub(sx, sz, 0.85, 4.0)) continue;
    buildRoadsideShrub(B, sx, field.heightAt(sx, sz), sz, 0.78 + rnd() * 0.52, spec.seed + placedShrubs.length * 37);
    placedShrubs.push([sx, sz]);
    propCount += 1;
  }
  let shrubTries = 0;
  while (placedShrubs.length < shrubTarget && shrubTries < shrubTarget * 12) {
    shrubTries += 1;
    const road = roads[shrubTries % roads.length];
    const segIdx = Math.floor(rnd() * Math.max(1, road.points.length - 1));
    const [ax, az] = road.points[segIdx];
    const [bx, bz] = road.points[segIdx + 1];
    const segLen = Math.hypot(bx - ax, bz - az) || 1;
    const nx = -(bz - az) / segLen;
    const nz = (bx - ax) / segLen;
    const side = shrubTries % 2 === 0 ? 1 : -1;
    const distOut = road.widthM * 0.5 + 1.45 + rnd() * 4.2;
    const t = rnd();
    const sx = lerp(ax, bx, t) + nx * side * distOut;
    const sz = lerp(az, bz, t) + nz * side * distOut;
    if (!canPlaceShrub(sx, sz, 1.05, 4.2)) continue;
    buildRoadsideShrub(B, sx, field.heightAt(sx, sz), sz, 0.78 + rnd() * 0.52, spec.seed + placedShrubs.length * 37);
    placedShrubs.push([sx, sz]);
    propCount += 1;
  }

  // 3. Scatter trees and rock outcrops avoiding roads, plazas, and building footprints.
  const areaFactor = (spec.sizeM / 160) * (spec.sizeM / 160);
  const treeTarget = Math.round((spec.preset === "town_canyon" ? 18 : 42) * spec.vegetation * areaFactor);
  const rockTarget = Math.round((spec.preset === "mountain_pass" ? 36 : 14) * (0.4 + 0.6 * spec.relief) * areaFactor);

  const margin = halfExtent - 6;
  let tries = 0;
  while (treeCount < treeTarget && tries < treeTarget * 10) {
    tries += 1;
    const tx = (rnd() - 0.5) * 2 * margin;
    const tz = (rnd() - 0.5) * 2 * margin;
    if (field.isReserved(tx, tz, 2.6)) continue;
    const slope = field.slopeAt(tx, tz);
    if (slope > 0.55) continue;
    const ty = field.heightAt(tx, tz);
    const kind = spec.preset === "mountain_pass" || rnd() < 0.35 ? "conifer" : "broadleaf";
    const scale = 0.78 + rnd() * 0.52;
    buildTree(B, tx, ty, tz, kind, scale, spec.seed + tries * 13);
    treeCount += 1;
  }

  tries = 0;
  while (rockCount < rockTarget && tries < rockTarget * 10) {
    tries += 1;
    const rx = (rnd() - 0.5) * 2 * margin;
    const rz = (rnd() - 0.5) * 2 * margin;
    if (field.isReserved(rx, rz, 1.9)) continue;
    const ry = field.heightAt(rx, rz);
    const scale = 0.65 + rnd() * 1.45;
    buildFacetedRock(B, rx, ry, rz, scale, spec.seed + tries * 29);
    rockCount += 1;
  }

  // 4. Bake ground-contact / soffit / weathering vertex colors across merged architectural batches.
  applyBakedVertexShading(B, field.heightAt, field.wallShadeAt);

  const terrain = buildTerrainGridMesh(field, 128);
  const { rgba: groundSplatRgba, heightGray: groundHeightGray } = bakeGroundTextures(field, 1024);
  const batches = B.toBatchList();

  let triangleCount = terrain.triangleCount;
  for (const batch of batches) {
    triangleCount += batch.buffers.triangleCount;
  }

  const presetMeta = PROCEDURAL_PRESET_LIST.find((p) => p.id === spec.preset) ?? PROCEDURAL_PRESET_LIST[0];
  const centerY = field.heightAt(0, 0);
  const camDist = spec.sizeM * 0.42;
  const camHeight = centerY + spec.sizeM * 0.24;

  return {
    spec,
    tag: encodeProceduralTag(spec),
    label: `${presetMeta.label} · 种子 #${spec.seed}`,
    completionNote: `${presetMeta.summary}（${footprints.length} 栋建筑 · ${propCount} 处街景道具 · ${treeCount} 棵树 · ${rockCount} 处岩石 · ${(triangleCount / 1000).toFixed(1)}k 三角面）`,
    terrain,
    groundSplatRgba,
    groundHeightGray,
    textureSize: 1024,
    batches,
    stats: {
      buildingCount: footprints.length,
      treeCount,
      rockCount,
      propCount,
      triangleCount,
      drawCalls: 1 + batches.length,
      audit: field.auditLayout(),
    },
    spawnPoints: field.spawnPoints,
    footprints,
    roads: roads.map((r) => ({
      points: r.points.map(([rx, rz]): [number, number] => [rx, rz]),
      widthM: r.widthM,
    })),
    camera: {
      position: [camDist * 0.65, camHeight, camDist * 0.85],
      target: [0, centerY + 1.8, 0],
      fov: 45,
    },
  };
}
