/** 2.5D terrain & building heightfield for collision-free UAV trajectories and line-of-sight scoring. */

import type { SceneObstacleBox, TargetRegistryEntry, Vec3Tuple } from "./types";
import { clampNum } from "./types";

export type ObstacleHeightGrid = {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  cols: number;
  rows: number;
  cellSize: number;
  heights: Float32Array;
  groundY: number;
};

export type Triangle3D = [Vec3Tuple, Vec3Tuple, Vec3Tuple];

export type CreateObstacleGridInput = {
  bounds?: { minX: number; maxX: number; minZ: number; maxZ: number };
  baseGroundY?: number;
  groundSampler?: (x: number, z: number) => number;
  obstacleBoxes?: SceneObstacleBox[];
  triangles?: Triangle3D[];
  cellSize?: number;
};

export type LineOfSightResult = {
  clear: boolean;
  minClearance: number;
  blockedFraction: number;
};

export type StandoffArcPlan = {
  azimuthRad: number;
  radiusM: number;
  altitudeM: number;
  entryPos: Vec3Tuple;
  midPos: Vec3Tuple;
  exitPos: Vec3Tuple;
  losClear: boolean;
  losScore: number;
};

function splatPointMax(
  heights: Float32Array,
  minX: number,
  minZ: number,
  cellSize: number,
  cols: number,
  rows: number,
  x: number,
  z: number,
  y: number,
): void {
  const c = Math.max(0, Math.min(cols - 1, Math.round((x - minX) / cellSize)));
  const r = Math.max(0, Math.min(rows - 1, Math.round((z - minZ) / cellSize)));
  const idx = r * cols + c;
  if (y > heights[idx]) heights[idx] = y;
}

function splatTriangleMax(
  heights: Float32Array,
  minX: number,
  minZ: number,
  cellSize: number,
  cols: number,
  rows: number,
  tri: Triangle3D,
): void {
  const [a, b, c] = tri;
  splatPointMax(heights, minX, minZ, cellSize, cols, rows, a[0], a[2], a[1]);
  splatPointMax(heights, minX, minZ, cellSize, cols, rows, b[0], b[2], b[1]);
  splatPointMax(heights, minX, minZ, cellSize, cols, rows, c[0], c[2], c[1]);

  const triMinX = Math.min(a[0], b[0], c[0]);
  const triMaxX = Math.max(a[0], b[0], c[0]);
  const triMinZ = Math.min(a[2], b[2], c[2]);
  const triMaxZ = Math.max(a[2], b[2], c[2]);

  const c0 = Math.max(0, Math.floor((triMinX - minX) / cellSize));
  const c1 = Math.min(cols - 1, Math.ceil((triMaxX - minX) / cellSize));
  const r0 = Math.max(0, Math.floor((triMinZ - minZ) / cellSize));
  const r1 = Math.min(rows - 1, Math.ceil((triMaxZ - minZ) / cellSize));

  const denom = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
  if (Math.abs(denom) < 1e-6) {
    // Near-vertical wall face: sample along its top edge segments so tall slim walls still register.
    const maxY = Math.max(a[1], b[1], c[1]);
    const steps = Math.min(16, Math.max(2, Math.ceil(Math.hypot(triMaxX - triMinX, triMaxZ - triMinZ) / (cellSize * 0.5))));
    const topAB = a[1] >= b[1] && a[1] >= c[1] ? [a, b] : b[1] >= c[1] ? [b, c] : [c, a];
    for (let s = 0; s <= steps; s += 1) {
      const t = s / steps;
      const sx = topAB[0][0] + (topAB[1][0] - topAB[0][0]) * t;
      const sz = topAB[0][2] + (topAB[1][2] - topAB[0][2]) * t;
      splatPointMax(heights, minX, minZ, cellSize, cols, rows, sx, sz, maxY);
    }
    return;
  }

  for (let row = r0; row <= r1; row += 1) {
    const pz = minZ + row * cellSize;
    for (let col = c0; col <= c1; col += 1) {
      const px = minX + col * cellSize;
      const w1 = ((b[2] - c[2]) * (px - c[0]) + (c[0] - b[0]) * (pz - c[2])) / denom;
      const w2 = ((c[2] - a[2]) * (px - c[0]) + (a[0] - c[0]) * (pz - c[2])) / denom;
      const w3 = 1 - w1 - w2;
      if (w1 >= -0.08 && w2 >= -0.08 && w3 >= -0.08) {
        const uw1 = Math.max(0, w1);
        const uw2 = Math.max(0, w2);
        const uw3 = Math.max(0, w3);
        const norm = Math.max(1e-6, uw1 + uw2 + uw3);
        const y = (uw1 * a[1] + uw2 * b[1] + uw3 * c[1]) / norm;
        const idx = row * cols + col;
        if (y > heights[idx]) heights[idx] = y;
      }
    }
  }
}

function splatBoxMax(
  heights: Float32Array,
  minX: number,
  minZ: number,
  cellSize: number,
  cols: number,
  rows: number,
  box: SceneObstacleBox,
): void {
  const x0 = Math.min(box.min[0], box.max[0]);
  const x1 = Math.max(box.min[0], box.max[0]);
  const z0 = Math.min(box.min[2], box.max[2]);
  const z1 = Math.max(box.min[2], box.max[2]);
  const topY = Math.max(box.min[1], box.max[1]);

  const c0 = Math.max(0, Math.floor((x0 - minX) / cellSize));
  const c1 = Math.min(cols - 1, Math.ceil((x1 - minX) / cellSize));
  const r0 = Math.max(0, Math.floor((z0 - minZ) / cellSize));
  const r1 = Math.min(rows - 1, Math.ceil((z1 - minZ) / cellSize));
  for (let row = r0; row <= r1; row += 1) {
    for (let col = c0; col <= c1; col += 1) {
      const idx = row * cols + col;
      if (topY > heights[idx]) heights[idx] = topY;
    }
  }
}

export function createObstacleGrid(input: CreateObstacleGridInput): ObstacleHeightGrid {
  let minX = input.bounds?.minX ?? -120;
  let maxX = input.bounds?.maxX ?? 120;
  let minZ = input.bounds?.minZ ?? -120;
  let maxZ = input.bounds?.maxZ ?? 120;

  for (const box of input.obstacleBoxes ?? []) {
    minX = Math.min(minX, box.min[0] - 8);
    maxX = Math.max(maxX, box.max[0] + 8);
    minZ = Math.min(minZ, box.min[2] - 8);
    maxZ = Math.max(maxZ, box.max[2] + 8);
  }
  if (maxX - minX < 20) {
    minX -= 20;
    maxX += 20;
  }
  if (maxZ - minZ < 20) {
    minZ -= 20;
    maxZ += 20;
  }

  const maxSpan = Math.max(maxX - minX, maxZ - minZ);
  const rawCell = input.cellSize ?? 2.0;
  const cellSize = Math.max(rawCell, maxSpan / 155);
  const cols = Math.max(8, Math.ceil((maxX - minX) / cellSize) + 1);
  const rows = Math.max(8, Math.ceil((maxZ - minZ) / cellSize) + 1);
  const groundY = Number.isFinite(input.baseGroundY) ? Number(input.baseGroundY) : 0;
  const heights = new Float32Array(cols * rows);

  for (let r = 0; r < rows; r += 1) {
    const z = minZ + r * cellSize;
    for (let c = 0; c < cols; c += 1) {
      const x = minX + c * cellSize;
      heights[r * cols + c] = input.groundSampler ? input.groundSampler(x, z) : groundY;
    }
  }

  for (const box of input.obstacleBoxes ?? []) {
    splatBoxMax(heights, minX, minZ, cellSize, cols, rows, box);
  }
  for (const tri of input.triangles ?? []) {
    splatTriangleMax(heights, minX, minZ, cellSize, cols, rows, tri);
  }

  return { minX, maxX, minZ, maxZ, cols, rows, cellSize, heights, groundY };
}

/** Clamped bilinear interpolation of obstacle/terrain surface height at world (x, z). */
export function sampleSurfaceHeight(grid: ObstacleHeightGrid, x: number, z: number): number {
  const gx = clampNum((x - grid.minX) / grid.cellSize, 0, grid.cols - 1);
  const gz = clampNum((z - grid.minZ) / grid.cellSize, 0, grid.rows - 1);
  const c0 = Math.floor(gx);
  const r0 = Math.floor(gz);
  const c1 = Math.min(grid.cols - 1, c0 + 1);
  const r1 = Math.min(grid.rows - 1, r0 + 1);
  const tx = gx - c0;
  const tz = gz - r0;

  const h00 = grid.heights[r0 * grid.cols + c0];
  const h10 = grid.heights[r0 * grid.cols + c1];
  const h01 = grid.heights[r1 * grid.cols + c0];
  const h11 = grid.heights[r1 * grid.cols + c1];

  const top = h00 + (h10 - h00) * tx;
  const bot = h01 + (h11 - h01) * tx;
  return top + (bot - top) * tz;
}

/**
 * Dilated neighborhood max elevation plus mandatory vertical clearance margin.
 * Guarantees at least `clearance` meters above terrain ridges, roofs, and props within `safetyRadius`.
 */
export function sampleSafeAltitude(
  grid: ObstacleHeightGrid,
  x: number,
  z: number,
  safetyRadius = 5.5,
  clearance = 5.5,
): number {
  const bevelReach = 14.0;
  const searchRadius = Math.max(1, safetyRadius) + bevelReach;
  const radCells = Math.ceil(searchRadius / grid.cellSize);
  const cx = clampNum((x - grid.minX) / grid.cellSize, 0, grid.cols - 1);
  const cz = clampNum((z - grid.minZ) / grid.cellSize, 0, grid.rows - 1);
  const cCenter = Math.round(cx);
  const rCenter = Math.round(cz);
  const rOuterSq = searchRadius * searchRadius;

  let maxH = sampleSurfaceHeight(grid, x, z);
  const rMin = Math.max(0, rCenter - radCells);
  const rMax = Math.min(grid.rows - 1, rCenter + radCells);
  const cMin = Math.max(0, cCenter - radCells);
  const cMax = Math.min(grid.cols - 1, cCenter + radCells);

  for (let row = rMin; row <= rMax; row += 1) {
    const wz = grid.minZ + row * grid.cellSize;
    const dz = wz - z;
    for (let col = cMin; col <= cMax; col += 1) {
      const wx = grid.minX + col * cellSizeOrFallback(grid);
      const dx = wx - x;
      const distSq = dx * dx + dz * dz;
      if (distSq <= rOuterSq) {
        const dist = Math.sqrt(distSq);
        // 0.85-Lipschitz bevel outside safetyRadius removes vertical step cliffs around walls
        const eff = grid.heights[row * grid.cols + col] - 0.85 * Math.max(0, dist - safetyRadius);
        if (eff > maxH) maxH = eff;
      }
    }
  }
  return maxH + Math.max(5.0, clearance);
}

function cellSizeOrFallback(grid: ObstacleHeightGrid): number {
  return grid.cellSize > 0 ? grid.cellSize : 1;
}

/** Evaluate whether the ray from `fromPos` to `toPos` clears intervening roofs and ridges. */
export function evaluateLineOfSight(
  grid: ObstacleHeightGrid,
  fromPos: Vec3Tuple,
  toPos: Vec3Tuple,
  margin = 0.45,
): LineOfSightResult {
  const dx = toPos[0] - fromPos[0];
  const dy = toPos[1] - fromPos[1];
  const dz = toPos[2] - fromPos[2];
  const distXZ = Math.hypot(dx, dz);
  const steps = 28;
  let minClearance = Number.POSITIVE_INFINITY;
  let blockedCount = 0;
  let checkedCount = 0;

  for (let i = 1; i <= steps; i += 1) {
    const s = i / (steps + 1);
    const px = fromPos[0] + dx * s;
    const py = fromPos[1] + dy * s;
    const pz = fromPos[2] + dz * s;
    const remXZ = (1 - s) * distXZ;
    // Do not penalize the ground footprint right under the target itself.
    if (remXZ < 2.2 && py <= toPos[1] + 0.8) continue;

    checkedCount += 1;
    const surf = sampleSurfaceHeight(grid, px, pz);
    const clearance = py - (surf + margin);
    if (clearance < minClearance) minClearance = clearance;
    if (clearance < 0) blockedCount += 1;
  }

  if (checkedCount === 0) {
    return { clear: true, minClearance: 10, blockedFraction: 0 };
  }
  return {
    clear: blockedCount === 0,
    minClearance,
    blockedFraction: blockedCount / checkedCount,
  };
}

/**
 * Choose a collision-free and unoccluded Stage 2 standoff orbit arc around `target`.
 * Scores 16 candidate approach azimuths for clear LOS, terrain/roof clearance, and smooth turn alignment.
 */
export function findBestStandoffArc(
  grid: ObstacleHeightGrid,
  target: TargetRegistryEntry,
  approachFromPos: Vec3Tuple,
  minApproachAltitude: number,
): StandoffArcPlan {
  const targetSpan = Math.max(target.bbox_size[0], target.bbox_size[2], 3.0);
  const radiusM = clampNum(Math.max(minApproachAltitude * 1.35, targetSpan * 2.2, 18), 16, 46);
  const inDx = target.center_xyz[0] - approachFromPos[0];
  const inDz = target.center_xyz[2] - approachFromPos[2];
  const approachAzimuth = Math.atan2(inDz, inDx);
  const arcHalfSweep = (34 * Math.PI) / 180;
  const desiredBaseAlt = target.base_xyz[1] + Math.max(8, minApproachAltitude);

  let bestScore = Number.NEGATIVE_INFINITY;
  let bestPlan: StandoffArcPlan | null = null;

  const sampleArcPoint = (az: number, fixedAlt?: number): Vec3Tuple => {
    const px = target.center_xyz[0] + Math.cos(az) * radiusM;
    const pz = target.center_xyz[2] + Math.sin(az) * radiusM;
    const safeY = sampleSafeAltitude(grid, px, pz, 5.8, 5.8);
    const py = fixedAlt !== undefined ? Math.max(fixedAlt, safeY) : Math.max(desiredBaseAlt, safeY);
    return [px, py, pz];
  };

  for (let i = 0; i < 16; i += 1) {
    const azCenter = (i / 16) * Math.PI * 2;
    let arcConstAlt = desiredBaseAlt;
    for (let s = 0; s <= 28; s += 1) {
      const a = azCenter - arcHalfSweep - 0.08 + (s / 28) * (arcHalfSweep * 2 + 0.16);
      const px = target.center_xyz[0] + Math.cos(a) * radiusM;
      const pz = target.center_xyz[2] + Math.sin(a) * radiusM;
      arcConstAlt = Math.max(arcConstAlt, sampleSafeAltitude(grid, px, pz, 5.8, 5.8));
    }
    const entryPos = sampleArcPoint(azCenter - arcHalfSweep, arcConstAlt);
    const midPos = sampleArcPoint(azCenter, arcConstAlt);
    const exitPos = sampleArcPoint(azCenter + arcHalfSweep, arcConstAlt);

    const losEntry = evaluateLineOfSight(grid, entryPos, target.center_xyz);
    const losMid = evaluateLineOfSight(grid, midPos, target.center_xyz);
    const losExit = evaluateLineOfSight(grid, exitPos, target.center_xyz);

    const clearSum = (losEntry.clear ? 1 : 0) + (losMid.clear ? 1.5 : 0) + (losExit.clear ? 1 : 0);
    const blockPenalty = (losEntry.blockedFraction + losMid.blockedFraction * 1.5 + losExit.blockedFraction) * 18;
    const avgHeightDiff =
      (Math.abs(midPos[1] - desiredBaseAlt) +
        Math.abs(entryPos[1] - desiredBaseAlt) +
        Math.abs(exitPos[1] - desiredBaseAlt)) /
      3;

    // Prefer staying roughly on the side facing the incoming drone (+PI from incoming vector).
    const idealStandSide = approachAzimuth + Math.PI;
    const angDiff = Math.abs(Math.atan2(Math.sin(azCenter - idealStandSide), Math.cos(azCenter - idealStandSide)));
    const entryDist = Math.hypot(entryPos[0] - approachFromPos[0], entryPos[2] - approachFromPos[2]);

    const score = clearSum * 12 - blockPenalty - avgHeightDiff * 0.25 - angDiff * 1.6 - entryDist * 0.04;
    if (score > bestScore) {
      bestScore = score;
      bestPlan = {
        azimuthRad: azCenter,
        radiusM,
        altitudeM: Math.max(entryPos[1], midPos[1], exitPos[1]),
        entryPos,
        midPos,
        exitPos,
        losClear: losMid.clear && (losEntry.clear || losExit.clear),
        losScore: score,
      };
    }
  }

  return (
    bestPlan ?? {
      azimuthRad: approachAzimuth + Math.PI,
      radiusM,
      altitudeM: desiredBaseAlt + 6,
      entryPos: [target.center_xyz[0] - radiusM, desiredBaseAlt + 6, target.center_xyz[2]],
      midPos: [target.center_xyz[0], desiredBaseAlt + 6, target.center_xyz[2] - radiusM],
      exitPos: [target.center_xyz[0] + radiusM, desiredBaseAlt + 6, target.center_xyz[2]],
      losClear: true,
      losScore: 0,
    }
  );
}
