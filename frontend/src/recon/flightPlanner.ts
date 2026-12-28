/** Closed-loop UAV trajectory, collision-clearance, gimbal slew, and optical zoom planner. */

import {
  evaluateLineOfSight,
  findBestStandoffArc,
  sampleSafeAltitude,
  sampleSurfaceHeight,
  type ObstacleHeightGrid,
  type StandoffArcPlan,
} from "./obstacleField";
import type {
  PodDetection,
  QuatTuple,
  ReconFlightStage,
  ReconFramePose,
  ReconMissionConfig,
  TargetRegistryEntry,
  Vec3Tuple,
} from "./types";
import { clampNum, computeOpticalZoomRatio, normalizeReconConfig, worldToSimulatedGeo } from "./types";

export type PlannedPathSample = {
  pos: Vec3Tuple;
  s: number;
};

export type Stage1CruisePlan = {
  waypoints: Vec3Tuple[];
  samples: PlannedPathSample[];
  swathWidthM: number;
  laneSpacingM: number;
  totalDistanceM: number;
};

export type ReconController = {
  readonly cruisePlan: Stage1CruisePlan;
  readonly maxFrames: number;
  step(detections: PodDetection[]): ReconFramePose;
};

function v3Sub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function v3Add(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function v3Scale(a: Vec3Tuple, s: number): Vec3Tuple {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function v3Dot(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function v3Cross(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function v3Len(a: Vec3Tuple): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function v3Norm(a: Vec3Tuple): Vec3Tuple {
  const len = v3Len(a);
  if (len < 1e-8) return [0, 0, -1];
  return [a[0] / len, a[1] / len, a[2] / len];
}

function quinticSmoothstep(u: number): number {
  const t = clampNum(u, 0, 1);
  return t * t * t * (10 + t * (-15 + 6 * t));
}

/** Build a Three.js-compatible look quaternion aligning camera -Z with `forwardDir` and world +Y up. */
export function buildLookQuaternion(forwardDir: Vec3Tuple): QuatTuple {
  const f = v3Norm(forwardDir);
  const zAxis: Vec3Tuple = [-f[0], -f[1], -f[2]];
  let refUp: Vec3Tuple = [0, 1, 0];
  if (Math.abs(v3Dot(zAxis, refUp)) > 0.985) {
    refUp = [0, 0, 1];
  }
  const xAxis = v3Norm(v3Cross(refUp, zAxis));
  const yAxis = v3Cross(zAxis, xAxis);

  // Rotation matrix columns = [xAxis, yAxis, zAxis]
  const m00 = xAxis[0], m01 = yAxis[0], m02 = zAxis[0];
  const m10 = xAxis[1], m11 = yAxis[1], m12 = zAxis[1];
  const m20 = xAxis[2], m21 = yAxis[2], m22 = zAxis[2];
  const trace = m00 + m11 + m22;

  let qx: number, qy: number, qz: number, qw: number;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (m21 - m12) * s;
    qy = (m02 - m20) * s;
    qz = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const len = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / len, qy / len, qz / len, qw / len];
}

/** Rotate unit vector `cur` toward `target` by at most `maxStepRad`. */
function rotateDirectionLimited(cur: Vec3Tuple, target: Vec3Tuple, maxStepRad: number): Vec3Tuple {
  const a = v3Norm(cur);
  const b = v3Norm(target);
  const dot = clampNum(v3Dot(a, b), -1, 1);
  const angle = Math.acos(dot);
  if (angle < 1e-5) return b;
  const step = Math.min(angle, Math.max(1e-5, maxStepRad));
  const t = step / angle;
  const sinTotal = Math.sin(angle);
  if (sinTotal < 1e-5) return b;
  const wA = Math.sin((1 - t) * angle) / sinTotal;
  const wB = Math.sin(t * angle) / sinTotal;
  return v3Norm([a[0] * wA + b[0] * wB, a[1] * wA + b[1] * wB, a[2] * wA + b[2] * wB]);
}

function evalHermite(
  p0: Vec3Tuple,
  v0: Vec3Tuple,
  p1: Vec3Tuple,
  v1: Vec3Tuple,
  durationSec: number,
  uRaw: number,
): { pos: Vec3Tuple; vel: Vec3Tuple } {
  const u = clampNum(uRaw, 0, 1);
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;

  const dh00 = 6 * u2 - 6 * u;
  const dh10 = 3 * u2 - 4 * u + 1;
  const dh01 = -6 * u2 + 6 * u;
  const dh11 = 3 * u2 - 2 * u;
  const invD = 1 / Math.max(1e-4, durationSec);

  const pos: Vec3Tuple = [
    h00 * p0[0] + h10 * durationSec * v0[0] + h01 * p1[0] + h11 * durationSec * v1[0],
    h00 * p0[1] + h10 * durationSec * v0[1] + h01 * p1[1] + h11 * durationSec * v1[1],
    h00 * p0[2] + h10 * durationSec * v0[2] + h01 * p1[2] + h11 * durationSec * v1[2],
  ];
  const vel: Vec3Tuple = [
    (dh00 * p0[0] + dh01 * p1[0]) * invD + dh10 * v0[0] + dh11 * v1[0],
    (dh00 * p0[1] + dh01 * p1[1]) * invD + dh10 * v0[1] + dh11 * v1[1],
    (dh00 * p0[2] + dh01 * p1[2]) * invD + dh10 * v0[2] + dh11 * v1[2],
  ];
  return { pos, vel };
}

type HermiteSegment = {
  p0: Vec3Tuple;
  v0: Vec3Tuple;
  p1: Vec3Tuple;
  v1: Vec3Tuple;
  durationSec: number;
};

/** Build a C1 Hermite spline recursively split around tall obstacles so heightfield clearance holds smoothly everywhere. */
function buildObstacleSafeHermiteChain(
  p0: Vec3Tuple,
  v0: Vec3Tuple,
  p1: Vec3Tuple,
  v1: Vec3Tuple,
  durationSec: number,
  grid: ObstacleHeightGrid,
  depth = 0,
): HermiteSegment[] {
  const safeDuration = Math.max(0.35, durationSec);
  let worstU = -1;
  let worstDeficit = 0;
  let worstFloorY = 0;
  let worstXZ: [number, number] = [0, 0];

  for (let i = 1; i <= 40; i += 1) {
    const u = i / 41;
    const { pos } = evalHermite(p0, v0, p1, v1, safeDuration, u);
    const floorY = sampleSafeAltitude(grid, pos[0], pos[2], 5.8, 5.8);
    const deficit = floorY - pos[1];
    if (deficit > worstDeficit) {
      worstDeficit = deficit;
      worstU = u;
      worstFloorY = floorY;
      worstXZ = [pos[0], pos[2]];
    }
  }

  if (worstDeficit <= 0 || depth >= 3) {
    return [{ p0, v0, p1, v1, durationSec: safeDuration }];
  }

  const tMid = clampNum(worstU, 0.22, 0.78);
  const { vel: rawMidVel } = evalHermite(p0, v0, p1, v1, safeDuration, tMid);
  const midPos: Vec3Tuple = [worstXZ[0], worstFloorY + 2.4, worstXZ[1]];
  const midVel: Vec3Tuple = [rawMidVel[0], clampNum(rawMidVel[1], -4, 4), rawMidVel[2]];
  const d1 = Math.max(0.3, safeDuration * tMid);
  const d2 = Math.max(0.3, safeDuration * (1 - tMid));

  return [
    ...buildObstacleSafeHermiteChain(p0, v0, midPos, midVel, d1, grid, depth + 1),
    ...buildObstacleSafeHermiteChain(midPos, midVel, p1, v1, d2, grid, depth + 1),
  ];
}

function catmullRomPoint(p0: Vec3Tuple, p1: Vec3Tuple, p2: Vec3Tuple, p3: Vec3Tuple, t: number): Vec3Tuple {
  const t2 = t * t;
  const t3 = t2 * t;
  return [
    0.5 *
      (2 * p1[0] +
        (-p0[0] + p2[0]) * t +
        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
    0.5 *
      (2 * p1[1] +
        (-p0[1] + p2[1]) * t +
        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
    0.5 *
      (2 * p1[2] +
        (-p0[2] + p2[2]) * t +
        (2 * p0[2] - 5 * p1[2] + 4 * p2[2] - p3[2]) * t2 +
        (-p0[2] + 3 * p1[2] - 3 * p2[2] + p3[2]) * t3),
  ];
}

/** Resample an ordered control polyline through Catmull-Rom smoothing at uniform step length, clamping obstacle clearance. */
function buildSmoothSampledPath(
  rawPoints: Vec3Tuple[],
  grid: ObstacleHeightGrid,
  stepM = 2.0,
): PlannedPathSample[] {
  if (rawPoints.length === 0) return [];
  if (rawPoints.length === 1) return [{ pos: rawPoints[0], s: 0 }];

  const dense: Vec3Tuple[] = [];
  for (let i = 0; i < rawPoints.length - 1; i += 1) {
    const p0 = rawPoints[Math.max(0, i - 1)];
    const p1 = rawPoints[i];
    const p2 = rawPoints[i + 1];
    const p3 = rawPoints[Math.min(rawPoints.length - 1, i + 2)];
    const segLen = v3Len(v3Sub(p2, p1));
    const subSteps = Math.max(2, Math.ceil(segLen / 2.2));
    for (let s = 0; s < subSteps; s += 1) {
      dense.push(catmullRomPoint(p0, p1, p2, p3, s / subSteps));
    }
  }
  dense.push(rawPoints[rawPoints.length - 1]);

  // Uniform arc-length resampling
  const arcCum: number[] = [0];
  for (let i = 1; i < dense.length; i += 1) {
    arcCum.push(arcCum[i - 1] + v3Len(v3Sub(dense[i], dense[i - 1])));
  }
  const totalLen = arcCum[arcCum.length - 1];
  const sampleCount = Math.max(4, Math.ceil(totalLen / stepM));
  const samples: PlannedPathSample[] = [];
  let cursor = 0;
  for (let i = 0; i <= sampleCount; i += 1) {
    const targetS = (i / sampleCount) * totalLen;
    while (cursor < arcCum.length - 2 && arcCum[cursor + 1] < targetS) {
      cursor += 1;
    }
    const s0 = arcCum[cursor];
    const s1 = arcCum[cursor + 1];
    const u = s1 > s0 ? clampNum((targetS - s0) / (s1 - s0), 0, 1) : 0;
    const a = dense[cursor];
    const b = dense[Math.min(dense.length - 1, cursor + 1)];
    samples.push({
      pos: [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u],
      s: targetS,
    });
  }

  // Enforce dilated heightfield clearance floor, then smooth upward so ramps never spike abruptly.
  const floorY = samples.map((pt) => Math.max(pt.pos[1], sampleSafeAltitude(grid, pt.pos[0], pt.pos[2], 5.8, 5.6)));
  const smoothedY = [...floorY];
  for (let pass = 0; pass < 4; pass += 1) {
    for (let i = 1; i < smoothedY.length - 1; i += 1) {
      const avg = (smoothedY[i - 1] + smoothedY[i] * 2 + smoothedY[i + 1]) * 0.25;
      smoothedY[i] = Math.max(floorY[i], avg);
    }
  }
  for (let i = 0; i < samples.length; i += 1) {
    samples[i].pos = [samples[i].pos[0], smoothedY[i], samples[i].pos[2]];
  }
  return samples;
}

/**
 * Plan Stage 1 high-altitude trajectory (`area_sweep` zig-zag scan or `high_approach` oblique standoff dive).
 */
export function planStage1CruisePath(
  rawConfig: Partial<ReconMissionConfig> | ReconMissionConfig,
  targets: TargetRegistryEntry[],
  grid: ObstacleHeightGrid,
): Stage1CruisePlan {
  const config = normalizeReconConfig(rawConfig);
  const fovH = 2 * Math.atan((16 / 9) * Math.tan((config.fovWide * Math.PI) / 360));
  const swathWidthM = Math.max(18, 2 * config.cruiseAltitude * Math.tan(fovH / 2));
  // 34% sidelap between adjacent parallel sweep strips
  const laneSpacingM = clampNum(swathWidthM * 0.66, 16, 44);
  const bankMaxRad = (26 * Math.PI) / 180;
  const rTurnMin = (config.flightSpeed * config.flightSpeed) / (9.81 * Math.tan(bankMaxRad));

  const waypoints: Vec3Tuple[] = [];
  const sceneSpanX = Math.max(40, grid.maxX - grid.minX);
  const sceneSpanZ = Math.max(40, grid.maxZ - grid.minZ);
  const centerX = (grid.minX + grid.maxX) * 0.5;
  const centerZ = (grid.minZ + grid.maxZ) * 0.5;

  if (config.strategy === "high_approach") {
    const focus =
      (config.focusTargetId ? targets.find((t) => t.id === config.focusTargetId) : undefined) ?? targets[0];
    const targetPos: Vec3Tuple = focus
      ? focus.center_xyz
      : [centerX, grid.groundY + 1, centerZ];
    const targetBaseY = focus ? focus.base_xyz[1] : grid.groundY;

    const az = (config.approachAzimuthDeg * Math.PI) / 180;
    const dirToStart: Vec3Tuple = [Math.cos(az), 0, Math.sin(az)];
    const sideVec: Vec3Tuple = [-dirToStart[2], 0, dirToStart[0]];
    const standoffD = clampNum(config.cruiseAltitude * 1.65, 58, Math.min(120, Math.max(sceneSpanX, sceneSpanZ) * 0.52));

    const pStart: Vec3Tuple = [
      targetPos[0] + dirToStart[0] * standoffD + sideVec[0] * 14,
      targetBaseY + config.cruiseAltitude * 1.15,
      targetPos[2] + dirToStart[2] * standoffD + sideVec[2] * 14,
    ];
    const pMid1: Vec3Tuple = [
      targetPos[0] + dirToStart[0] * (standoffD * 0.62) + sideVec[0] * 11,
      targetBaseY + config.cruiseAltitude * 1.02,
      targetPos[2] + dirToStart[2] * (standoffD * 0.62) + sideVec[2] * 11,
    ];
    const pMid2: Vec3Tuple = [
      targetPos[0] + dirToStart[0] * (standoffD * 0.28) + sideVec[0] * 5,
      targetBaseY + config.cruiseAltitude * 0.88,
      targetPos[2] + dirToStart[2] * (standoffD * 0.28) + sideVec[2] * 5,
    ];
    const pPass: Vec3Tuple = [
      targetPos[0] - dirToStart[0] * 28,
      targetBaseY + config.cruiseAltitude * 0.85,
      targetPos[2] - dirToStart[2] * 28,
    ];
    waypoints.push(pStart, pMid1, pMid2, pPass);
  } else {
    // Area Sweep: boustrophedon ("之"字形) coverage across dispersed target bounding region
    let minX = centerX - 30;
    let maxX = centerX + 30;
    let minZ = centerZ - 28;
    let maxZ = centerZ + 28;
    let refGroundY = grid.groundY;

    if (targets.length > 0) {
      minX = Number.POSITIVE_INFINITY;
      maxX = Number.NEGATIVE_INFINITY;
      minZ = Number.POSITIVE_INFINITY;
      maxZ = Number.NEGATIVE_INFINITY;
      let ySum = 0;
      for (const t of targets) {
        minX = Math.min(minX, t.center_xyz[0]);
        maxX = Math.max(maxX, t.center_xyz[0]);
        minZ = Math.min(minZ, t.center_xyz[2]);
        maxZ = Math.max(maxZ, t.center_xyz[2]);
        ySum += t.base_xyz[1];
      }
      refGroundY = ySum / targets.length;
      minX -= 22;
      maxX += 22;
      minZ -= 26;
      maxZ += 26;
    }

    // Ensure sufficient AOI span so at least 2–3 distinct parallel sweep legs are always generated
    if (maxX - minX < laneSpacingM * 2.1) {
      const cx = (minX + maxX) * 0.5;
      const half = Math.max(laneSpacingM * 1.08, 32);
      minX = cx - half;
      maxX = cx + half;
    }
    if (maxZ - minZ < 52) {
      const cz = (minZ + maxZ) * 0.5;
      minZ = cz - 28;
      maxZ = cz + 28;
    }

    const spanX = maxX - minX;
    const laneCount = Math.max(3, Math.min(6, Math.round(spanX / laneSpacingM) + 1));
    const actualStep = spanX / Math.max(1, laneCount - 1);
    const cruiseY = refGroundY + config.cruiseAltitude;
    const turnRadius = Math.max(actualStep * 0.5, Math.min(rTurnMin, actualStep * 0.65));

    for (let i = 0; i < laneCount; i += 1) {
      const lx = minX + i * actualStep;
      const forward = i % 2 === 0;
      const zEntry = forward ? (i === 0 ? maxZ + 24 : maxZ) : minZ;
      const zExit = forward ? minZ : maxZ;
      waypoints.push([lx, cruiseY, zEntry]);
      waypoints.push([lx, cruiseY, (zEntry + zExit) * 0.5]);
      waypoints.push([lx, cruiseY, zExit]);

      if (i < laneCount - 1) {
        const nextX = minX + (i + 1) * actualStep;
        const turnDirZ = forward ? -1 : 1;
        const midX = (lx + nextX) * 0.5;
        const arcOut = Math.min(turnRadius, Math.max(8, actualStep * 0.52));
        waypoints.push([lx + (nextX - lx) * 0.18, cruiseY, zExit + turnDirZ * arcOut * 0.72]);
        waypoints.push([midX, cruiseY, zExit + turnDirZ * arcOut]);
        waypoints.push([lx + (nextX - lx) * 0.82, cruiseY, zExit + turnDirZ * arcOut * 0.72]);
      }
    }
  }

  const samples = buildSmoothSampledPath(waypoints, grid, 2.0);
  const totalDistanceM = samples.length > 0 ? samples[samples.length - 1].s : 0;
  return {
    waypoints,
    samples,
    swathWidthM: Math.round(swathWidthM * 10) / 10,
    laneSpacingM: Math.round(laneSpacingM * 10) / 10,
    totalDistanceM: Math.round(totalDistanceM * 10) / 10,
  };
}

function sampleStage1AtDistance(plan: Stage1CruisePlan, sQuery: number): { pos: Vec3Tuple; dir: Vec3Tuple; done: boolean } {
  const { samples, totalDistanceM } = plan;
  if (samples.length === 0) {
    return { pos: [0, 50, 0], dir: [0, 0, -1], done: true };
  }
  if (samples.length === 1 || totalDistanceM <= 1e-4) {
    return { pos: samples[0].pos, dir: [0, 0, -1], done: true };
  }
  const done = sQuery >= totalDistanceM;
  const s = clampNum(sQuery, 0, totalDistanceM);
  let lo = 0;
  let hi = samples.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].s <= s) lo = mid;
    else hi = mid;
  }
  const a = samples[lo];
  const b = samples[hi];
  const span = Math.max(1e-5, b.s - a.s);
  const u = clampNum((s - a.s) / span, 0, 1);
  const pos: Vec3Tuple = [
    a.pos[0] + (b.pos[0] - a.pos[0]) * u,
    a.pos[1] + (b.pos[1] - a.pos[1]) * u,
    a.pos[2] + (b.pos[2] - a.pos[2]) * u,
  ];
  const dir = v3Norm(v3Sub(b.pos, a.pos));
  return { pos, dir, done };
}

/**
 * Create a closed-loop fixed-timestep UAV + gimbal flight controller driven by live pod detections.
 * Starts in Stage 1 high-altitude cruise with wide FOV, locks onto detected uninspected targets cleanly
 * into Stage 2 LOS standoff descent/orbit + smooth optical zoom, and returns smooth kinematics every frame.
 */
export function createReconController(
  rawConfig: Partial<ReconMissionConfig> | ReconMissionConfig,
  targets: TargetRegistryEntry[],
  grid: ObstacleHeightGrid,
): ReconController {
  const config = normalizeReconConfig(rawConfig);
  const dt = 1 / config.fps;
  const cruisePlan = planStage1CruisePath(config, targets, grid);
  const maxFrames = Math.round(config.fps * 16);
  const maxStage2Targets = Math.min(targets.length, config.strategy === "high_approach" ? 2 : 3);

  let frameIndex = 0;
  let stage: ReconFlightStage = "STAGE1_CRUISE";
  let cruiseS = 0;
  const initPose = sampleStage1AtDistance(cruisePlan, 0);
  let uavPos: Vec3Tuple = [...initPose.pos];
  let uavVel: Vec3Tuple = v3Scale(initPose.dir, config.flightSpeed);

  const initialHoriz = v3Norm([initPose.dir[0], 0, initPose.dir[2]]);
  // Stage 1 wide search depression: ~36 deg downward ahead of airframe
  let gimbalDir: Vec3Tuple = v3Norm([initialHoriz[0] * 0.809, -0.588, initialHoriz[2] * 0.809]);
  let fovDeg = config.fovWide;
  let smoothRollDeg = 0;
  let smoothPitchDeg = 0;
  let prevHeadingRad = Math.atan2(uavVel[0], -uavVel[2]);

  const inspectedIds = new Set<string>();
  let lockedTarget: TargetRegistryEntry | null = null;
  let activeArc: StandoffArcPlan | null = null;
  let hermiteQueue: HermiteSegment[] = [];
  let hermiteIdx = 0;
  let hermiteElapsed = 0;
  let orbitElapsed = 0;
  let orbitDurationSec = 2.4;
  let orbitDirection = 1;
  let egressFrames = 0;
  let stage1ElapsedInPhase = 0;
  let usedFallbackPass = false;
  let missionFinished = false;
  let approachFovStart = config.fovWide;
  let approachTotalDur = 1.8;
  let approachElapsed = 0;

  function beginApproachToTarget(target: TargetRegistryEntry, isFallback = false): void {
    lockedTarget = target;
    stage = "STAGE2_APPROACH";
    usedFallbackPass = usedFallbackPass || isFallback;
    activeArc = findBestStandoffArc(grid, target, uavPos, config.minApproachAltitude);

    const orbitSpeed = clampNum(config.flightSpeed * 0.65, 7, 13.5);
    const arcHalfSweep = (34 * Math.PI) / 180;
    const entryAz = activeArc.azimuthRad - arcHalfSweep;
    const exitAz = activeArc.azimuthRad + arcHalfSweep;
    const dEntry = v3Len(v3Sub(uavPos, activeArc.entryPos));
    const dExit = v3Len(v3Sub(uavPos, activeArc.exitPos));

    // Enter from whichever end of the LOS standoff arc connects cleanly without reversing course
    orbitDirection = dEntry <= dExit ? 1 : -1;
    const chosenEntry = orbitDirection === 1 ? activeArc.entryPos : activeArc.exitPos;
    const chosenStartAz = orbitDirection === 1 ? entryAz : exitAz;

    const entryTangent: Vec3Tuple = [
      -Math.sin(chosenStartAz) * orbitDirection * orbitSpeed,
      0,
      Math.cos(chosenStartAz) * orbitDirection * orbitSpeed,
    ];

    const dist = v3Len(v3Sub(chosenEntry, uavPos));
    approachTotalDur = clampNum(dist / (config.flightSpeed * 0.82), 1.35, 6.5);
    approachElapsed = 0;
    approachFovStart = fovDeg;

    hermiteQueue = buildObstacleSafeHermiteChain(uavPos, uavVel, chosenEntry, entryTangent, approachTotalDur, grid);
    hermiteIdx = 0;
    hermiteElapsed = 0;
  }

  function advanceAlongActiveHermite(dtStep: number): { pos: Vec3Tuple; vel: Vec3Tuple; done: boolean } {
    if (!hermiteQueue[hermiteIdx]) return { pos: uavPos, vel: uavVel, done: true };
    hermiteElapsed += dtStep;
    while (hermiteIdx < hermiteQueue.length - 1 && hermiteElapsed >= hermiteQueue[hermiteIdx].durationSec) {
      hermiteElapsed -= hermiteQueue[hermiteIdx].durationSec;
      hermiteIdx += 1;
    }
    const curSeg = hermiteQueue[hermiteIdx];
    if (hermiteElapsed >= curSeg.durationSec && hermiteIdx === hermiteQueue.length - 1) {
      return { pos: curSeg.p1, vel: curSeg.v1, done: true };
    }
    const res = evalHermite(curSeg.p0, curSeg.v0, curSeg.p1, curSeg.v1, curSeg.durationSec, hermiteElapsed / curSeg.durationSec);
    return { pos: res.pos, vel: res.vel, done: false };
  }

  function startOrbit(): void {
    stage = "STAGE2_ORBIT";
    orbitElapsed = 0;
    orbitDurationSec = targets.length > 1 ? 2.15 : 2.75;
  }

  function returnToCruiseOrFinish(): void {
    lockedTarget = null;
    if (inspectedIds.size >= maxStage2Targets) {
      stage = "STAGE1_RESUME";
      egressFrames = 0;
      const climbTarget: Vec3Tuple = [
        uavPos[0] + v3Norm(uavVel)[0] * (config.flightSpeed * 1.4),
        Math.max(uavPos[1] + 8, sampleSafeAltitude(grid, uavPos[0], uavPos[2], 5.6, 5.6) + 12),
        uavPos[2] + v3Norm(uavVel)[2] * (config.flightSpeed * 1.4),
      ];
      const climbVel = v3Scale(v3Norm(v3Sub(climbTarget, uavPos)), config.flightSpeed * 0.9);
      const climbDur = Math.max(1.25, v3Len(v3Sub(climbTarget, uavPos)) / (config.flightSpeed * 0.85));
      hermiteQueue = buildObstacleSafeHermiteChain(uavPos, uavVel, climbTarget, climbVel, climbDur, grid);
      hermiteIdx = 0;
      hermiteElapsed = 0;
      return;
    }

    // Rejoin Stage 1 cruise smoothly ahead of current cruise progress
    stage = "STAGE1_RESUME";
    cruiseS = Math.min(cruisePlan.totalDistanceM * 0.92, cruiseS + 14);
    const resumeSample = sampleStage1AtDistance(cruisePlan, cruiseS);
    const resumeDist = v3Len(v3Sub(resumeSample.pos, uavPos));
    const resumeDur = clampNum(resumeDist / (config.flightSpeed * 0.82), 1.2, 5.0);
    hermiteQueue = buildObstacleSafeHermiteChain(
      uavPos,
      uavVel,
      resumeSample.pos,
      v3Scale(resumeSample.dir, config.flightSpeed),
      resumeDur,
      grid,
    );
    hermiteIdx = 0;
    hermiteElapsed = 0;
  }

  function pickNextDetectedTarget(detections: PodDetection[]): TargetRegistryEntry | null {
    const candidates = detections.filter(
      (d) => !inspectedIds.has(d.targetId) && d.visiblePixels >= 16 && d.occlusionRatio <= 0.78,
    );
    if (!candidates.length) return null;
    if (config.focusTargetId) {
      const focused = candidates.find((c) => c.targetId === config.focusTargetId);
      if (focused) return targets.find((t) => t.id === focused.targetId) ?? null;
    }
    const first = candidates[0];
    return targets.find((t) => t.id === first.targetId) ?? null;
  }

  return {
    cruisePlan,
    maxFrames,
    step(detections: PodDetection[]): ReconFramePose {
      const timeSec = Math.round((frameIndex / config.fps) * 1000) / 1000;
      const prevVel = [...uavVel] as Vec3Tuple;

      if (frameIndex > 0) {
        if (stage === "STAGE1_CRUISE") {
          stage1ElapsedInPhase += dt;
          cruiseS += config.flightSpeed * dt;
          const next = sampleStage1AtDistance(cruisePlan, cruiseS);
          const vel = v3Scale(v3Sub(next.pos, uavPos), 1 / dt);
          uavPos = next.pos;
          uavVel = v3Len(vel) > 0.5 ? vel : v3Scale(next.dir, config.flightSpeed);

          // Closed-loop Stage 1 -> Stage 2 trigger from live pod detections after initial search window
          const minSearchHold = inspectedIds.size === 0 ? 1.45 : 0.65;
          if (stage1ElapsedInPhase >= minSearchHold && inspectedIds.size < maxStage2Targets) {
            const detected = pickNextDetectedTarget(detections);
            if (detected) {
              beginApproachToTarget(detected, false);
            }
          }

          if (stage === "STAGE1_CRUISE" && next.done) {
            // Fallback inspection ONLY if an uninspected target stayed occluded throughout Stage 1 sweep
            const remaining = targets.find((t) => !inspectedIds.has(t.id));
            if (remaining && inspectedIds.size < maxStage2Targets) {
              beginApproachToTarget(remaining, true);
            } else {
              missionFinished = true;
            }
          }
        } else if (stage === "STAGE2_APPROACH") {
          approachElapsed += dt;
          const stepped = advanceAlongActiveHermite(dt);
          uavPos = stepped.pos;
          uavVel = stepped.vel;
          if (stepped.done) {
            startOrbit();
          }
        } else if (stage === "STAGE2_ORBIT" && lockedTarget && activeArc) {
          orbitElapsed += dt;
          const arcHalfSweep = (34 * Math.PI) / 180;
          const u = clampNum(orbitElapsed / orbitDurationSec, 0, 1);
          const theta =
            orbitDirection === 1
              ? activeArc.azimuthRad - arcHalfSweep + u * (arcHalfSweep * 2)
              : activeArc.azimuthRad + arcHalfSweep - u * (arcHalfSweep * 2);
          const prevPos = uavPos;
          const px = lockedTarget.center_xyz[0] + Math.cos(theta) * activeArc.radiusM;
          const pz = lockedTarget.center_xyz[2] + Math.sin(theta) * activeArc.radiusM;
          const desiredAlt = Math.max(
            lockedTarget.base_xyz[1] + Math.max(8, config.minApproachAltitude),
            sampleSafeAltitude(grid, px, pz, 5.5, 5.6),
          );
          const smoothAlt = prevPos[1] + clampNum(desiredAlt - prevPos[1], -8 * dt, 8 * dt);
          uavPos = [px, Math.max(smoothAlt, sampleSafeAltitude(grid, px, pz, 5.5, 5.5)), pz];
          const omega = ((arcHalfSweep * 2) / orbitDurationSec) * orbitDirection;
          uavVel = [-Math.sin(theta) * activeArc.radiusM * omega, (uavPos[1] - prevPos[1]) / dt, Math.cos(theta) * activeArc.radiusM * omega];

          if (orbitElapsed >= orbitDurationSec) {
            inspectedIds.add(lockedTarget.id);
            const nextDetected =
              inspectedIds.size < maxStage2Targets ? pickNextDetectedTarget(detections) : null;
            if (nextDetected) {
              beginApproachToTarget(nextDetected, false);
            } else {
              returnToCruiseOrFinish();
            }
          }
        } else if (stage === "STAGE1_RESUME") {
          const stepped = advanceAlongActiveHermite(dt);
          uavPos = stepped.pos;
          uavVel = stepped.vel;

          if (inspectedIds.size >= maxStage2Targets) {
            egressFrames += 1;
            if (stepped.done || egressFrames >= Math.round(config.fps * 1.15)) {
              missionFinished = true;
            }
          } else if (stepped.done) {
            stage = "STAGE1_CRUISE";
            stage1ElapsedInPhase = 0;
          }
        }
      }

      // Hard safety floor enforcement on final position
      const safeMinY = sampleSafeAltitude(grid, uavPos[0], uavPos[2], 5.0, 5.25);
      if (uavPos[1] < safeMinY) {
        uavPos = [uavPos[0], safeMinY, uavPos[2]];
      }

      // Smooth attitude kinematics (heading, pitch, coordinated roll)
      const speedH = Math.hypot(uavVel[0], uavVel[2]);
      const headingRad = speedH > 0.4 ? Math.atan2(uavVel[0], -uavVel[2]) : prevHeadingRad;
      const dHeading = Math.atan2(Math.sin(headingRad - prevHeadingRad), Math.cos(headingRad - prevHeadingRad));
      prevHeadingRad += dHeading;
      const headingDeg = ((headingRad * 180) / Math.PI + 360) % 360;

      const acc = v3Scale(v3Sub(uavVel, prevVel), 1 / dt);
      const horizDir: Vec3Tuple = speedH > 0.25 ? [uavVel[0] / speedH, 0, uavVel[2] / speedH] : initialHoriz;
      const rightDir: Vec3Tuple = [-horizDir[2], 0, horizDir[0]];
      const aLat = v3Dot(acc, rightDir);
      const targetRollDeg = clampNum((Math.atan2(aLat, 9.81) * 180) / Math.PI, -26, 26);
      const targetPitchDeg = clampNum((Math.atan2(uavVel[1], Math.max(1.5, speedH)) * 180) / Math.PI, -20, 20);
      const alphaAtt = 1 - Math.exp(-7.0 * dt);
      smoothRollDeg += (targetRollDeg - smoothRollDeg) * alphaAtt;
      smoothPitchDeg += (targetPitchDeg - smoothPitchDeg) * alphaAtt;

      // Smooth gimbal slew & optical zoom trajectory
      let desiredLookAt: Vec3Tuple;
      let desiredLookVec: Vec3Tuple;
      let desiredFov = config.fovWide;

      if (lockedTarget && (stage === "STAGE2_APPROACH" || stage === "STAGE2_ORBIT")) {
        desiredLookAt = [...lockedTarget.center_xyz];
        desiredLookVec = v3Norm(v3Sub(desiredLookAt, uavPos));
        const slant = Math.max(4, v3Len(v3Sub(desiredLookAt, uavPos)));
        const tSpan = Math.max(lockedTarget.bbox_size[1], lockedTarget.bbox_size[0] * 0.55, 2.2);
        // Frame target at ~24%–32% of vertical frame height cleanly bounded by [fovZoom, fovWide * 0.65]
        const frameTargetFov = (2 * Math.atan((tSpan * 2.15) / slant) * 180) / Math.PI;
        const zoomTarget = Math.max(config.fovZoom, Math.min(config.fovWide - 8, Math.min(config.fovZoom * 1.25, frameTargetFov)));
        if (stage === "STAGE2_APPROACH") {
          const uZoom = quinticSmoothstep(clampNum(approachElapsed / Math.max(0.5, approachTotalDur), 0, 1));
          desiredFov = approachFovStart + (zoomTarget - approachFovStart) * uZoom;
        } else {
          desiredFov = zoomTarget;
        }
      } else {
        // Stage 1 forward-downward wide scan along velocity track (look ~36 deg down onto ground plane)
        const forwardGroundDist = clampNum(config.cruiseAltitude * 1.25, 34, 85);
        const surfAhead = sampleSurfaceHeight(
          grid,
          uavPos[0] + horizDir[0] * forwardGroundDist,
          uavPos[2] + horizDir[2] * forwardGroundDist,
        );
        desiredLookAt = [
          uavPos[0] + horizDir[0] * forwardGroundDist,
          surfAhead + 0.8,
          uavPos[2] + horizDir[2] * forwardGroundDist,
        ];
        desiredLookVec = v3Norm(v3Sub(desiredLookAt, uavPos));
        desiredFov = config.fovWide;
      }

      const maxGimbalStepRad = ((48 * Math.PI) / 180) * dt;
      gimbalDir = rotateDirectionLimited(gimbalDir, desiredLookVec, maxGimbalStepRad);

      const maxFovStep = 34 * dt;
      const fovDelta = clampNum(desiredFov - fovDeg, -maxFovStep, maxFovStep);
      fovDeg = clampNum(fovDeg + fovDelta, config.fovZoom, config.fovWide);

      // Compute exact look-at point along smoothed gimbalDir onto local terrain distance
      const slantRangeM = lockedTarget
        ? Math.round(v3Len(v3Sub(lockedTarget.center_xyz, uavPos)) * 10) / 10
        : null;
      const lookDist = slantRangeM ?? clampNum(Math.abs(uavPos[1] - grid.groundY) / Math.max(0.25, -gimbalDir[1]), 25, 130);
      const effectiveLookAt: Vec3Tuple = v3Add(uavPos, v3Scale(gimbalDir, lookDist));

      const gimbalQuat = buildLookQuaternion(gimbalDir);
      const gHoriz = Math.hypot(gimbalDir[0], gimbalDir[2]);
      const gYawDeg = ((Math.atan2(gimbalDir[0], -gimbalDir[2]) * 180) / Math.PI + 360) % 360;
      const gPitchDeg = Math.round(((Math.atan2(gimbalDir[1], Math.max(1e-4, gHoriz)) * 180) / Math.PI) * 10) / 10;

      const surfaceY = sampleSurfaceHeight(grid, uavPos[0], uavPos[2]);
      const clearanceM = Math.round((uavPos[1] - surfaceY) * 100) / 100;
      const geo = worldToSimulatedGeo(uavPos[0], uavPos[1], uavPos[2]);

      const pose: ReconFramePose = {
        frameIndex,
        timeSec,
        stage,
        uavPos: [...uavPos],
        uavVel: [...uavVel],
        uavAttitudeDeg: {
          heading: Math.round(headingDeg * 10) / 10,
          pitch: Math.round(smoothPitchDeg * 10) / 10,
          roll: Math.round(smoothRollDeg * 10) / 10,
        },
        uavGeo: {
          lat: geo.lat,
          lon: geo.lon,
          alt_m: geo.alt_m,
          agl_m: Math.round((uavPos[1] - grid.groundY) * 10) / 10,
        },
        groundClearanceM: clearanceM,
        gimbalLookAt: effectiveLookAt,
        gimbalDir: [...gimbalDir],
        gimbalQuat,
        gimbalAnglesDeg: {
          yaw: Math.round(gYawDeg * 10) / 10,
          pitch: gPitchDeg,
        },
        fovDeg: Math.round(fovDeg * 100) / 100,
        zoomRatio: computeOpticalZoomRatio(config.fovWide, fovDeg),
        lockedTargetId: lockedTarget?.id ?? null,
        lockedCallsign: lockedTarget?.callsign ?? null,
        slantRangeM,
        finished: missionFinished || frameIndex >= maxFrames - 1,
        usedFallbackPass,
      };

      frameIndex += 1;
      return pose;
    },
  };
}
