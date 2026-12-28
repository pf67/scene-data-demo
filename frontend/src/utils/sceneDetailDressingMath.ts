/** Pure road topology extraction, obstacle clearance checking, boundary clipping planes, and traffic kinematics. */

export type RoadStation = {
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  width: number;
  s: number;
};

export type RoadSpine = {
  stations: RoadStation[];
  totalLength: number;
  avgWidth: number;
};

export type AabbXZ = {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  maxY?: number;
};

export type ClipPlaneSpec = {
  nx: number;
  ny: number;
  nz: number;
  constant: number;
};

export type CurbsidePropKind =
  | "streetlamp"
  | "convex_mirror"
  | "traffic_sign"
  | "utility_box"
  | "trash_bin"
  | "bollard_pair"
  | "planter_shrub"
  | "manhole";

export type PlannedCurbsideProp = {
  kind: CurbsidePropKind;
  spineIndex: number;
  s: number;
  side: -1 | 1;
  x: number;
  y: number;
  z: number;
  yaw: number;
  variant: number;
  scale: number;
};

export type PlannedCrosswalk = {
  spineIndex: number;
  s: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  width: number;
  stripeCount: number;
  stripeLength: number;
};

export type PlannedRooftopProp = {
  kind: "ac_unit" | "vent_stack";
  x: number;
  y: number;
  z: number;
  yaw: number;
  scale: number;
};

export type TrafficObstacle = {
  x: number;
  z: number;
  radius: number;
};

export type TrafficAgentState = {
  spineIndex: number;
  s: number;
  dir: -1 | 1;
  laneOffset: number;
  speed: number;
  colorIndex: number;
  bodyStyle: "sedan" | "hatch" | "van";
  phase: number;
  paused: boolean;
  yieldAlpha: number;
};

function seeded01(idx: number, salt: number): number {
  const x = Math.sin((idx + 1) * 12.9898 + salt * 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function median(values: number[]): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid];
}

function finalizeStations(
  raw: Array<{ x: number; y: number; z: number; width: number }>,
): RoadSpine | null {
  if (raw.length < 2) return null;

  // Deduplicate near-identical consecutive centers.
  const pts: Array<{ x: number; y: number; z: number; width: number }> = [raw[0]];
  for (let i = 1; i < raw.length; i += 1) {
    const prev = pts[pts.length - 1];
    const d = Math.hypot(raw[i].x - prev.x, raw[i].z - prev.z);
    if (d >= 0.35) pts.push(raw[i]);
  }
  if (pts.length < 2) return null;

  const stations: RoadStation[] = [];
  let s = 0;
  let widthSum = 0;
  for (let i = 0; i < pts.length; i += 1) {
    const p = pts[i];
    if (i > 0) {
      s += Math.hypot(p.x - pts[i - 1].x, p.z - pts[i - 1].z);
    }
    const a = pts[Math.max(0, i - 1)];
    const b = pts[Math.min(pts.length - 1, i + 1)];
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    const len = Math.hypot(dx, dz);
    if (len > 1e-6) {
      dx /= len;
      dz /= len;
    } else {
      dx = 1;
      dz = 0;
    }
    stations.push({
      x: p.x,
      y: p.y,
      z: p.z,
      tx: dx,
      tz: dz,
      nx: -dz,
      nz: dx,
      width: p.width,
      s,
    });
    widthSum += p.width;
  }

  if (s < 10) return null;
  return {
    stations,
    totalLength: s,
    avgWidth: widthSum / stations.length,
  };
}

function evaluatePairLayout(
  worldPositions: ArrayLike<number>,
  splitRail: boolean,
  minWidth: number,
  maxWidth: number,
): { pairs: Array<{ x: number; y: number; z: number; width: number }>; score: number } {
  const vertexCount = Math.floor(worldPositions.length / 3);
  const pairCount = Math.floor(vertexCount / 2);
  if (pairCount < 2) return { pairs: [], score: Number.POSITIVE_INFINITY };

  const pairs: Array<{ x: number; y: number; z: number; width: number }> = [];
  const widths: number[] = [];
  for (let i = 0; i < pairCount; i += 1) {
    const ia = (splitRail ? i : i * 2) * 3;
    const ib = (splitRail ? i + pairCount : i * 2 + 1) * 3;
    const ax = worldPositions[ia];
    const ay = worldPositions[ia + 1];
    const az = worldPositions[ia + 2];
    const bx = worldPositions[ib];
    const by = worldPositions[ib + 1];
    const bz = worldPositions[ib + 2];
    const w = Math.hypot(bx - ax, bz - az);
    if (!Number.isFinite(w) || w < 0.5) continue;
    widths.push(w);
    pairs.push({
      x: (ax + bx) * 0.5,
      y: (ay + by) * 0.5,
      z: (az + bz) * 0.5,
      width: w,
    });
  }

  if (pairs.length < 2) return { pairs: [], score: Number.POSITIVE_INFINITY };
  const medW = median(widths);
  if (medW < minWidth || medW > maxWidth) return { pairs: [], score: Number.POSITIVE_INFINITY };

  const maxW = Math.max(...widths);
  const steps: number[] = [];
  for (let i = 1; i < pairs.length; i += 1) {
    steps.push(Math.hypot(pairs[i].x - pairs[i - 1].x, pairs[i].z - pairs[i - 1].z));
  }
  const medStep = Math.max(0.1, median(steps));
  const maxStep = steps.length ? Math.max(...steps) : medStep;
  const widthPenalty = maxW / Math.max(0.5, medW);
  const stepPenalty = maxStep / medStep;
  return {
    pairs,
    score: widthPenalty + stepPenalty,
  };
}

/**
 * Extract a centerline RoadSpine from either split-rail `(i, i + N)` vertices
 * (Blender carriageway loft) or interleaved `(2*i, 2*i + 1)` ribbon vertices.
 */
export function extractRoadSpineFromStripVertices(
  worldPositions: ArrayLike<number>,
  minWidth = 2.5,
  maxWidth = 30,
): RoadSpine | null {
  const vertexCount = Math.floor(worldPositions.length / 3);
  if (vertexCount < 4) return null;

  const splitCandidate = evaluatePairLayout(worldPositions, true, minWidth, maxWidth);
  const interCandidate = evaluatePairLayout(worldPositions, false, minWidth, maxWidth);

  const chosen =
    splitCandidate.score <= interCandidate.score ? splitCandidate.pairs : interCandidate.pairs;
  if (chosen.length < 2) return null;
  const filtered = chosen.filter((p) => p.width >= minWidth * 0.65 && p.width <= maxWidth * 1.15);
  return finalizeStations(filtered);
}

/** Build a RoadSpine from a procedural road polyline and uniform road width. */
export function buildRoadSpineFromPolyline(
  points: ReadonlyArray<{ x: number; y: number; z: number }>,
  width: number,
): RoadSpine | null {
  if (points.length < 2 || !Number.isFinite(width) || width < 2) return null;
  const raw = points.map((p) => ({ x: p.x, y: p.y, z: p.z, width }));
  return finalizeStations(raw);
}

/** Sample interpolated position, tangent, right-hand normal, and width at arc length s. */
export function sampleRoadSpine(spine: RoadSpine, sInput: number): RoadStation {
  const { stations, totalLength } = spine;
  if (stations.length === 0) {
    return { x: 0, y: 0, z: 0, tx: 1, tz: 0, nx: 0, nz: 1, width: 6, s: 0 };
  }
  if (stations.length === 1 || totalLength <= 1e-6) {
    return { ...stations[0] };
  }
  const s = Math.max(0, Math.min(totalLength, sInput));

  let lo = 0;
  let hi = stations.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (stations[mid].s <= s) lo = mid;
    else hi = mid;
  }

  const a = stations[lo];
  const b = stations[hi];
  const span = Math.max(1e-6, b.s - a.s);
  const t = Math.max(0, Math.min(1, (s - a.s) / span));

  let tx = a.tx + (b.tx - a.tx) * t;
  let tz = a.tz + (b.tz - a.tz) * t;
  const tLen = Math.hypot(tx, tz);
  if (tLen > 1e-6) {
    tx /= tLen;
    tz /= tLen;
  } else {
    tx = a.tx;
    tz = a.tz;
  }

  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
    tx,
    tz,
    nx: -tz,
    nz: tx,
    width: a.width + (b.width - a.width) * t,
    s,
  };
}

export function isPointClearOfBoxes(
  x: number,
  z: number,
  radius: number,
  boxes: ReadonlyArray<AabbXZ>,
): boolean {
  for (let i = 0; i < boxes.length; i += 1) {
    const b = boxes[i];
    if (x + radius > b.minX && x - radius < b.maxX && z + radius > b.minZ && z - radius < b.maxZ) {
      return false;
    }
  }
  return true;
}

/** Cluster scattered 3D points into tight individual XZ bounding boxes using a cell grid + flood merge. */
export function clusterPointsToAabbs(
  positions: ArrayLike<number>,
  cellSizeM = 2.6,
  padM = 0.25,
): AabbXZ[] {
  const n = Math.floor(positions.length / 3);
  if (n === 0) return [];
  const invCell = 1 / Math.max(0.5, cellSizeM);
  const cells = new Map<string, { gx: number; gz: number; minX: number; maxX: number; minZ: number; maxZ: number; maxY: number }>();

  for (let i = 0; i < n; i += 1) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    const gx = Math.floor(x * invCell);
    const gz = Math.floor(z * invCell);
    const key = `${gx},${gz}`;
    const cell = cells.get(key);
    if (!cell) {
      cells.set(key, { gx, gz, minX: x, maxX: x, minZ: z, maxZ: z, maxY: y });
    } else {
      if (x < cell.minX) cell.minX = x;
      if (x > cell.maxX) cell.maxX = x;
      if (z < cell.minZ) cell.minZ = z;
      if (z > cell.maxZ) cell.maxZ = z;
      if (y > cell.maxY) cell.maxY = y;
    }
  }

  const visited = new Set<string>();
  const clusters: AabbXZ[] = [];
  for (const [startKey, startCell] of cells) {
    if (visited.has(startKey)) continue;
    visited.add(startKey);
    const queue = [startCell];
    let minX = startCell.minX;
    let maxX = startCell.maxX;
    let minZ = startCell.minZ;
    let maxZ = startCell.maxZ;
    let maxY = startCell.maxY;

    while (queue.length > 0) {
      const cur = queue.pop()!;
      for (let dx = -1; dx <= 1; dx += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          if (dx === 0 && dz === 0) continue;
          const nKey = `${cur.gx + dx},${cur.gz + dz}`;
          if (visited.has(nKey)) continue;
          const neighbor = cells.get(nKey);
          if (!neighbor) continue;
          visited.add(nKey);
          queue.push(neighbor);
          if (neighbor.minX < minX) minX = neighbor.minX;
          if (neighbor.maxX > maxX) maxX = neighbor.maxX;
          if (neighbor.minZ < minZ) minZ = neighbor.minZ;
          if (neighbor.maxZ > maxZ) maxZ = neighbor.maxZ;
          if (neighbor.maxY > maxY) maxY = neighbor.maxY;
        }
      }
    }

    clusters.push({
      minX: minX - padM,
      maxX: maxX + padM,
      minZ: minZ - padM,
      maxZ: maxZ + padM,
      maxY,
    });
  }

  return clusters;
}

/** Build two inward-facing clipping planes capping traffic cleanly inside the road bounds. */
export function computeRoadBoundaryClipPlanes(
  spine: RoadSpine,
  marginM = 2.5,
): [ClipPlaneSpec, ClipPlaneSpec] {
  const safeMargin = Math.min(marginM, Math.max(0.5, spine.totalLength * 0.12));
  const start = sampleRoadSpine(spine, safeMargin);
  const end = sampleRoadSpine(spine, Math.max(safeMargin + 1, spine.totalLength - safeMargin));

  const startPlane: ClipPlaneSpec = {
    nx: start.tx,
    ny: 0,
    nz: start.tz,
    constant: -(start.tx * start.x + start.tz * start.z),
  };
  const endPlane: ClipPlaneSpec = {
    nx: -end.tx,
    ny: 0,
    nz: -end.tz,
    constant: -(-end.tx * end.x - end.tz * end.z),
  };
  return [startPlane, endPlane];
}

export function signedPlaneDistance(plane: ClipPlaneSpec, x: number, y: number, z: number): number {
  return plane.nx * x + plane.ny * y + plane.nz * z + plane.constant;
}

function tryAddCurbProp(
  out: PlannedCurbsideProp[],
  spine: RoadSpine,
  spineIndex: number,
  s: number,
  side: -1 | 1,
  latExtra: number,
  kind: CurbsidePropKind,
  clearance: number,
  yawOffset: number,
  variant: number,
  scale: number,
  obstacles: ReadonlyArray<AabbXZ>,
): boolean {
  const st = sampleRoadSpine(spine, s);
  const offset = side * (st.width * 0.5 + latExtra);
  const x = st.x + st.nx * offset;
  const z = st.z + st.nz * offset;
  if (!isPointClearOfBoxes(x, z, clearance, obstacles)) return false;

  // For lamps/signs facing road inward normal (-side * n): Math.atan2(dx, dz)
  const faceX = -side * st.nx;
  const faceZ = -side * st.nz;
  const yaw = Math.atan2(faceX, faceZ) + yawOffset;

  out.push({
    kind,
    spineIndex,
    s,
    side,
    x,
    y: st.y,
    z,
    yaw,
    variant,
    scale,
  });
  return true;
}

/** Deterministically plan zero-clipping streetlamps, convex mirrors, signs, planters, utility boxes, and manholes. */
export function planCurbsideProps(
  spines: ReadonlyArray<RoadSpine>,
  obstacles: ReadonlyArray<AabbXZ>,
): PlannedCurbsideProp[] {
  const out: PlannedCurbsideProp[] = [];
  const placedPoints: Array<{ x: number; z: number; r: number }> = [];

  const canPlace = (
    spine: RoadSpine,
    s: number,
    side: -1 | 1,
    latExtra: number,
    minClearanceFromOtherProps: number,
  ): { x: number; z: number } | null => {
    const st = sampleRoadSpine(spine, s);
    const offset = side * (st.width * 0.5 + latExtra);
    const x = st.x + st.nx * offset;
    const z = st.z + st.nz * offset;
    for (const p of placedPoints) {
      if (Math.hypot(x - p.x, z - p.z) < p.r + minClearanceFromOtherProps) return null;
    }
    return { x, z };
  };

  for (let si = 0; si < spines.length; si += 1) {
    const spine = spines[si];
    if (spine.totalLength < 24) continue;
    const startS = Math.min(12, spine.totalLength * 0.08);
    const endS = spine.totalLength - startS;

    // 1. Streetlamps along curbs (try ideal curb margin, then nudge slightly inward if tight)
    const lampStep = spine.avgWidth >= 10 ? 25 : 22;
    let lampIdx = 0;
    for (let s = startS + 4; s <= endS - 4; s += lampStep) {
      const side: -1 | 1 = lampIdx % 2 === 0 ? 1 : -1;
      let placed = false;
      for (const lat of [0.55, 0.25, -0.15]) {
        const pt = canPlace(spine, s, side, lat, 1.5);
        if (pt && tryAddCurbProp(out, spine, si, s, side, lat, "streetlamp", 0.72, 0, lampIdx % 2, 1, obstacles)) {
          placedPoints.push({ x: pt.x, z: pt.z, r: 0.9 });
          placed = true;
          break;
        }
      }
      // On wide roads, optionally try opposite side on every 3rd pair for village avenue feel
      if (!placed || (spine.avgWidth >= 12 && lampIdx % 3 === 1)) {
        const opp: -1 | 1 = side === 1 ? -1 : 1;
        for (const lat of [0.55, 0.25]) {
          const pt = canPlace(spine, s + 3, opp, lat, 1.5);
          if (pt && tryAddCurbProp(out, spine, si, s + 3, opp, lat, "streetlamp", 0.72, 0, lampIdx % 2, 1, obstacles)) {
            placedPoints.push({ x: pt.x, z: pt.z, r: 0.9 });
            break;
          }
        }
      }
      lampIdx += 1;
    }

    // 2. Convex safety mirrors at road bends or mid-village checkpoints
    const mirrorCandidates: Array<{ s: number; score: number }> = [];
    for (let i = 2; i < spine.stations.length - 2; i += 1) {
      const prev = spine.stations[i - 1];
      const next = spine.stations[i + 1];
      const curv = Math.abs(prev.tx * next.tz - prev.tz * next.tx);
      if (spine.stations[i].s >= startS + 10 && spine.stations[i].s <= endS - 10) {
        mirrorCandidates.push({ s: spine.stations[i].s, score: curv });
      }
    }
    mirrorCandidates.sort((a, b) => b.score - a.score);
    const mirrorSList: number[] = [];
    for (const c of mirrorCandidates) {
      if (mirrorSList.every((ms) => Math.abs(ms - c.s) > 48)) {
        mirrorSList.push(c.s);
        if (mirrorSList.length >= 3) break;
      }
    }
    if (mirrorSList.length === 0 && endS - startS > 36) {
      mirrorSList.push(spine.totalLength * 0.42, spine.totalLength * 0.68);
    }
    mirrorSList.forEach((ms, idx) => {
      const side: -1 | 1 = idx % 2 === 0 ? -1 : 1;
      for (const lat of [0.5, 0.2]) {
        const pt = canPlace(spine, ms, side, lat, 1.2);
        if (pt && tryAddCurbProp(out, spine, si, ms, side, lat, "convex_mirror", 0.55, side * 0.42, idx, 1, obstacles)) {
          placedPoints.push({ x: pt.x, z: pt.z, r: 0.8 });
          break;
        }
      }
    });

    // 3. Roadside traffic signs & village notice signs
    let signIdx = 0;
    for (let s = startS + 12; s <= endS - 10; s += 38) {
      const side: -1 | 1 = signIdx % 2 === 0 ? 1 : -1;
      for (const lat of [0.5, 0.25]) {
        const pt = canPlace(spine, s, side, lat, 1.4);
        if (pt && tryAddCurbProp(out, spine, si, s, side, lat, "traffic_sign", 0.5, Math.PI * 0.5 * side, signIdx % 3, 1, obstacles)) {
          placedPoints.push({ x: pt.x, z: pt.z, r: 0.8 });
          break;
        }
      }
      signIdx += 1;
    }

    // 4. Roadside planter shrubs, utility boxes, trash bins, bollards
    let shrubIdx = 0;
    for (let s = startS + 6; s <= endS - 6; s += 16) {
      const r = seeded01(shrubIdx + si * 37, 9);
      const side: -1 | 1 = shrubIdx % 2 === 0 ? -1 : 1;
      const lat = 0.72;
      const pt = canPlace(spine, s, side, lat, 1.3);
      if (pt) {
        if (r < 0.55) {
          if (tryAddCurbProp(out, spine, si, s, side, lat, "planter_shrub", 0.65, r * 0.6, shrubIdx % 3, 0.85 + r * 0.35, obstacles)) {
            placedPoints.push({ x: pt.x, z: pt.z, r: 0.95 });
          }
        } else if (r < 0.73) {
          if (tryAddCurbProp(out, spine, si, s, side, lat + 0.15, "utility_box", 0.55, 0, shrubIdx % 2, 1, obstacles)) {
            placedPoints.push({ x: pt.x, z: pt.z, r: 0.8 });
          }
        } else if (r < 0.88) {
          if (tryAddCurbProp(out, spine, si, s, side, 0.52, "trash_bin", 0.48, 0, shrubIdx % 2, 1, obstacles)) {
            placedPoints.push({ x: pt.x, z: pt.z, r: 0.7 });
          }
        } else {
          if (tryAddCurbProp(out, spine, si, s, side, 0.25, "bollard_pair", 0.42, 0, 0, 1, obstacles)) {
            placedPoints.push({ x: pt.x, z: pt.z, r: 0.7 });
          }
        }
      }
      shrubIdx += 1;
    }

    // 5. Recessed road-shoulder drainage / iron manholes
    let mhIdx = 0;
    for (let s = startS + 14; s <= endS - 14; s += 30) {
      const side: -1 | 1 = mhIdx % 2 === 0 ? 1 : -1;
      const st = sampleRoadSpine(spine, s);
      const offset = side * Math.max(1.2, st.width * 0.5 - 1.35);
      const x = st.x + st.nx * offset;
      const z = st.z + st.nz * offset;
      if (isPointClearOfBoxes(x, z, 0.6, obstacles)) {
        out.push({
          kind: "manhole",
          spineIndex: si,
          s,
          side,
          x,
          y: st.y,
          z,
          yaw: Math.atan2(st.tx, st.tz),
          variant: mhIdx % 2,
          scale: 1,
        });
      }
      mhIdx += 1;
    }
  }

  return out;
}

/** Plan zebra crosswalks at clear village-core stations away from parked cars. */
export function planCrosswalks(
  spines: ReadonlyArray<RoadSpine>,
  parkedCarBoxes: ReadonlyArray<AabbXZ>,
): PlannedCrosswalk[] {
  const result: PlannedCrosswalk[] = [];
  for (let si = 0; si < spines.length; si += 1) {
    const spine = spines[si];
    if (spine.totalLength < 40) continue;
    const fractions = spine.totalLength > 140 ? [0.33, 0.52, 0.71] : [0.42, 0.65];
    for (const frac of fractions) {
      const baseS = spine.totalLength * frac;
      let chosenS: number | null = null;
      // Search small ±10m window to dodge any parked car
      for (const delta of [0, -3, 3, -6, 6, -9, 9]) {
        const s = baseS + delta;
        if (s < 16 || s > spine.totalLength - 16) continue;
        const st = sampleRoadSpine(spine, s);
        let clear = true;
        for (const fracW of [-0.35, 0, 0.35]) {
          const px = st.x + st.nx * st.width * fracW;
          const pz = st.z + st.nz * st.width * fracW;
          if (!isPointClearOfBoxes(px, pz, 2.2, parkedCarBoxes)) {
            clear = false;
            break;
          }
        }
        if (clear) {
          chosenS = s;
          break;
        }
      }
      if (chosenS === null) continue;
      const st = sampleRoadSpine(spine, chosenS);
      const usableWidth = Math.max(3.6, st.width - 1.2);
      const stripeCount = Math.max(4, Math.min(10, Math.round(usableWidth / 0.95)));
      result.push({
        spineIndex: si,
        s: chosenS,
        x: st.x,
        y: st.y,
        z: st.z,
        tx: st.tx,
        tz: st.tz,
        nx: st.nx,
        nz: st.nz,
        width: usableWidth,
        stripeCount,
        stripeLength: Math.min(3.2, Math.max(2.2, st.width * 0.22)),
      });
    }
  }
  return result;
}

/** Plan AC condenser units & exhaust vents on flat building roofs clear of solar panels. */
export function planRooftopProps(
  flatRoofs: ReadonlyArray<{ minX: number; maxX: number; minZ: number; maxZ: number; roofY: number }>,
  roofObstacles: ReadonlyArray<AabbXZ>,
): PlannedRooftopProp[] {
  const out: PlannedRooftopProp[] = [];
  for (let i = 0; i < flatRoofs.length; i += 1) {
    const r = flatRoofs[i];
    const w = r.maxX - r.minX;
    const d = r.maxZ - r.minZ;
    if (w < 4.5 || d < 4.5 || w * d < 26) continue;
    const pick = seeded01(i, 21);
    if (pick > 0.72) continue; // Keep ~70% populated so silhouettes stay uncluttered

    const cx = (r.minX + r.maxX) * 0.5;
    const cz = (r.minZ + r.maxZ) * 0.5;
    const acX = r.minX + Math.min(1.5, w * 0.26);
    const acZ = r.minZ + Math.min(1.5, d * 0.26);
    if (isPointClearOfBoxes(acX, acZ, 0.95, roofObstacles)) {
      out.push({
        kind: "ac_unit",
        x: acX,
        y: r.roofY,
        z: acZ,
        yaw: (i % 4) * (Math.PI * 0.5),
        scale: 0.9 + pick * 0.25,
      });
    }

    if (w * d >= 52 && pick < 0.48) {
      const vx = cx + Math.min(1.8, w * 0.22);
      const vz = cz + Math.min(1.8, d * 0.22);
      if (isPointClearOfBoxes(vx, vz, 0.7, roofObstacles)) {
        out.push({
          kind: "vent_stack",
          x: vx,
          y: r.roofY,
          z: vz,
          yaw: 0,
          scale: 1,
        });
      }
    }
  }
  return out;
}

/** Plan staggered cruising vehicles across opposite lanes of the extracted roads. */
export function planTrafficAgents(spines: ReadonlyArray<RoadSpine>): TrafficAgentState[] {
  const agents: TrafficAgentState[] = [];
  if (!spines.length) return agents;

  const styles: Array<"sedan" | "hatch" | "van"> = ["sedan", "hatch", "sedan", "van"];
  const primaryIdx = 0;
  const primary = spines[primaryIdx];
  const count = primary.totalLength > 180 ? 4 : primary.totalLength > 75 ? 2 : 1;
  const laneOffset = Math.min(primary.avgWidth * 0.27, Math.max(1.35, primary.avgWidth * 0.22));

  for (let i = 0; i < count; i += 1) {
    const dir: -1 | 1 = i % 2 === 0 ? 1 : -1;
    agents.push({
      spineIndex: primaryIdx,
      s: ((i + 0.35) / count) * primary.totalLength,
      dir,
      laneOffset,
      speed: 5.6 + (i % 3) * 1.15,
      colorIndex: i,
      bodyStyle: styles[i % styles.length],
      phase: i * 1.7,
      paused: false,
      yieldAlpha: 1,
    });
  }
  return agents;
}

/** Advance a cruising traffic agent along its lane, yielding smoothly if an equipment obstacle blocks the lane ahead. */
export function stepTrafficAgent(
  agent: TrafficAgentState,
  dtSec: number,
  spine: RoadSpine,
  obstacles: ReadonlyArray<TrafficObstacle>,
): { x: number; y: number; z: number; yaw: number; alpha: number } {
  const stNow = sampleRoadSpine(spine, agent.s);
  const lateral = agent.dir * agent.laneOffset;
  const curX = stNow.x + stNow.nx * lateral;
  const curZ = stNow.z + stNow.nz * lateral;

  // Look ahead ~7m along travel direction for placed military vehicles or heavy obstacles.
  const lookS = ((agent.s + agent.dir * 6.5) % spine.totalLength + spine.totalLength) % spine.totalLength;
  const stAhead = sampleRoadSpine(spine, lookS);
  const aheadX = stAhead.x + stAhead.nx * lateral;
  const aheadZ = stAhead.z + stAhead.nz * lateral;

  let blocked = false;
  for (let i = 0; i < obstacles.length; i += 1) {
    const ob = obstacles[i];
    const clearR = ob.radius + 2.4;
    if (Math.hypot(curX - ob.x, curZ - ob.z) < clearR || Math.hypot(aheadX - ob.x, aheadZ - ob.z) < clearR) {
      blocked = true;
      break;
    }
  }

  agent.paused = blocked;
  const targetAlpha = blocked ? 0.0 : 1.0;
  agent.yieldAlpha += (targetAlpha - agent.yieldAlpha) * Math.min(1, dtSec * 4.5);

  if (!blocked && spine.totalLength > 1) {
    agent.s = ((agent.s + agent.dir * agent.speed * dtSec) % spine.totalLength + spine.totalLength) % spine.totalLength;
  }

  const stNext = sampleRoadSpine(spine, agent.s);
  const finalX = stNext.x + stNext.nx * lateral;
  const finalZ = stNext.z + stNext.nz * lateral;
  const ftx = stNext.tx * agent.dir;
  const ftz = stNext.tz * agent.dir;
  return {
    x: finalX,
    y: stNext.y,
    z: finalZ,
    yaw: Math.atan2(ftx, ftz),
    alpha: agent.yieldAlpha,
  };
}
