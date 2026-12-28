import * as THREE from "three";
import {
  buildRoadSpineFromPolyline,
  clusterPointsToAabbs,
  computeRoadBoundaryClipPlanes,
  extractRoadSpineFromStripVertices,
  planCrosswalks,
  planCurbsideProps,
  planRooftopProps,
  planTrafficAgents,
  stepTrafficAgent,
  type AabbXZ,
  type RoadSpine,
  type TrafficAgentState,
  type TrafficObstacle,
} from "./sceneDetailDressingMath";

export type SceneDressingStats = {
  roadCount: number;
  crosswalks: number;
  streetlamps: number;
  convexMirrors: number;
  signs: number;
  shrubs: number;
  rooftopProps: number;
  vehicles: number;
  birds: number;
};

export type SceneDetailDressingController = {
  group: THREE.Group;
  stats: SceneDressingStats;
  applyLighting: (state: {
    enabled: boolean;
    duskFactor: number;
    nightMode: boolean;
    wetness: number;
  }) => void;
  update: (
    dtSec: number,
    state: {
      motionEnabled: boolean;
      windFactor: number;
      duskFactor: number;
      nightMode: boolean;
      obstacles: ReadonlyArray<TrafficObstacle>;
    },
  ) => void;
  dispose: () => void;
};

type ShrubAnimEntry = {
  index: number;
  x: number;
  y: number;
  z: number;
  baseScale: number;
  yaw: number;
  phase: number;
};

type BirdRig = {
  root: THREE.Group;
  wingL: THREE.Mesh;
  wingR: THREE.Mesh;
  centerX: number;
  centerZ: number;
  radiusX: number;
  radiusZ: number;
  altitude: number;
  speed: number;
  phase: number;
  flapSpeed: number;
};

type VehicleRig = {
  state: TrafficAgentState;
  root: THREE.Group;
  bodyMaterials: THREE.MeshStandardMaterial[];
  headlightMat: THREE.MeshStandardMaterial;
  taillightMat: THREE.MeshStandardMaterial;
  bouncePhase: number;
};

function markDressingHierarchy(root: THREE.Object3D, gtaoExclude = false): void {
  root.traverse((obj) => {
    obj.userData.excludeFromOcclusion = true;
    obj.userData.excludeFromRaycast = true;
    if (gtaoExclude) obj.userData.gtaoExclude = true;
  });
}

/** Merge multiple non-indexed or indexed geometries into a single non-indexed BufferGeometry. */
function mergeSimpleGeometries(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const nonIndexed = parts.map((g) => (g.index ? g.toNonIndexed() : g));
  let totalVerts = 0;
  let hasUv = true;
  for (const g of nonIndexed) {
    const pos = g.getAttribute("position");
    if (pos) totalVerts += pos.count;
    if (!g.getAttribute("uv")) hasUv = false;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = hasUv ? new Float32Array(totalVerts * 2) : null;

  let offset = 0;
  for (const g of nonIndexed) {
    if (!g.getAttribute("normal")) g.computeVertexNormals();
    const pos = g.getAttribute("position");
    const norm = g.getAttribute("normal");
    const uv = g.getAttribute("uv");
    if (!pos || !norm) continue;
    for (let i = 0; i < pos.count; i += 1) {
      const dst3 = (offset + i) * 3;
      positions[dst3] = pos.getX(i);
      positions[dst3 + 1] = pos.getY(i);
      positions[dst3 + 2] = pos.getZ(i);
      normals[dst3] = norm.getX(i);
      normals[dst3 + 1] = norm.getY(i);
      normals[dst3 + 2] = norm.getZ(i);
      if (uvs && uv) {
        const dst2 = (offset + i) * 2;
        uvs[dst2] = uv.getX(i);
        uvs[dst2 + 1] = uv.getY(i);
      }
    }
    offset += pos.count;
  }

  for (let i = 0; i < nonIndexed.length; i += 1) {
    if (nonIndexed[i] !== parts[i]) nonIndexed[i].dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  out.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  if (uvs) out.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  out.computeBoundingSphere();
  return out;
}

function makeTransformedQuad(
  cx: number,
  cy: number,
  cz: number,
  tx: number,
  tz: number,
  nx: number,
  nz: number,
  lenAlong: number,
  widthAcross: number,
): THREE.BufferGeometry {
  const hl = lenAlong * 0.5;
  const hw = widthAcross * 0.5;
  const p0x = cx - tx * hl - nx * hw;
  const p0z = cz - tz * hl - nz * hw;
  const p1x = cx + tx * hl - nx * hw;
  const p1z = cz + tz * hl - nz * hw;
  const p2x = cx + tx * hl + nx * hw;
  const p2z = cz + tz * hl + nz * hw;
  const p3x = cx - tx * hl + nx * hw;
  const p3z = cz - tz * hl + nz * hw;

  // Double-triangle quad facing +Y (right-handed CCW seen from +Y)
  const verts = new Float32Array([
    p0x, cy, p0z,
    p2x, cy, p2z,
    p1x, cy, p1z,
    p0x, cy, p0z,
    p3x, cy, p3z,
    p2x, cy, p2z,
  ]);
  const norms = new Float32Array([
    0, 1, 0, 0, 1, 0, 0, 1, 0,
    0, 1, 0, 0, 1, 0, 0, 1, 0,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(norms, 3));
  return geo;
}

function createTrafficSignTexture(): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  ctx.fillStyle = "#f2f4f7";
  ctx.fillRect(0, 0, 128, 128);
  ctx.strokeStyle = "#d92b2b";
  ctx.lineWidth = 14;
  ctx.beginPath();
  ctx.arc(64, 64, 48, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "#1b2028";
  ctx.font = "bold 46px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("30", 64, 66);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createAcUnitGeometry(): { body: THREE.BufferGeometry; grille: THREE.BufferGeometry } {
  const b1 = new THREE.BoxGeometry(0.84, 0.56, 0.34);
  b1.translate(0, 0.31, 0);
  const footL = new THREE.BoxGeometry(0.12, 0.06, 0.38);
  footL.translate(-0.28, 0.03, 0);
  const footR = new THREE.BoxGeometry(0.12, 0.06, 0.38);
  footR.translate(0.28, 0.03, 0);
  const body = mergeSimpleGeometries([b1, footL, footR]);
  b1.dispose();
  footL.dispose();
  footR.dispose();

  const grille = new THREE.CylinderGeometry(0.18, 0.18, 0.03, 14);
  grille.rotateX(Math.PI * 0.5);
  grille.translate(-0.1, 0.32, 0.175);
  return { body, grille };
}

function extractWorldPositions(mesh: THREE.Mesh): Float32Array {
  const attr = mesh.geometry.getAttribute("position");
  if (!attr) return new Float32Array(0);
  const out = new Float32Array(attr.count * 3);
  const v = new THREE.Vector3();
  for (let i = 0; i < attr.count; i += 1) {
    v.set(attr.getX(i), attr.getY(i), attr.getZ(i)).applyMatrix4(mesh.matrixWorld);
    out[i * 3] = v.x;
    out[i * 3 + 1] = v.y;
    out[i * 3 + 2] = v.z;
  }
  return out;
}

function extractSceneSpinesAndObstacles(
  sceneBase: THREE.Object3D,
  sampleHeight?: (x: number, z: number) => number | null,
): {
  spines: RoadSpine[];
  curbObstacles: AabbXZ[];
  parkedCarBoxes: AabbXZ[];
  flatRoofs: Array<{ minX: number; maxX: number; minZ: number; maxZ: number; roofY: number }>;
  roofObstacles: AabbXZ[];
  sceneCenter: THREE.Vector3;
  sceneRadius: number;
} {
  sceneBase.updateMatrixWorld(true);
  const spines: RoadSpine[] = [];
  const curbObstacles: AabbXZ[] = [];
  const parkedCarBoxes: AabbXZ[] = [];
  const flatRoofs: Array<{ minX: number; maxX: number; minZ: number; maxZ: number; roofY: number }> = [];
  const roofObstacles: AabbXZ[] = [];

  const tmpBox = new THREE.Box3();
  const sceneBounds = new THREE.Box3();

  sceneBase.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    const name = mesh.name || "";
    const lower = name.toLowerCase();

    tmpBox.setFromObject(mesh);
    if (!tmpBox.isEmpty() && !lower.includes("ground")) {
      sceneBounds.union(tmpBox);
    }

    if (lower.includes("road_asphalt") || lower.includes("carriageway")) {
      const worldPts = extractWorldPositions(mesh);
      const spine = extractRoadSpineFromStripVertices(worldPts);
      if (spine) spines.push(spine);
    } else if (/^house_/i.test(name) && !lower.includes("house_proc")) {
      curbObstacles.push({
        minX: tmpBox.min.x - 0.15,
        maxX: tmpBox.max.x + 0.15,
        minZ: tmpBox.min.z - 0.15,
        maxZ: tmpBox.max.z + 0.15,
        maxY: tmpBox.max.y,
      });
      // Detect flat-topped Blender buildings: >= 22% of vertices sit near box.max.y
      const roofY = tmpBox.max.y;
      if (roofY >= 2.8 && roofY <= 14) {
        const attr = mesh.geometry.getAttribute("position");
        if (attr && attr.count >= 8) {
          const v = new THREE.Vector3();
          let topCount = 0;
          let rMinX = Infinity;
          let rMaxX = -Infinity;
          let rMinZ = Infinity;
          let rMaxZ = -Infinity;
          for (let i = 0; i < attr.count; i += 1) {
            v.set(attr.getX(i), attr.getY(i), attr.getZ(i)).applyMatrix4(mesh.matrixWorld);
            if (Math.abs(v.y - roofY) <= 0.18) {
              topCount += 1;
              if (v.x < rMinX) rMinX = v.x;
              if (v.x > rMaxX) rMaxX = v.x;
              if (v.z < rMinZ) rMinZ = v.z;
              if (v.z > rMaxZ) rMaxZ = v.z;
            }
          }
          if (topCount / attr.count >= 0.22 && rMaxX - rMinX >= 4.5 && rMaxZ - rMinZ >= 4.5) {
            flatRoofs.push({ minX: rMinX, maxX: rMaxX, minZ: rMinZ, maxZ: rMaxZ, roofY });
          }
        }
      }
    } else if (/^courtyard_.*walls?$/i.test(name) || /utility_poles/i.test(lower)) {
      const worldPts = extractWorldPositions(mesh);
      for (const box of clusterPointsToAabbs(worldPts, 1.8, 0.35)) {
        curbObstacles.push(box);
      }
    } else if (lower.includes("parked_cars_trim") || lower.includes("parked_cars_wheels")) {
      const worldPts = extractWorldPositions(mesh);
      for (const box of clusterPointsToAabbs(worldPts, 2.4, 0.3)) {
        curbObstacles.push(box);
        parkedCarBoxes.push(box);
      }
    } else if (lower.includes("detail_solar") || lower.includes("detail_steel_mounts")) {
      const worldPts = extractWorldPositions(mesh);
      for (const box of clusterPointsToAabbs(worldPts, 2.4, 0.35)) {
        roofObstacles.push(box);
      }
    }
  });

  // Procedural Sandbox fallback via tacticalMapContext metadata
  const tac = sceneBase.userData?.tacticalMapContext as
    | {
        sizeM?: number;
        roads?: Array<Array<{ x: number; z: number }>>;
        buildings?: Array<{ x: number; z: number; hw: number; hd: number; rot: number }>;
      }
    | undefined;

  if (spines.length === 0 && tac?.roads?.length) {
    const width = Number(sceneBase.userData?.procedural_spec?.roadWidthM) || 6.5;
    for (const poly of tac.roads) {
      const pts3 = poly.map((p) => ({
        x: p.x,
        y: (sampleHeight?.(p.x, p.z) ?? 0.02) + 0.02,
        z: p.z,
      }));
      const spine = buildRoadSpineFromPolyline(pts3, width);
      if (spine) spines.push(spine);
    }
  }

  if (tac?.buildings?.length) {
    for (const b of tac.buildings) {
      const c = Math.abs(Math.cos(b.rot));
      const s = Math.abs(Math.sin(b.rot));
      const ex = b.hw * c + b.hd * s + 0.3;
      const ez = b.hw * s + b.hd * c + 0.3;
      curbObstacles.push({
        minX: b.x - ex,
        maxX: b.x + ex,
        minZ: b.z - ez,
        maxZ: b.z + ez,
      });
    }
  }

  const sceneCenter = new THREE.Vector3(0, 0, 0);
  let sceneRadius = 60;
  if (spines.length > 0) {
    const mid = spines[0].stations[Math.floor(spines[0].stations.length / 2)];
    sceneCenter.set(mid.x, mid.y, mid.z);
    sceneRadius = Math.min(140, Math.max(35, spines[0].totalLength * 0.4));
  } else if (!sceneBounds.isEmpty()) {
    sceneBounds.getCenter(sceneCenter);
    sceneCenter.y = 0;
    const sz = sceneBounds.getSize(new THREE.Vector3());
    sceneRadius = Math.min(140, Math.max(35, Math.max(sz.x, sz.z) * 0.45));
  }

  return {
    spines,
    curbObstacles,
    parkedCarBoxes,
    flatRoofs,
    roofObstacles,
    sceneCenter,
    sceneRadius,
  };
}

function buildCruisingVehicleRig(
  agent: TrafficAgentState,
  clipPlanes: THREE.Plane[],
): VehicleRig {
  const palette = [0xdde1e6, 0x7b8896, 0x3b5878, 0x7d3a36];
  const paintHex = palette[agent.colorIndex % palette.length];
  const len = agent.bodyStyle === "van" ? 4.35 : agent.bodyStyle === "hatch" ? 3.85 : 4.2;
  const wid = 1.72;
  const roofH = agent.bodyStyle === "van" ? 1.72 : 1.38;

  const paintMat = new THREE.MeshStandardMaterial({
    color: paintHex,
    roughness: 0.34,
    metalness: 0.42,
    envMapIntensity: 1.5,
    clippingPlanes: clipPlanes,
  });
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0x1d2733,
    roughness: 0.1,
    metalness: 0.25,
    envMapIntensity: 2.3,
    clippingPlanes: clipPlanes,
  });
  const tireMat = new THREE.MeshStandardMaterial({
    color: 0x1d2024,
    roughness: 0.88,
    metalness: 0.05,
    clippingPlanes: clipPlanes,
  });
  const headlightMat = new THREE.MeshStandardMaterial({
    color: 0xfff0cc,
    emissive: 0xffd788,
    emissiveIntensity: 0.35,
    roughness: 0.18,
    clippingPlanes: clipPlanes,
  });
  const taillightMat = new THREE.MeshStandardMaterial({
    color: 0x8f1a1a,
    emissive: 0xff2b2b,
    emissiveIntensity: 0.35,
    roughness: 0.24,
    clippingPlanes: clipPlanes,
  });

  const root = new THREE.Group();
  root.name = `cruising_vehicle_${agent.colorIndex}`;

  const bodyLower = new THREE.BoxGeometry(wid, 0.56, len);
  bodyLower.translate(0, 0.54, 0);
  const cabinLen = agent.bodyStyle === "van" ? len * 0.72 : len * 0.52;
  const cabinZ = agent.bodyStyle === "van" ? -len * 0.06 : -len * 0.05;
  const cabinH = roofH - 0.8;
  const roofCap = new THREE.BoxGeometry(wid * 0.88, 0.07, cabinLen * 0.96);
  roofCap.translate(0, 0.82 + cabinH + 0.03, cabinZ);
  const bodyMesh = new THREE.Mesh(mergeSimpleGeometries([bodyLower, roofCap]), paintMat);
  bodyLower.dispose();
  roofCap.dispose();
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(wid * 0.86, cabinH, cabinLen), glassMat);
  cabin.position.set(0, 0.82 + cabinH * 0.5, cabinZ);
  cabin.castShadow = true;
  root.add(cabin);

  const wheelParts: THREE.BufferGeometry[] = [];
  for (const [wx, wz] of [
    [-wid * 0.46, len * 0.31],
    [wid * 0.46, len * 0.31],
    [-wid * 0.46, -len * 0.31],
    [wid * 0.46, -len * 0.31],
  ]) {
    const wg = new THREE.CylinderGeometry(0.31, 0.31, 0.22, 14);
    wg.rotateZ(Math.PI * 0.5);
    wg.translate(wx, 0.31, wz);
    wheelParts.push(wg);
  }
  const wheelMesh = new THREE.Mesh(mergeSimpleGeometries(wheelParts), tireMat);
  wheelParts.forEach((g) => g.dispose());
  wheelMesh.castShadow = true;
  root.add(wheelMesh);

  const hlParts: THREE.BufferGeometry[] = [];
  const tlParts: THREE.BufferGeometry[] = [];
  for (const lx of [-wid * 0.32, wid * 0.32]) {
    const hlg = new THREE.BoxGeometry(0.28, 0.14, 0.06);
    hlg.translate(lx, 0.54, len * 0.5 + 0.01);
    hlParts.push(hlg);

    const tlg = new THREE.BoxGeometry(0.28, 0.14, 0.06);
    tlg.translate(lx, 0.56, -len * 0.5 - 0.01);
    tlParts.push(tlg);
  }
  const hlMesh = new THREE.Mesh(mergeSimpleGeometries(hlParts), headlightMat);
  hlParts.forEach((g) => g.dispose());
  hlMesh.userData.gtaoExclude = true;
  root.add(hlMesh);

  const tlMesh = new THREE.Mesh(mergeSimpleGeometries(tlParts), taillightMat);
  tlParts.forEach((g) => g.dispose());
  tlMesh.userData.gtaoExclude = true;
  root.add(tlMesh);

  return {
    state: agent,
    root,
    bodyMaterials: [paintMat, glassMat, tireMat],
    headlightMat,
    taillightMat,
    bouncePhase: agent.phase,
  };
}

/**
 * Create diorama-grade micro-details, road markings, curbside street furniture, rooftop accents,
 * and zero-clipping ambient traffic & birds for any Blender or Procedural Three.js scene.
 */
export function createSceneDetailDressing(
  sceneBase: THREE.Object3D,
  options?: { sampleHeight?: (x: number, z: number) => number | null },
): SceneDetailDressingController {
  const group = new THREE.Group();
  group.name = "scene_detail_dressing";

  const {
    spines,
    curbObstacles,
    parkedCarBoxes,
    flatRoofs,
    roofObstacles,
    sceneCenter,
    sceneRadius,
  } = extractSceneSpinesAndObstacles(sceneBase, options?.sampleHeight);

  const disposables: Array<{ dispose: () => void }> = [];
  const dummy = new THREE.Object3D();

  // 1. Road markings (white edge lines + zebra crosswalks + stop bars; amber dashed centerlines)
  const whiteParts: THREE.BufferGeometry[] = [];
  const yellowParts: THREE.BufferGeometry[] = [];
  const crosswalks = planCrosswalks(spines, parkedCarBoxes);

  for (const spine of spines) {
    // Dashed centerline & continuous edge lines sampled every 3.5m
    const step = 3.5;
    let dashIndex = 0;
    for (let s = 3; s < spine.totalLength - 3; s += step) {
      const st = spine.stations.length === 2
        ? {
            x: spine.stations[0].x + (spine.stations[1].x - spine.stations[0].x) * (s / spine.totalLength),
            y: spine.stations[0].y + (spine.stations[1].y - spine.stations[0].y) * (s / spine.totalLength),
            z: spine.stations[0].z + (spine.stations[1].z - spine.stations[0].z) * (s / spine.totalLength),
            tx: spine.stations[0].tx,
            tz: spine.stations[0].tz,
            nx: spine.stations[0].nx,
            nz: spine.stations[0].nz,
            width: spine.avgWidth,
          }
        : (() => {
            // Interpolate cleanly along multi-station curves
            let idx = 0;
            while (idx < spine.stations.length - 2 && spine.stations[idx + 1].s < s) idx += 1;
            const a = spine.stations[idx];
            const b = spine.stations[idx + 1];
            const t = Math.max(0, Math.min(1, (s - a.s) / Math.max(1e-5, b.s - a.s)));
            let tx = a.tx + (b.tx - a.tx) * t;
            let tz = a.tz + (b.tz - a.tz) * t;
            const l = Math.hypot(tx, tz) || 1;
            tx /= l;
            tz /= l;
            return {
              x: a.x + (b.x - a.x) * t,
              y: a.y + (b.y - a.y) * t,
              z: a.z + (b.z - a.z) * t,
              tx,
              tz,
              nx: -tz,
              nz: tx,
              width: a.width + (b.width - a.width) * t,
            };
          })();

      const segLen = Math.min(step, spine.totalLength - 3 - s);
      // Skip centerline dashes inside crosswalk zones
      const inCrosswalk = crosswalks.some((cw) => Math.abs(cw.s - s) < cw.stripeLength * 0.8 + 1.8);
      if (!inCrosswalk && dashIndex % 2 === 0 && segLen > 1.2) {
        yellowParts.push(
          makeTransformedQuad(st.x, st.y + 0.014, st.z, st.tx, st.tz, st.nx, st.nz, segLen * 0.78, 0.14),
        );
      }

      // Edge white guide lines
      const edgeOff = Math.max(1.8, st.width * 0.5 - 0.32);
      if (segLen > 0.8) {
        for (const side of [-1, 1]) {
          whiteParts.push(
            makeTransformedQuad(
              st.x + st.nx * edgeOff * side,
              st.y + 0.013,
              st.z + st.nz * edgeOff * side,
              st.tx,
              st.tz,
              st.nx,
              st.nz,
              segLen * 1.01,
              0.12,
            ),
          );
        }
      }
      dashIndex += 1;
    }
  }

  for (const cw of crosswalks) {
    const startLat = -cw.width * 0.5 + 0.35;
    const latStep = (cw.width - 0.7) / Math.max(1, cw.stripeCount - 1);
    for (let i = 0; i < cw.stripeCount; i += 1) {
      const lat = cw.stripeCount === 1 ? 0 : startLat + i * latStep;
      whiteParts.push(
        makeTransformedQuad(
          cw.x + cw.nx * lat,
          cw.y + 0.016,
          cw.z + cw.nz * lat,
          cw.tx,
          cw.tz,
          cw.nx,
          cw.nz,
          cw.stripeLength,
          0.42,
        ),
      );
    }
    // White stop lines flanking each crosswalk
    for (const dir of [-1, 1]) {
      const stopOff = cw.stripeLength * 0.5 + 1.2;
      whiteParts.push(
        makeTransformedQuad(
          cw.x + cw.tx * stopOff * dir + cw.nx * dir * cw.width * 0.23,
          cw.y + 0.015,
          cw.z + cw.tz * stopOff * dir + cw.nz * dir * cw.width * 0.23,
          cw.tx,
          cw.tz,
          cw.nx,
          cw.nz,
          0.32,
          cw.width * 0.44,
        ),
      );
    }
  }

  if (whiteParts.length > 0) {
    const geo = mergeSimpleGeometries(whiteParts);
    whiteParts.forEach((g) => g.dispose());
    const mat = new THREE.MeshStandardMaterial({
      color: 0xe9ecf0,
      roughness: 0.78,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = "dressing_markings_white";
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.userData.gtaoExclude = true;
    group.add(mesh);
    disposables.push(geo, mat);
  }

  if (yellowParts.length > 0) {
    const geo = mergeSimpleGeometries(yellowParts);
    yellowParts.forEach((g) => g.dispose());
    const mat = new THREE.MeshStandardMaterial({
      color: 0xdca436,
      roughness: 0.76,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = "dressing_markings_yellow";
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.userData.gtaoExclude = true;
    group.add(mesh);
    disposables.push(geo, mat);
  }

  // 2. Plan & batch curbside street furniture
  const propsPlanned = planCurbsideProps(spines, curbObstacles);
  const lamps = propsPlanned.filter((p) => p.kind === "streetlamp");
  const mirrors = propsPlanned.filter((p) => p.kind === "convex_mirror");
  const signs = propsPlanned.filter((p) => p.kind === "traffic_sign");
  const utilities = propsPlanned.filter((p) => p.kind === "utility_box");
  const bins = propsPlanned.filter((p) => p.kind === "trash_bin");
  const bollards = propsPlanned.filter((p) => p.kind === "bollard_pair");
  const shrubs = propsPlanned.filter((p) => p.kind === "planter_shrub");
  const manholes = propsPlanned.filter((p) => p.kind === "manhole");

  // Streetlamp poles & glowing glass lanterns
  let lampBulbMat: THREE.MeshStandardMaterial | null = null;
  const lampLights: Array<{ light: THREE.PointLight }> = [];
  if (lamps.length > 0) {
    const mast = new THREE.CylinderGeometry(0.055, 0.085, 4.7, 8);
    mast.translate(0, 2.35, 0);
    const base = new THREE.CylinderGeometry(0.14, 0.17, 0.45, 8);
    base.translate(0, 0.225, 0);
    const arm = new THREE.BoxGeometry(0.07, 0.07, 1.05);
    arm.translate(0, 4.65, 0.46);
    const hood = new THREE.BoxGeometry(0.32, 0.09, 0.56);
    hood.translate(0, 4.68, 0.92);
    const frameGeo = mergeSimpleGeometries([mast, base, arm, hood]);
    mast.dispose();
    base.dispose();
    arm.dispose();
    hood.dispose();

    const frameMat = new THREE.MeshStandardMaterial({
      color: 0x2c333c,
      roughness: 0.46,
      metalness: 0.65,
    });
    const frameInst = new THREE.InstancedMesh(frameGeo, frameMat, lamps.length);
    frameInst.name = "dressing_streetlamp_poles";
    frameInst.castShadow = true;
    frameInst.receiveShadow = true;

    const bulbGeo = new THREE.BoxGeometry(0.24, 0.08, 0.44);
    bulbGeo.translate(0, 4.6, 0.92);
    lampBulbMat = new THREE.MeshStandardMaterial({
      color: 0xffe4b8,
      emissive: 0xffa640,
      emissiveIntensity: 0.05,
      roughness: 0.2,
    });
    const bulbInst = new THREE.InstancedMesh(bulbGeo, lampBulbMat, lamps.length);
    bulbInst.name = "dressing_emissive_lamps";
    bulbInst.userData.gtaoExclude = true;

    for (let i = 0; i < lamps.length; i += 1) {
      const p = lamps[i];
      dummy.position.set(p.x, p.y, p.z);
      dummy.rotation.set(0, p.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      frameInst.setMatrixAt(i, dummy.matrix);
      bulbInst.setMatrixAt(i, dummy.matrix);
    }
    frameInst.instanceMatrix.needsUpdate = true;
    bulbInst.instanceMatrix.needsUpdate = true;
    group.add(frameInst, bulbInst);
    disposables.push(frameGeo, frameMat, bulbGeo, lampBulbMat);

    // Attach up to 4 localized warm streetlamp PointLights closest to sceneCenter
    const ranked = [...lamps]
      .map((l) => ({
        l,
        d: Math.hypot(l.x - sceneCenter.x, l.z - sceneCenter.z),
      }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 4);
    for (const item of ranked) {
      const light = new THREE.PointLight(0xffa447, 0, Math.min(42, Math.max(24, sceneRadius * 0.45)), 1.6);
      light.castShadow = false;
      light.userData.gtaoExclude = true;
      light.position.set(
        item.l.x + Math.sin(item.l.yaw) * 0.95,
        item.l.y + 4.3,
        item.l.z + Math.cos(item.l.yaw) * 0.95,
      );
      group.add(light);
      lampLights.push({ light });
      disposables.push(light);
    }
  }

  // Convex traffic mirrors (凸面镜)
  if (mirrors.length > 0) {
    const pole = new THREE.CylinderGeometry(0.04, 0.048, 2.55, 8);
    pole.translate(0, 1.275, 0);
    const collar = new THREE.CylinderGeometry(0.056, 0.056, 0.45, 8);
    collar.translate(0, 1.0, 0);
    const postGeo = mergeSimpleGeometries([pole, collar]);
    pole.dispose();
    collar.dispose();
    const postMat = new THREE.MeshStandardMaterial({ color: 0xc2c8cf, roughness: 0.42, metalness: 0.65 });
    const postInst = new THREE.InstancedMesh(postGeo, postMat, mirrors.length);
    postInst.castShadow = true;

    const hoodGeo = new THREE.CylinderGeometry(0.42, 0.44, 0.14, 18);
    hoodGeo.rotateX(Math.PI * 0.5);
    hoodGeo.translate(0, 2.45, 0.04);
    const hoodMat = new THREE.MeshStandardMaterial({ color: 0xe65b17, roughness: 0.42, metalness: 0.15 });
    const hoodInst = new THREE.InstancedMesh(hoodGeo, hoodMat, mirrors.length);
    hoodInst.castShadow = true;

    const mirrorGeo = new THREE.SphereGeometry(0.36, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.45);
    mirrorGeo.rotateX(Math.PI * 0.5);
    mirrorGeo.translate(0, 2.45, 0.08);
    const mirrorMat = new THREE.MeshStandardMaterial({
      color: 0xdce6f0,
      roughness: 0.08,
      metalness: 0.94,
      envMapIntensity: 2.5,
    });
    const mirrorInst = new THREE.InstancedMesh(mirrorGeo, mirrorMat, mirrors.length);

    for (let i = 0; i < mirrors.length; i += 1) {
      const m = mirrors[i];
      dummy.position.set(m.x, m.y, m.z);
      dummy.rotation.set(0, m.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      postInst.setMatrixAt(i, dummy.matrix);
      hoodInst.setMatrixAt(i, dummy.matrix);
      mirrorInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(postInst, hoodInst, mirrorInst);
    disposables.push(postGeo, postMat, hoodGeo, hoodMat, mirrorGeo, mirrorMat);
  }

  // Roadside traffic signs
  if (signs.length > 0) {
    const signPostGeo = new THREE.CylinderGeometry(0.036, 0.042, 2.45, 8);
    signPostGeo.translate(0, 1.225, 0);
    const signPostMat = new THREE.MeshStandardMaterial({ color: 0xb9c0c8, roughness: 0.45, metalness: 0.6 });
    const signPostInst = new THREE.InstancedMesh(signPostGeo, signPostMat, signs.length);
    signPostInst.castShadow = true;

    const signPlateGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.04, 18);
    signPlateGeo.rotateX(Math.PI * 0.5);
    signPlateGeo.translate(0, 2.25, 0.05);
    const signTex = createTrafficSignTexture();
    const signPlateMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: signTex,
      roughness: 0.48,
      metalness: 0.1,
    });
    const signPlateInst = new THREE.InstancedMesh(signPlateGeo, signPlateMat, signs.length);
    signPlateInst.castShadow = true;

    for (let i = 0; i < signs.length; i += 1) {
      const s = signs[i];
      dummy.position.set(s.x, s.y, s.z);
      dummy.rotation.set(0, s.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      signPostInst.setMatrixAt(i, dummy.matrix);
      signPlateInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(signPostInst, signPlateInst);
    disposables.push(signPostGeo, signPostMat, signPlateGeo, signPlateMat);
    if (signTex) disposables.push(signTex);
  }

  // Utility junction boxes
  if (utilities.length > 0) {
    const boxGeo = new THREE.BoxGeometry(0.72, 1.15, 0.48);
    boxGeo.translate(0, 0.575, 0);
    const boxMat = new THREE.MeshStandardMaterial({ color: 0x7d8791, roughness: 0.56, metalness: 0.4 });
    const boxInst = new THREE.InstancedMesh(boxGeo, boxMat, utilities.length);
    boxInst.castShadow = true;
    boxInst.receiveShadow = true;
    for (let i = 0; i < utilities.length; i += 1) {
      const u = utilities[i];
      dummy.position.set(u.x, u.y, u.z);
      dummy.rotation.set(0, u.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      boxInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(boxInst);
    disposables.push(boxGeo, boxMat);
  }

  // Roadside trash bins
  if (bins.length > 0) {
    const binGeo = new THREE.CylinderGeometry(0.22, 0.2, 0.78, 10);
    binGeo.translate(0, 0.39, 0);
    const binMat = new THREE.MeshStandardMaterial({ color: 0x3b5c46, roughness: 0.65, metalness: 0.15 });
    const binInst = new THREE.InstancedMesh(binGeo, binMat, bins.length);
    binInst.castShadow = true;
    binInst.receiveShadow = true;
    for (let i = 0; i < bins.length; i += 1) {
      const b = bins[i];
      dummy.position.set(b.x, b.y, b.z);
      dummy.rotation.set(0, b.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      binInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(binInst);
    disposables.push(binGeo, binMat);
  }

  // Safety bollards
  if (bollards.length > 0) {
    const b1 = new THREE.CylinderGeometry(0.065, 0.075, 0.75, 8);
    b1.translate(-0.28, 0.375, 0);
    const b2 = new THREE.CylinderGeometry(0.065, 0.075, 0.75, 8);
    b2.translate(0.28, 0.375, 0);
    const bolGeo = mergeSimpleGeometries([b1, b2]);
    b1.dispose();
    b2.dispose();
    const bolMat = new THREE.MeshStandardMaterial({ color: 0xd98c24, roughness: 0.45, metalness: 0.35 });
    const bolInst = new THREE.InstancedMesh(bolGeo, bolMat, bollards.length);
    bolInst.castShadow = true;
    for (let i = 0; i < bollards.length; i += 1) {
      const b = bollards[i];
      dummy.position.set(b.x, b.y, b.z);
      dummy.rotation.set(0, b.yaw + Math.PI * 0.5, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      bolInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(bolInst);
    disposables.push(bolGeo, bolMat);
  }

  // Iron manholes along road edges
  if (manholes.length > 0) {
    const mhGeo = new THREE.CylinderGeometry(0.38, 0.38, 0.025, 14);
    mhGeo.translate(0, 0.012, 0);
    const mhMat = new THREE.MeshStandardMaterial({
      color: 0x2c3036,
      roughness: 0.62,
      metalness: 0.55,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    const mhInst = new THREE.InstancedMesh(mhGeo, mhMat, manholes.length);
    mhInst.receiveShadow = true;
    mhInst.userData.gtaoExclude = true;
    for (let i = 0; i < manholes.length; i += 1) {
      const m = manholes[i];
      dummy.position.set(m.x, m.y, m.z);
      dummy.rotation.set(0, m.yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      mhInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(mhInst);
    disposables.push(mhGeo, mhMat);
  }

  // Roadside planters + wind-swaying shrubs
  let shrubInst: THREE.InstancedMesh | null = null;
  const shrubEntries: ShrubAnimEntry[] = [];
  if (shrubs.length > 0) {
    const planterGeo = new THREE.BoxGeometry(1.15, 0.36, 0.68);
    planterGeo.translate(0, 0.18, 0);
    const planterMat = new THREE.MeshStandardMaterial({ color: 0x878078, roughness: 0.88, metalness: 0.02 });
    const planterInst = new THREE.InstancedMesh(planterGeo, planterMat, shrubs.length);
    planterInst.castShadow = true;
    planterInst.receiveShadow = true;

    const c1 = new THREE.DodecahedronGeometry(0.34, 1);
    c1.translate(0, 0.28, 0);
    const c2 = new THREE.DodecahedronGeometry(0.26, 1);
    c2.translate(-0.28, 0.2, 0.04);
    const c3 = new THREE.DodecahedronGeometry(0.25, 1);
    c3.translate(0.28, 0.22, -0.04);
    const foliageGeo = mergeSimpleGeometries([c1, c2, c3]);
    c1.dispose();
    c2.dispose();
    c3.dispose();

    const foliageMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.84,
      metalness: 0.0,
    });
    shrubInst = new THREE.InstancedMesh(foliageGeo, foliageMat, shrubs.length);
    shrubInst.castShadow = true;
    shrubInst.receiveShadow = true;
    shrubInst.userData.gtaoExclude = true;

    const leafPalette = [new THREE.Color(0x4f7842), new THREE.Color(0x5c8848), new THREE.Color(0x41683a)];
    for (let i = 0; i < shrubs.length; i += 1) {
      const sh = shrubs[i];
      dummy.position.set(sh.x, sh.y, sh.z);
      dummy.rotation.set(0, sh.yaw + Math.PI * 0.5, 0);
      dummy.scale.setScalar(sh.scale);
      dummy.updateMatrix();
      planterInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(sh.x, sh.y + 0.34 * sh.scale, sh.z);
      dummy.updateMatrix();
      shrubInst.setMatrixAt(i, dummy.matrix);
      shrubInst.setColorAt(i, leafPalette[i % leafPalette.length]);

      shrubEntries.push({
        index: i,
        x: sh.x,
        y: sh.y + 0.34 * sh.scale,
        z: sh.z,
        baseScale: sh.scale,
        yaw: sh.yaw + Math.PI * 0.5,
        phase: i * 1.13,
      });
    }
    if (shrubInst.instanceColor) shrubInst.instanceColor.needsUpdate = true;
    group.add(planterInst, shrubInst);
    disposables.push(planterGeo, planterMat, foliageGeo, foliageMat);
  }

  // 3. Rooftop AC condenser units & vents
  const rooftopPlanned = planRooftopProps(flatRoofs, roofObstacles);
  const acUnits = rooftopPlanned.filter((r) => r.kind === "ac_unit");
  const vents = rooftopPlanned.filter((r) => r.kind === "vent_stack");

  if (acUnits.length > 0) {
    const { body, grille } = createAcUnitGeometry();
    const acBodyMat = new THREE.MeshStandardMaterial({ color: 0xd5dbe0, roughness: 0.52, metalness: 0.25 });
    const acGrilleMat = new THREE.MeshStandardMaterial({ color: 0x262c33, roughness: 0.6, metalness: 0.4 });
    const acBodyInst = new THREE.InstancedMesh(body, acBodyMat, acUnits.length);
    const acGrilleInst = new THREE.InstancedMesh(grille, acGrilleMat, acUnits.length);
    acBodyInst.castShadow = true;
    acBodyInst.receiveShadow = true;
    for (let i = 0; i < acUnits.length; i += 1) {
      const a = acUnits[i];
      dummy.position.set(a.x, a.y, a.z);
      dummy.rotation.set(0, a.yaw, 0);
      dummy.scale.setScalar(a.scale);
      dummy.updateMatrix();
      acBodyInst.setMatrixAt(i, dummy.matrix);
      acGrilleInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(acBodyInst, acGrilleInst);
    disposables.push(body, acBodyMat, grille, acGrilleMat);
  }

  if (vents.length > 0) {
    const stem = new THREE.CylinderGeometry(0.14, 0.16, 0.45, 10);
    stem.translate(0, 0.225, 0);
    const cap = new THREE.ConeGeometry(0.24, 0.12, 10);
    cap.translate(0, 0.51, 0);
    const ventGeo = mergeSimpleGeometries([stem, cap]);
    stem.dispose();
    cap.dispose();
    const ventMat = new THREE.MeshStandardMaterial({ color: 0x9fa7b0, roughness: 0.42, metalness: 0.6 });
    const ventInst = new THREE.InstancedMesh(ventGeo, ventMat, vents.length);
    ventInst.castShadow = true;
    for (let i = 0; i < vents.length; i += 1) {
      const v = vents[i];
      dummy.position.set(v.x, v.y, v.z);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.setScalar(v.scale);
      dummy.updateMatrix();
      ventInst.setMatrixAt(i, dummy.matrix);
    }
    group.add(ventInst);
    disposables.push(ventGeo, ventMat);
  }

  // 4. Cruising vehicles cleanly bounded by road-end clipping planes
  const clipPlanesPerSpine = spines.map((sp) => {
    const specs = computeRoadBoundaryClipPlanes(sp, 2.8);
    return specs.map((p) => new THREE.Plane(new THREE.Vector3(p.nx, p.ny, p.nz), p.constant));
  });
  const trafficGroup = new THREE.Group();
  trafficGroup.name = "dressing_cruising_traffic";
  group.add(trafficGroup);

  const vehicleRigs: VehicleRig[] = [];
  for (const agent of planTrafficAgents(spines)) {
    const planes = clipPlanesPerSpine[agent.spineIndex] ?? [];
    const rig = buildCruisingVehicleRig(agent, planes);
    trafficGroup.add(rig.root);
    vehicleRigs.push(rig);
    rig.root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.geometry) disposables.push(mesh.geometry);
    });
    disposables.push(...rig.bodyMaterials, rig.headlightMat, rig.taillightMat);
  }

  // 5. Soaring ambient birds circling high above the village
  const birdsGroup = new THREE.Group();
  birdsGroup.name = "dressing_ambient_birds";
  birdsGroup.userData.gtaoExclude = true;
  group.add(birdsGroup);

  const birdRigs: BirdRig[] = [];
  const birdBodyGeo = new THREE.ConeGeometry(0.08, 0.42, 5);
  birdBodyGeo.rotateX(Math.PI * 0.5);
  const birdWingGeo = new THREE.BoxGeometry(0.56, 0.025, 0.16);
  const birdMat = new THREE.MeshStandardMaterial({
    color: 0xf4f1ea,
    roughness: 0.72,
    metalness: 0.05,
  });
  disposables.push(birdBodyGeo, birdWingGeo, birdMat);

  const birdCount = 6;
  for (let i = 0; i < birdCount; i += 1) {
    const root = new THREE.Group();
    const body = new THREE.Mesh(birdBodyGeo, birdMat);
    const wingL = new THREE.Mesh(birdWingGeo, birdMat);
    wingL.position.set(-0.26, 0, 0);
    const wingR = new THREE.Mesh(birdWingGeo, birdMat);
    wingR.position.set(0.26, 0, 0);
    root.add(body, wingL, wingR);
    root.userData.gtaoExclude = true;
    birdsGroup.add(root);

    birdRigs.push({
      root,
      wingL,
      wingR,
      centerX: sceneCenter.x + (i - 2.5) * 8,
      centerZ: sceneCenter.z + ((i % 2 === 0 ? 1 : -1) * 9),
      radiusX: Math.min(48, Math.max(22, sceneRadius * 0.48 + i * 3.5)),
      radiusZ: Math.min(40, Math.max(18, sceneRadius * 0.36 + (i % 3) * 4)),
      altitude: 16 + (i % 3) * 4.5,
      speed: 0.18 + (i % 3) * 0.045,
      phase: i * 1.15,
      flapSpeed: 5.5 + (i % 3) * 0.8,
    });
  }

  markDressingHierarchy(group);

  let elapsed = 0;

  const updateTransformsOnly = (
    dtSec: number,
    motionEnabled: boolean,
    windFactor: number,
    duskFactor: number,
    nightMode: boolean,
    obstacles: ReadonlyArray<TrafficObstacle>,
  ) => {
    const dt = motionEnabled ? Math.min(0.05, Math.max(0.001, dtSec)) : 0;
    elapsed += dt;

    // Shrub gentle wind sway
    if (shrubInst && shrubEntries.length > 0 && dt > 0) {
      const swayAmp = 0.025 + Math.min(0.09, windFactor * 0.055);
      for (const entry of shrubEntries) {
        const tilt = Math.sin(elapsed * 2.1 + entry.phase) * swayAmp;
        dummy.position.set(entry.x, entry.y, entry.z);
        dummy.rotation.set(tilt * 0.6, entry.yaw, tilt);
        dummy.scale.setScalar(entry.baseScale);
        dummy.updateMatrix();
        shrubInst.setMatrixAt(entry.index, dummy.matrix);
      }
      shrubInst.instanceMatrix.needsUpdate = true;
    }

    // Cruising vehicles
    const glowDrive = nightMode ? 2.6 : duskFactor > 0.15 ? 0.55 + duskFactor * 1.5 : 0.25;
    for (const rig of vehicleRigs) {
      const spine = spines[rig.state.spineIndex];
      if (!spine) continue;
      const pose = stepTrafficAgent(rig.state, dt, spine, obstacles);
      const bob = dt > 0 ? Math.sin(elapsed * 9.0 + rig.bouncePhase) * 0.007 : 0;
      rig.root.position.set(pose.x, pose.y + bob, pose.z);
      rig.root.rotation.set(0, pose.yaw, 0);
      rig.root.visible = pose.alpha > 0.06;
      rig.headlightMat.emissiveIntensity = glowDrive;
      rig.taillightMat.emissiveIntensity = glowDrive * 0.85;
    }

    // Soaring birds
    for (const b of birdRigs) {
      const t = elapsed * b.speed + b.phase;
      const x = b.centerX + Math.cos(t) * b.radiusX;
      const z = b.centerZ + Math.sin(t) * b.radiusZ;
      const dx = -Math.sin(t) * b.radiusX * b.speed;
      const dz = Math.cos(t) * b.radiusZ * b.speed;
      const y = b.altitude + Math.sin(elapsed * 0.9 + b.phase) * 1.4;
      b.root.position.set(x, y, z);
      b.root.rotation.set(0, Math.atan2(dx, dz), -0.14);
      const flap = Math.sin(elapsed * b.flapSpeed + b.phase * 2.0) * 0.42;
      b.wingL.rotation.z = flap;
      b.wingR.rotation.z = -flap;
    }
  };

  // Place vehicles & birds at initial poses immediately (even before first tick)
  updateTransformsOnly(0, false, 0.3, 0, false, []);

  const applyLighting = ({
    enabled,
    duskFactor,
    nightMode,
    wetness,
  }: {
    enabled: boolean;
    duskFactor: number;
    nightMode: boolean;
    wetness: number;
  }) => {
    group.visible = enabled;
    if (!enabled) {
      for (const item of lampLights) item.light.intensity = 0;
      return;
    }

    const dusk = Math.min(1, Math.max(0, duskFactor));
    const lampGlow = nightMode ? 3.5 : dusk > 0.15 ? 0.25 + dusk * 2.2 : 0.05;
    if (lampBulbMat) {
      lampBulbMat.emissiveIntensity = lampGlow;
    }
    const poolIntensity = nightMode ? 22 : dusk > 0.25 ? dusk * 9.5 : 0;
    for (const item of lampLights) {
      item.light.intensity = poolIntensity;
    }

    const wet = Math.min(1, Math.max(0, wetness));
    for (const rig of vehicleRigs) {
      rig.bodyMaterials[0].roughness = THREE.MathUtils.lerp(0.34, 0.14, wet);
      rig.bodyMaterials[0].envMapIntensity = 1.5 + wet * 0.9;
    }
  };

  const update = (
    dtSec: number,
    state: {
      motionEnabled: boolean;
      windFactor: number;
      duskFactor: number;
      nightMode: boolean;
      obstacles: ReadonlyArray<TrafficObstacle>;
    },
  ) => {
    if (!group.visible) return;
    trafficGroup.visible = state.motionEnabled;
    birdsGroup.visible = state.motionEnabled;
    updateTransformsOnly(
      dtSec,
      state.motionEnabled,
      state.windFactor,
      state.duskFactor,
      state.nightMode,
      state.obstacles,
    );
  };

  const dispose = () => {
    for (const item of disposables) item.dispose();
  };

  return {
    group,
    stats: {
      roadCount: spines.length,
      crosswalks: crosswalks.length,
      streetlamps: lamps.length,
      convexMirrors: mirrors.length,
      signs: signs.length,
      shrubs: shrubs.length,
      rooftopProps: rooftopPlanned.length,
      vehicles: vehicleRigs.length,
      birds: birdRigs.length,
    },
    applyLighting,
    update,
    dispose,
  };
}
