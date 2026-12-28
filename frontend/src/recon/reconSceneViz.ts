/** Three.js UAV airframe, trajectory ribbon, 3D sensor frustum, target beacons, and dual-view runner. */

import * as THREE from "three";
import { createReconController } from "./flightPlanner";
import {
  createObstacleGrid,
  sampleSurfaceHeight,
  type ObstacleHeightGrid,
  type Triangle3D,
} from "./obstacleField";
import { detectTargetsFromInstanceBuffer, encodeInstanceIdRgb, scanInstanceIdBuffer, type InstancePixelStats } from "./perceptionEngine";
import { drawMilitaryPodHud, drawTpvHudOverlay } from "./podHudCanvas";
import type {
  PodDetection,
  ReconCameraRigFrame,
  ReconCameraRigPayload,
  ReconFramePose,
  ReconMissionConfig,
  ReconTargetDiscoveryRecord,
  SceneObstacleBox,
  TargetRegistryEntry,
  Vec3Tuple,
} from "./types";
import type { TacticalMapFlightPoint } from "./tacticalMapGeo";
import { clampNum, computeOpticalZoomRatio, normalizeReconConfig } from "./types";

export type SceneTargetItemRef = {
  id: string;
  object3d: THREE.Object3D;
};

export type ScenePropObstacleRef = {
  id: string;
  label: string;
  object3d: THREE.Object3D;
};

export type ReconProgressUpdate = {
  phase: "preparing" | "simulating" | "uploading" | "synthesizing";
  frame: number;
  totalFrames: number;
  stageLabel: string;
  discoveredCount: number;
  previewFpvDataUrl?: string;
  previewTpvDataUrl?: string;
};

export type CapturedFramePair = {
  index: number;
  fpvDataUrl: string;
  fpvRawDataUrl: string;
  fpvHudDataUrl: string;
  tpvDataUrl: string;
};

export type ReconSimulationResult = {
  frames: CapturedFramePair[];
  discoveries: ReconTargetDiscoveryRecord[];
  minClearanceM: number;
  totalDistanceM: number;
  usedFallbackPass: boolean;
  frameCount: number;
  fps: number;
  width: number;
  height: number;
  cameraRig: ReconCameraRigPayload;
};

const MAX_SAMPLED_TRIANGLES = 140_000;

/**
 * Sample static scene geometry (sceneBase, ground, and placed scene_props — excluding equipment targets)
 * into a 2.5D ObstacleHeightGrid for collision avoidance & LOS checks.
 */
export function buildObstacleGridFromThreeScene(params: {
  sceneBase: THREE.Object3D | null;
  ground: THREE.Object3D | null;
  propItems: ScenePropObstacleRef[];
  targets: TargetRegistryEntry[];
  groundSampler?: (x: number, z: number) => number;
}): ObstacleHeightGrid {
  const triangles: Triangle3D[] = [];
  const obstacleBoxes: SceneObstacleBox[] = [];
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  let baseGroundY = 0;

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const box = new THREE.Box3();

  const collectRoot = (root: THREE.Object3D | null, isGroundOnly = false) => {
    if (!root) return;
    root.updateMatrixWorld(true);
    box.setFromObject(root);
    if (!box.isEmpty()) {
      if (isGroundOnly) {
        baseGroundY = box.max.y;
      } else {
        minX = Math.min(minX, box.min.x);
        maxX = Math.max(maxX, box.max.x);
        minZ = Math.min(minZ, box.min.z);
        maxZ = Math.max(maxZ, box.max.z);
      }
    }
    if (isGroundOnly) return;

    root.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry) return;
      const pos = mesh.geometry.getAttribute("position");
      if (!pos || pos.count < 3) return;
      const idx = mesh.geometry.getIndex();
      const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      const step = triCount > MAX_SAMPLED_TRIANGLES ? Math.ceil(triCount / MAX_SAMPLED_TRIANGLES) : 1;

      for (let t = 0; t < triCount; t += step) {
        const i0 = idx ? idx.getX(t * 3) : t * 3;
        const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
        vA.fromBufferAttribute(pos, i0).applyMatrix4(mesh.matrixWorld);
        vB.fromBufferAttribute(pos, i1).applyMatrix4(mesh.matrixWorld);
        vC.fromBufferAttribute(pos, i2).applyMatrix4(mesh.matrixWorld);
        if (!Number.isFinite(vA.y) || !Number.isFinite(vB.y) || !Number.isFinite(vC.y)) continue;
        triangles.push([
          [vA.x, vA.y, vA.z],
          [vB.x, vB.y, vB.z],
          [vC.x, vC.y, vC.z],
        ]);
      }
    });
  };

  collectRoot(params.ground, true);
  collectRoot(params.sceneBase, false);

  for (const prop of params.propItems) {
    prop.object3d.updateMatrixWorld(true);
    const b = new THREE.Box3().setFromObject(prop.object3d);
    if (!b.isEmpty()) {
      obstacleBoxes.push({
        id: prop.id,
        label: prop.label,
        min: [b.min.x, b.min.y, b.min.z],
        max: [b.max.x, b.max.y, b.max.z],
      });
    }
  }

  for (const t of params.targets) {
    minX = Math.min(minX, t.center_xyz[0] - 80);
    maxX = Math.max(maxX, t.center_xyz[0] + 80);
    minZ = Math.min(minZ, t.center_xyz[2] - 80);
    maxZ = Math.max(maxZ, t.center_xyz[2] + 80);
  }

  if (!Number.isFinite(minX)) {
    minX = -110;
    maxX = 110;
    minZ = -110;
    maxZ = 110;
  }

  return createObstacleGrid({
    bounds: {
      minX: Math.min(minX, -90),
      maxX: Math.max(maxX, 90),
      minZ: Math.min(minZ, -90),
      maxZ: Math.max(maxZ, 90),
    },
    baseGroundY,
    groundSampler: params.groundSampler,
    obstacleBoxes,
    triangles,
    cellSize: 2.0,
  });
}

type ReconUavVisualRig = {
  root: THREE.Group;
  airframe: THREE.Group;
  turretBall: THREE.Group;
  rotors: THREE.Mesh[];
};

/** Multi-part articulated VTOL twin-boom reconnaissance UAV with belly EO/IR turret & rotors. */
function buildReconUavRig(): ReconUavVisualRig {
  const root = new THREE.Group();
  root.name = "recon_uav_root";
  const airframe = new THREE.Group();
  root.add(airframe);

  const hullMat = new THREE.MeshStandardMaterial({ color: 0xe3ebe6, roughness: 0.36, metalness: 0.25 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x252d31, roughness: 0.52, metalness: 0.45 });
  const wingMat = new THREE.MeshStandardMaterial({ color: 0xcbd8d1, roughness: 0.4, metalness: 0.22 });
  const lensMat = new THREE.MeshStandardMaterial({
    color: 0x102833,
    emissive: 0x164a5e,
    emissiveIntensity: 0.65,
    roughness: 0.12,
    metalness: 0.85,
  });
  const navPortMat = new THREE.MeshStandardMaterial({
    name: "uav_nav_port",
    color: 0xff4040,
    emissive: 0xff2a2a,
    emissiveIntensity: 2.2,
    roughness: 0.2,
  });
  const navStbdMat = new THREE.MeshStandardMaterial({
    name: "uav_nav_stbd",
    color: 0x3dff74,
    emissive: 0x26eb5f,
    emissiveIntensity: 2.2,
    roughness: 0.2,
  });
  const navStrobeMat = new THREE.MeshStandardMaterial({
    name: "uav_nav_strobe",
    color: 0xfff5d6,
    emissive: 0xffe49e,
    emissiveIntensity: 2.0,
    roughness: 0.2,
  });
  const rotorMat = new THREE.MeshBasicMaterial({
    color: 0xbfefff,
    transparent: true,
    opacity: 0.38,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  // Forward fuselage (-Z forward in local space)
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.34, 2.35, 14), hullMat);
  body.rotation.x = Math.PI * 0.5;
  airframe.add(body);

  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.95, 14), darkMat);
  nose.rotation.x = -Math.PI * 0.5;
  nose.position.set(0, -0.02, -1.62);
  airframe.add(nose);

  const dorsalBump = new THREE.Mesh(new THREE.SphereGeometry(0.29, 12, 10), wingMat);
  dorsalBump.scale.set(0.95, 0.55, 1.9);
  dorsalBump.position.set(0, 0.16, -0.2);
  airframe.add(dorsalBump);

  const dorsalStrobe = new THREE.Mesh(new THREE.SphereGeometry(0.08, 8, 8), navStrobeMat);
  dorsalStrobe.position.set(0, 0.34, 0.12);
  airframe.add(dorsalStrobe);

  // High-aspect-ratio main wing
  const wing = new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.08, 0.72), wingMat);
  wing.position.set(0, 0.12, -0.05);
  airframe.add(wing);

  for (const side of [-1, 1]) {
    const winglet = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.38, 0.45), darkMat);
    winglet.position.set(side * 2.82, 0.28, 0.04);
    winglet.rotation.z = -side * 0.28;
    airframe.add(winglet);

    const tipLed = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 8), side < 0 ? navPortMat : navStbdMat);
    tipLed.position.set(side * 2.85, 0.45, 0.04);
    airframe.add(tipLed);

    // Twin VTOL booms
    const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 3.1, 8), darkMat);
    boom.rotation.x = Math.PI * 0.5;
    boom.position.set(side * 1.15, 0.08, 0.65);
    airframe.add(boom);

    // Inverted V-tail fins
    const vFin = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.85, 0.52), wingMat);
    vFin.position.set(side * 0.78, 0.36, 2.08);
    vFin.rotation.z = side * 0.62;
    airframe.add(vFin);
  }

  // Stabilizer crossbar
  const hTail = new THREE.Mesh(new THREE.BoxGeometry(2.3, 0.06, 0.36), wingMat);
  hTail.position.set(0, 0.62, 2.12);
  airframe.add(hTail);

  // 4 VTOL lift rotors + pusher prop
  const rotors: THREE.Mesh[] = [];
  const rotorCoords: Array<[number, number, number]> = [
    [-1.15, 0.24, -0.85],
    [1.15, 0.24, -0.85],
    [-1.15, 0.24, 1.45],
    [1.15, 0.24, 1.45],
  ];
  for (const [rx, ry, rz] of rotorCoords) {
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.12, 8), darkMat);
    hub.position.set(rx, ry - 0.04, rz);
    airframe.add(hub);
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.56, 18), rotorMat);
    disc.rotation.x = -Math.PI * 0.5;
    disc.position.set(rx, ry + 0.03, rz);
    airframe.add(disc);
    rotors.push(disc);
  }

  const pusher = new THREE.Mesh(new THREE.CircleGeometry(0.45, 16), rotorMat);
  pusher.position.set(0, 0.06, 1.25);
  airframe.add(pusher);
  rotors.push(pusher);

  // Gimbal EO/IR turret under forward belly (Object3D.lookAt points +Z toward target)
  const turretBall = new THREE.Group();
  turretBall.position.set(0, -0.34, -0.68);
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.24, 14, 12), darkMat);
  turretBall.add(sphere);
  const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 0.16, 12), lensMat);
  lensBarrel.rotation.x = Math.PI * 0.5;
  lensBarrel.position.set(0, 0, 0.2);
  turretBall.add(lensBarrel);
  root.add(turretBall);

  root.traverse((obj) => {
    obj.userData.reconHelper = true;
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.castShadow = false;
      mesh.receiveShadow = false;
    }
  });

  return { root, airframe, turretBall, rotors };
}

/** Smooth 3D trajectory ribbon geometry built upfront and incrementally revealed via setDrawRange. */
function buildFlownRibbon(maxFrames: number): {
  mesh: THREE.Mesh;
  updatePoint: (index: number, pos: Vec3Tuple, tangent: Vec3Tuple, isLocked: boolean) => void;
} {
  const maxVerts = maxFrames * 2;
  const positions = new Float32Array(maxVerts * 3);
  const colors = new Float32Array(maxVerts * 3);
  const indices: number[] = [];
  for (let i = 0; i < maxFrames - 1; i += 1) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    indices.push(a, c, b, b, c, d);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.setIndex(indices);
  geom.setDrawRange(0, 0);

  const mat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 15;
  mesh.userData.reconHelper = true;

  const colSearch = new THREE.Color(0x4deeea);
  const colLock = new THREE.Color(0xc9ff57);

  return {
    mesh,
    updatePoint(index, pos, tangent, isLocked) {
      if (index < 0 || index >= maxFrames) return;
      const hx = -tangent[2];
      const hz = tangent[0];
      const hLen = Math.hypot(hx, hz) || 1;
      const halfWidth = isLocked ? 0.55 : 0.42;
      const ox = (hx / hLen) * halfWidth;
      const oz = (hz / hLen) * halfWidth;

      const vIdx = index * 6;
      positions[vIdx] = pos[0] - ox;
      positions[vIdx + 1] = pos[1];
      positions[vIdx + 2] = pos[2] - oz;
      positions[vIdx + 3] = pos[0] + ox;
      positions[vIdx + 4] = pos[1];
      positions[vIdx + 5] = pos[2] + oz;

      const c = isLocked ? colLock : colSearch;
      colors[vIdx] = c.r;
      colors[vIdx + 1] = c.g;
      colors[vIdx + 2] = c.b;
      colors[vIdx + 3] = c.r;
      colors[vIdx + 4] = c.g;
      colors[vIdx + 5] = c.b;

      geom.attributes.position.needsUpdate = true;
      geom.attributes.color.needsUpdate = true;
      geom.setDrawRange(0, Math.max(0, (index - 0) * 6));
    },
  };
}

/** Translucent 3D sensor frustum pyramid & ground-footprint polygon driven by live podCamera rays. */
function buildSensorFrustumVisual(grid: ObstacleHeightGrid): {
  group: THREE.Group;
  lastFootprintXZ: Array<[number, number]>;
  update: (podCam: THREE.PerspectiveCamera, isLocked: boolean) => void;
} {
  const group = new THREE.Group();
  group.userData.reconHelper = true;

  // 5 vertices: [apex, BL, BR, TR, TL]
  const fillPos = new Float32Array(5 * 3);
  const fillGeom = new THREE.BufferGeometry();
  fillGeom.setAttribute("position", new THREE.BufferAttribute(fillPos, 3));
  fillGeom.setIndex([
    0, 1, 2,
    0, 2, 3,
    0, 3, 4,
    0, 4, 1,
    1, 3, 2,
    1, 4, 3,
  ]);
  const fillMat = new THREE.MeshBasicMaterial({
    color: 0x4deeea,
    transparent: true,
    opacity: 0.11,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const fillMesh = new THREE.Mesh(fillGeom, fillMat);
  fillMesh.frustumCulled = false;
  fillMesh.renderOrder = 12;
  group.add(fillMesh);

  // 8 line segments (16 vertices): 4 side rays + 4 footprint polygon perimeter edges
  const edgePos = new Float32Array(16 * 3);
  const edgeGeom = new THREE.BufferGeometry();
  edgeGeom.setAttribute("position", new THREE.BufferAttribute(edgePos, 3));
  const edgeMat = new THREE.LineBasicMaterial({
    color: 0x7cf2d8,
    transparent: true,
    opacity: 0.78,
  });
  const edgeLines = new THREE.LineSegments(edgeGeom, edgeMat);
  edgeLines.frustumCulled = false;
  edgeLines.renderOrder = 14;
  group.add(edgeLines);

  const ndcCorners: Array<[number, number]> = [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];
  const rayVec = new THREE.Vector3();

  const traceCornerRay = (origin: THREE.Vector3, dir: THREE.Vector3): Vec3Tuple => {
    const maxLen = 180;
    const steps = 36;
    let prevT = 4;
    for (let i = 1; i <= steps; i += 1) {
      const t = (i / steps) * maxLen;
      const px = origin.x + dir.x * t;
      const py = origin.y + dir.y * t;
      const pz = origin.z + dir.z * t;
      const surf = sampleSurfaceHeight(grid, px, pz);
      if (py <= surf + 0.15) {
        const prevY = origin.y + dir.y * prevT;
        const prevSurf = sampleSurfaceHeight(grid, origin.x + dir.x * prevT, origin.z + dir.z * prevT);
        const f = clampNum((prevY - prevSurf) / Math.max(1e-4, (prevY - prevSurf) - (py - surf)), 0, 1);
        const hitT = prevT + (t - prevT) * f;
        return [origin.x + dir.x * hitT, sampleSurfaceHeight(grid, origin.x + dir.x * hitT, origin.z + dir.z * hitT) + 0.2, origin.z + dir.z * hitT];
      }
      prevT = t;
    }
    return [origin.x + dir.x * maxLen, origin.y + dir.y * maxLen, origin.z + dir.z * maxLen];
  };

  const lastFootprintXZ: Array<[number, number]> = [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
  ];

  return {
    group,
    lastFootprintXZ,
    update(podCam, isLocked) {
      podCam.updateMatrixWorld();
      const corners: Vec3Tuple[] = [];
      for (let i = 0; i < ndcCorners.length; i += 1) {
        const [nx, ny] = ndcCorners[i];
        rayVec.set(nx, ny, 0.5).unproject(podCam).sub(podCam.position).normalize();
        const hit = traceCornerRay(podCam.position, rayVec);
        corners.push(hit);
        lastFootprintXZ[i] = [Math.round(hit[0] * 100) / 100, Math.round(hit[2] * 100) / 100];
      }

      const o = podCam.position;
      fillPos[0] = o.x;
      fillPos[1] = o.y;
      fillPos[2] = o.z;
      for (let i = 0; i < 4; i += 1) {
        fillPos[(i + 1) * 3] = corners[i][0];
        fillPos[(i + 1) * 3 + 1] = corners[i][1];
        fillPos[(i + 1) * 3 + 2] = corners[i][2];
      }
      fillGeom.attributes.position.needsUpdate = true;

      // Edges: 4 rays from apex + 4 perimeter segments
      let k = 0;
      for (let i = 0; i < 4; i += 1) {
        edgePos[k++] = o.x;
        edgePos[k++] = o.y;
        edgePos[k++] = o.z;
        edgePos[k++] = corners[i][0];
        edgePos[k++] = corners[i][1];
        edgePos[k++] = corners[i][2];
      }
      for (let i = 0; i < 4; i += 1) {
        const next = corners[(i + 1) % 4];
        edgePos[k++] = corners[i][0];
        edgePos[k++] = corners[i][1];
        edgePos[k++] = corners[i][2];
        edgePos[k++] = next[0];
        edgePos[k++] = next[1];
        edgePos[k++] = next[2];
      }
      edgeGeom.attributes.position.needsUpdate = true;

      const colorHex = isLocked ? 0xc9ff57 : 0x4deeea;
      fillMat.color.setHex(colorHex);
      fillMat.opacity = isLocked ? 0.14 : 0.1;
      edgeMat.color.setHex(colorHex);
    },
  };
}

type TargetBeaconVisual = {
  id: string;
  group: THREE.Group;
  ringMat: THREE.MeshBasicMaterial;
  diamondMat: THREE.MeshBasicMaterial;
  bracketMat: THREE.LineBasicMaterial;
};

function buildTargetBeacons(targets: TargetRegistryEntry[]): TargetBeaconVisual[] {
  return targets.map((t) => {
    const group = new THREE.Group();
    group.userData.reconHelper = true;
    group.userData.excludeFromOcclusion = true;
    const span = Math.max(t.bbox_size[0], t.bbox_size[2], 3.0);
    const hw = Math.max(1.6, t.bbox_size[0] * 0.5 + 0.9);
    const hd = Math.max(1.6, t.bbox_size[2] * 0.5 + 0.9);
    const arm = Math.min(1.8, Math.max(0.95, span * 0.25));
    const groundY = t.base_xyz[1] + 0.18;

    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xffbe42,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(new THREE.RingGeometry(span * 0.62, span * 0.74, 28), ringMat);
    ring.rotation.x = -Math.PI * 0.5;
    ring.position.set(t.base_xyz[0], groundY, t.base_xyz[2]);
    group.add(ring);

    const diamondMat = new THREE.MeshBasicMaterial({ color: 0xffbe42 });
    const diamond = new THREE.Mesh(new THREE.OctahedronGeometry(0.95, 0), diamondMat);
    diamond.position.set(t.center_xyz[0], t.world_max[1] + 2.8, t.center_xyz[2]);
    group.add(diamond);

    // 4 ground tactical L-brackets around target footprint.
    const cx = t.base_xyz[0];
    const cz = t.base_xyz[2];
    const by = t.base_xyz[1] + 0.22;
    const bracketVerts: number[] = [];
    for (const [sx, sz] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ]) {
      const px = cx + sx * hw;
      const pz = cz + sz * hd;
      bracketVerts.push(px, by, pz, px - sx * arm, by, pz);
      bracketVerts.push(px, by, pz, px, by, pz - sz * arm);
    }
    const bracketGeom = new THREE.BufferGeometry();
    bracketGeom.setAttribute("position", new THREE.Float32BufferAttribute(bracketVerts, 3));
    const bracketMat = new THREE.LineBasicMaterial({
      color: 0xffbe42,
      transparent: true,
      opacity: 0.9,
    });
    const brackets = new THREE.LineSegments(bracketGeom, bracketMat);
    brackets.renderOrder = 14;
    group.add(brackets);

    // Radar / SAM threat envelope ring on ground for radar, air-defense & TEL units.
    const tagStr = `${t.asset_code} ${t.category} ${t.label}`;
    const isRadar = /radar|雷达/i.test(tagStr);
    const isSamOrMissile = /sam|missile|防空|导弹/i.test(tagStr);
    if (isRadar || isSamOrMissile) {
      const envRadius = isRadar ? 24 : 20;
      const envColor = isRadar ? 0x38d8ff : 0xff5b4d;
      const envFillMat = new THREE.MeshBasicMaterial({
        color: envColor,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const envFill = new THREE.Mesh(new THREE.RingGeometry(envRadius * 0.92, envRadius, 48), envFillMat);
      envFill.rotation.x = -Math.PI * 0.5;
      envFill.position.set(cx, t.base_xyz[1] + 0.15, cz);
      envFill.renderOrder = 11;
      group.add(envFill);

      const segs = 48;
      const loopPts: THREE.Vector3[] = [];
      for (let i = 0; i < segs; i += 1) {
        const th = (i / segs) * Math.PI * 2;
        loopPts.push(new THREE.Vector3(cx + Math.cos(th) * envRadius, t.base_xyz[1] + 0.17, cz + Math.sin(th) * envRadius));
      }
      const envLineGeom = new THREE.BufferGeometry().setFromPoints(loopPts);
      const envLineMat = new THREE.LineBasicMaterial({
        color: envColor,
        transparent: true,
        opacity: 0.55,
      });
      const envLoop = new THREE.LineLoop(envLineGeom, envLineMat);
      envLoop.renderOrder = 13;
      group.add(envLoop);
    }

    group.traverse((obj) => {
      obj.userData.reconHelper = true;
      obj.userData.excludeFromOcclusion = true;
    });

    return { id: t.id, group, ringMat, diamondMat, bracketMat };
  });
}

function createIdMaterial(
  original: THREE.Material,
  rgb: [number, number, number],
  pool: THREE.Material[],
): THREE.ShaderMaterial {
  const std = original as THREE.MeshStandardMaterial;
  const tex = std.alphaMap ?? std.map ?? null;
  const hasCutout = std.alphaTest > 0 && Boolean(tex);
  const mat = new THREE.ShaderMaterial({
    side: original.side,
    toneMapped: false,
    uniforms: {
      uIdColor: { value: new THREE.Vector3(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255) },
      uUseMap: { value: hasCutout ? 1 : 0 },
      uUseAlphaOnly: { value: std.alphaMap ? 1 : 0 },
      uCutoutMap: { value: tex },
      uAlphaTest: { value: std.alphaTest || 0.5 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uIdColor;
      uniform int uUseMap;
      uniform int uUseAlphaOnly;
      uniform sampler2D uCutoutMap;
      uniform float uAlphaTest;
      varying vec2 vUv;
      void main() {
        if (uUseMap == 1) {
          vec4 px = texture2D(uCutoutMap, vUv);
          float alpha = uUseAlphaOnly == 1 ? px.r : px.a;
          if (alpha < uAlphaTest) discard;
        }
        gl_FragColor = vec4(uIdColor, 1.0);
      }
    `,
  });
  pool.push(mat);
  return mat;
}

function measurePodDetections(params: {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  podCam: THREE.PerspectiveCamera;
  idTarget: THREE.WebGLRenderTarget;
  pixelBuf: Uint8Array;
  detWidth: number;
  detHeight: number;
  outWidth: number;
  outHeight: number;
  occluders: Array<THREE.Object3D | null>;
  targetRefs: SceneTargetItemRef[];
  targets: TargetRegistryEntry[];
  uavPos: Vec3Tuple;
  lockedTargetId: string | null;
  skyDome: THREE.Object3D | null;
  gridHelper: THREE.Object3D | null;
  sceneSplat: THREE.Object3D | null;
  shadowCatcherMat: THREE.Material | null;
}): PodDetection[] {
  const { renderer, scene, podCam, idTarget, pixelBuf, detWidth, detHeight, targets, targetRefs } = params;
  if (!targets.length || !targetRefs.length) return [];

  const prevTarget = renderer.getRenderTarget();
  const prevBg = scene.background;
  const prevFog = scene.fog;
  const prevSky = params.skyDome?.visible ?? false;
  const prevGrid = params.gridHelper?.visible ?? false;
  const prevSplat = params.sceneSplat?.visible ?? false;
  const prevTone = renderer.toneMapping;
  const prevExp = renderer.toneMappingExposure;
  const prevClearColor = renderer.getClearColor(new THREE.Color());
  const prevClearAlpha = renderer.getClearAlpha();

  const savedMeshes: Array<{ mesh: THREE.Mesh; material: THREE.Material | THREE.Material[]; visible: boolean }> = [];
  const excludedObjects: Array<{ obj: THREE.Object3D; visible: boolean }> = [];
  for (const child of scene.children) {
    if (child.userData.excludeFromOcclusion === true) {
      excludedObjects.push({ obj: child, visible: child.visible });
      child.visible = false;
    }
  }
  const tempMats: THREE.Material[] = [];

  try {
    const swapGroup = (root: THREE.Object3D | null | undefined, rgb: [number, number, number]) => {
      if (!root) return;
      root.traverse((child) => {
        const m = child as THREE.Mesh;
        if (!m.isMesh) return;
        savedMeshes.push({ mesh: m, material: m.material, visible: m.visible });
        if (m.material === params.shadowCatcherMat) {
          m.visible = false;
          return;
        }
        m.material = Array.isArray(m.material)
          ? m.material.map((entry) => createIdMaterial(entry, rgb, tempMats))
          : createIdMaterial(m.material, rgb, tempMats);
      });
    };

    for (const occ of params.occluders) swapGroup(occ, [0, 0, 0]);
    targetRefs.forEach((ref, idx) => swapGroup(ref.object3d, encodeInstanceIdRgb(idx + 1)));

    scene.background = null;
    scene.fog = null;
    if (params.skyDome) params.skyDome.visible = false;
    if (params.gridHelper) params.gridHelper.visible = false;
    if (params.sceneSplat) params.sceneSplat.visible = false;
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.toneMappingExposure = 1;
    renderer.setRenderTarget(idTarget);
    renderer.setClearColor(0x000000, 1);

    // Pass A: all occluders + targets
    renderer.clear(true, true, true);
    renderer.render(scene, podCam);
    renderer.readRenderTargetPixels(idTarget, 0, 0, detWidth, detHeight, pixelBuf);
    const occludedStats = scanInstanceIdBuffer(pixelBuf, detWidth, detHeight, targetRefs.length, true);

    // Pass B: unoccluded mask strictly for targets that actually have visible pixels in Pass A
    const unoccludedStats: InstancePixelStats[] = occludedStats.map((s) => ({ ...s }));
    const visibleIndices = occludedStats
      .map((s, idx) => (s.pixels >= 12 ? idx : -1))
      .filter((idx) => idx >= 0);

    if (visibleIndices.length > 0) {
      const prevOccVis = params.occluders.map((o) => o?.visible ?? false);
      const prevItemVis = targetRefs.map((t) => t.object3d.visible);
      for (const o of params.occluders) if (o) o.visible = false;
      try {
        for (const idx of visibleIndices) {
          targetRefs.forEach((entry, j) => {
            entry.object3d.visible = j === idx && (prevItemVis[j] ?? true);
          });
          renderer.clear(true, true, true);
          renderer.render(scene, podCam);
          renderer.readRenderTargetPixels(idTarget, 0, 0, detWidth, detHeight, pixelBuf);
          const single = scanInstanceIdBuffer(pixelBuf, detWidth, detHeight, targetRefs.length, true);
          unoccludedStats[idx] = single[idx];
        }
      } finally {
        params.occluders.forEach((o, j) => {
          if (o) o.visible = prevOccVis[j] ?? false;
        });
        targetRefs.forEach((entry, j) => {
          entry.object3d.visible = prevItemVis[j] ?? true;
        });
      }
    }

    const { detections } = detectTargetsFromInstanceBuffer({
      occludedRgba: pixelBuf,
      unoccludedStats,
      bufWidth: detWidth,
      bufHeight: detHeight,
      outWidth: params.outWidth,
      outHeight: params.outHeight,
      targets,
      uavPos: params.uavPos,
      lockedTargetId: params.lockedTargetId,
      maxOcclusionRatio: 0.8,
      minVisiblePixels: 12,
    });
    return detections;
  } finally {
    for (const entry of savedMeshes) {
      entry.mesh.material = entry.material;
      entry.mesh.visible = entry.visible;
    }
    for (const entry of excludedObjects) entry.obj.visible = entry.visible;
    for (const m of tempMats) m.dispose();
    scene.background = prevBg;
    scene.fog = prevFog;
    if (params.skyDome) params.skyDome.visible = prevSky;
    if (params.gridHelper) params.gridHelper.visible = prevGrid;
    if (params.sceneSplat) params.sceneSplat.visible = prevSplat;
    renderer.toneMapping = prevTone;
    renderer.toneMappingExposure = prevExp;
    renderer.setClearColor(prevClearColor, prevClearAlpha);
    renderer.setRenderTarget(prevTarget);
  }
}

export type ExecuteReconParams = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  editorCamera: THREE.PerspectiveCamera;
  renderView: (cam: THREE.PerspectiveCamera) => void;
  resizeForRender: (width: number, height: number, pixelRatio: number) => void;
  restoreAfterRender: () => void;
  sceneBase: THREE.Object3D | null;
  ground: THREE.Object3D | null;
  skyDome: THREE.Object3D | null;
  gridHelper: THREE.Object3D | null;
  sceneSplat: THREE.Object3D | null;
  shadowCatcherMat: THREE.Material | null;
  targetRefs: SceneTargetItemRef[];
  propRefs: ScenePropObstacleRef[];
  targets: TargetRegistryEntry[];
  config: Partial<ReconMissionConfig>;
  groundSampler?: (x: number, z: number) => number;
  shouldCancel: () => boolean;
  onProgress: (info: ReconProgressUpdate) => void;
};

/**
 * Run closed-loop fixed-timestep UAV flight, pod Instance-ID perception, and dual-view rendering
 * (`pod_fpv` + `global_tpv`) ready for backend H.264 FFmpeg synthesis.
 */
export async function executeReconMissionCapture(params: ExecuteReconParams): Promise<ReconSimulationResult> {
  const config = normalizeReconConfig(params.config);
  const { width, height, fps } = config;

  params.onProgress({
    phase: "preparing",
    frame: 0,
    totalFrames: fps * 12,
    stageLabel: "构建三维地形与建筑障碍高度场…",
    discoveredCount: 0,
  });

  const grid = buildObstacleGridFromThreeScene({
    sceneBase: params.sceneBase,
    ground: params.ground,
    propItems: params.propRefs,
    targets: params.targets,
    groundSampler: params.groundSampler,
  });
  const controller = createReconController(config, params.targets, grid);

  // Offscreen 16:9 Instance-ID render target for fast fixed-step pod detection
  const detWidth = 480;
  const detHeight = 270;
  const idTarget = new THREE.WebGLRenderTarget(detWidth, detHeight, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: true,
    samples: 0,
  });
  const pixelBuf = new Uint8Array(detWidth * detHeight * 4);

  const podCam = new THREE.PerspectiveCamera(config.fovWide, width / height, 0.35, 1600);
  const tpvCam = new THREE.PerspectiveCamera(42, width / height, 0.8, 2200);

  // Build 3D mission overview overlays
  const helperRoot = new THREE.Group();
  helperRoot.userData.reconHelper = true;
  const uavRig = buildReconUavRig();
  helperRoot.add(uavRig.root);

  // Subtle Stage 1 planned path guide
  const planPoints = controller.cruisePlan.samples.map((s) => new THREE.Vector3(s.pos[0], s.pos[1], s.pos[2]));
  const planLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(planPoints.length ? planPoints : [new THREE.Vector3(), new THREE.Vector3(0, 40, 0)]),
    new THREE.LineDashedMaterial({ color: 0x9ab8c2, transparent: true, opacity: 0.45, dashSize: 3.4, gapSize: 2.2 }),
  );
  planLine.computeLineDistances();
  planLine.userData.reconHelper = true;
  helperRoot.add(planLine);

  const flownRibbon = buildFlownRibbon(controller.maxFrames + 8);
  helperRoot.add(flownRibbon.mesh);

  const frustumViz = buildSensorFrustumVisual(grid);
  helperRoot.add(frustumViz.group);

  const beacons = buildTargetBeacons(params.targets);
  for (const b of beacons) helperRoot.add(b.group);

  params.scene.add(helperRoot);

  // Compute global overview anchor bounding all targets + cruise route
  const missionBounds = new THREE.Box3();
  for (const p of planPoints) missionBounds.expandByPoint(p);
  for (const t of params.targets) {
    missionBounds.expandByPoint(new THREE.Vector3(...t.center_xyz));
  }
  if (missionBounds.isEmpty()) {
    missionBounds.setFromCenterAndSize(new THREE.Vector3(0, 10, 0), new THREE.Vector3(90, 50, 90));
  }
  const overviewCenter = missionBounds.getCenter(new THREE.Vector3());
  const overviewSpan = Math.max(55, Math.hypot(missionBounds.max.x - missionBounds.min.x, missionBounds.max.z - missionBounds.min.z));
  const tpvOffset = new THREE.Vector3(overviewSpan * 0.54, clampNum(overviewSpan * 0.66, 62, 175), overviewSpan * 0.78);
  const smoothTpvTarget = overviewCenter.clone();
  const smoothTpvPos = overviewCenter.clone().add(tpvOffset);

  // Prepare reusable 2D canvases for clean WebGL raw plate, transparent RGBA vector HUD, and composited thumbnails
  const fpvRawCanvas = document.createElement("canvas");
  fpvRawCanvas.width = width;
  fpvRawCanvas.height = height;
  const fpvRawCtx = fpvRawCanvas.getContext("2d")!;

  const fpvHudCanvas = document.createElement("canvas");
  fpvHudCanvas.width = width;
  fpvHudCanvas.height = height;
  const fpvHudCtx = fpvHudCanvas.getContext("2d")!;

  const fpvCanvas = document.createElement("canvas");
  fpvCanvas.width = width;
  fpvCanvas.height = height;
  const fpvCtx = fpvCanvas.getContext("2d")!;

  const tpvCanvas = document.createElement("canvas");
  tpvCanvas.width = width;
  tpvCanvas.height = height;
  const tpvCtx = tpvCanvas.getContext("2d")!;

  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = 320;
  thumbCanvas.height = 180;
  const thumbCtx = thumbCanvas.getContext("2d")!;

  const occluders: Array<THREE.Object3D | null> = [
    params.sceneBase,
    params.ground,
    ...params.propRefs.map((p) => p.object3d),
  ];
  const targetRefs = params.targets
    .map((t) => params.targetRefs.find((r) => r.id === t.id))
    .filter((r): r is SceneTargetItemRef => Boolean(r));

  const discoveryMap = new Map<string, ReconTargetDiscoveryRecord>();
  const frames: CapturedFramePair[] = [];
  const rigFrames: ReconCameraRigFrame[] = [];
  let minClearanceM = Number.POSITIVE_INFINITY;
  let totalDistanceM = 0;
  let usedFallbackPass = false;
  let lastDetections: PodDetection[] = [];
  let prevPose: ReconFramePose | null = null;

  const eulerHelper = new THREE.Euler(0, 0, 0, "YXZ");
  const lookTargetVec = new THREE.Vector3();

  params.resizeForRender(width, height, 1);

  try {
    let idx = 0;
    while (idx < controller.maxFrames) {
      if (params.shouldCancel()) {
        throw new Error("任务推演已取消");
      }

      // 1. Step closed-loop UAV + gimbal flight controller from latest detections
      const pose = controller.step(lastDetections);
      if (pose.groundClearanceM < minClearanceM) minClearanceM = pose.groundClearanceM;
      if (prevPose) {
        totalDistanceM += Math.hypot(
          pose.uavPos[0] - prevPose.uavPos[0],
          pose.uavPos[1] - prevPose.uavPos[1],
          pose.uavPos[2] - prevPose.uavPos[2],
        );
      }
      prevPose = pose;
      usedFallbackPass = usedFallbackPass || pose.usedFallbackPass;

      // Sync Pod camera to UAV gimbal pose & FOV
      podCam.position.set(pose.uavPos[0], pose.uavPos[1], pose.uavPos[2]);
      podCam.quaternion.set(pose.gimbalQuat[0], pose.gimbalQuat[1], pose.gimbalQuat[2], pose.gimbalQuat[3]);
      podCam.fov = pose.fovDeg;
      podCam.updateProjectionMatrix();
      podCam.updateMatrixWorld();

      // 2. Fixed-step Instance-ID perception on Pod view (helperRoot hidden!)
      helperRoot.visible = false;
      if (idx % config.detectionIntervalFrames === 0 || pose.stage === "STAGE2_ORBIT") {
        lastDetections = measurePodDetections({
          renderer: params.renderer,
          scene: params.scene,
          podCam,
          idTarget,
          pixelBuf,
          detWidth,
          detHeight,
          outWidth: width,
          outHeight: height,
          occluders,
          targetRefs,
          targets: params.targets,
          uavPos: pose.uavPos,
          lockedTargetId: pose.lockedTargetId,
          skyDome: params.skyDome,
          gridHelper: params.gridHelper,
          sceneSplat: params.sceneSplat,
          shadowCatcherMat: params.shadowCatcherMat,
        });
      } else {
        // Keep lock flag & slant range synchronized on non-detector interstitial frames
        lastDetections = lastDetections.map((d) => {
          const tgt = params.targets.find((t) => t.id === d.targetId);
          const sr = tgt
            ? Math.round(
                Math.hypot(
                  tgt.center_xyz[0] - pose.uavPos[0],
                  tgt.center_xyz[1] - pose.uavPos[1],
                  tgt.center_xyz[2] - pose.uavPos[2],
                ) * 10,
              ) / 10
            : d.slantRangeM;
          return { ...d, locked: d.targetId === pose.lockedTargetId, slantRangeM: sr };
        });
      }

      // 3. Render clean Pod FPV plate + separate transparent RGBA military EO/IR HUD layer
      params.renderView(podCam);
      fpvRawCtx.clearRect(0, 0, width, height);
      fpvRawCtx.drawImage(params.renderer.domElement, 0, 0, width, height);

      const lockedTargetEntry = pose.lockedTargetId
        ? params.targets.find((t) => t.id === pose.lockedTargetId) ?? null
        : null;

      fpvHudCtx.clearRect(0, 0, width, height);
      drawMilitaryPodHud(fpvHudCtx, width, height, {
        pose,
        strategy: config.strategy,
        detections: lastDetections,
        discoveredCount: discoveryMap.size,
        totalTargets: params.targets.length,
        lockedTargetGeo: lockedTargetEntry?.geo ?? null,
      });

      fpvCtx.clearRect(0, 0, width, height);
      fpvCtx.drawImage(fpvRawCanvas, 0, 0, width, height);
      fpvCtx.drawImage(fpvHudCanvas, 0, 0, width, height);

      const aspect = width / Math.max(1, height);
      const lensMm = Math.round((18.0 / (aspect * Math.tan((pose.fovDeg * Math.PI) / 360))) * 1000) / 1000;
      rigFrames.push({
        frame: idx + 1,
        time_sec: pose.timeSec,
        stage: pose.stage,
        locked_target_id: pose.lockedTargetId,
        eye_three: [...pose.uavPos],
        target_three: [...pose.gimbalLookAt],
        eye_blender: [
          Math.round(pose.uavPos[0] * 1e5) / 1e5,
          Math.round(-pose.uavPos[2] * 1e5) / 1e5,
          Math.round(pose.uavPos[1] * 1e5) / 1e5,
        ],
        target_blender: [
          Math.round(pose.gimbalLookAt[0] * 1e5) / 1e5,
          Math.round(-pose.gimbalLookAt[2] * 1e5) / 1e5,
          Math.round(pose.gimbalLookAt[1] * 1e5) / 1e5,
        ],
        roll_deg: 0.0,
        fov_deg: Math.round(pose.fovDeg * 1000) / 1000,
        lens_mm: lensMm,
      });

      // Record discoveries & capture crisp HUD snapshot on peak confidence
      for (const det of lastDetections) {
        const existing = discoveryMap.get(det.targetId);
        const tgt = params.targets.find((t) => t.id === det.targetId);
        if (!tgt) continue;
        if (!existing) {
          thumbCtx.drawImage(fpvCanvas, 0, 0, thumbCanvas.width, thumbCanvas.height);
          discoveryMap.set(det.targetId, {
            target_id: tgt.id,
            callsign: tgt.callsign,
            asset_code: tgt.asset_code,
            label: tgt.label,
            category: tgt.category,
            first_detected_sec: pose.timeSec,
            first_detected_frame: idx,
            lock_started_sec: det.locked ? pose.timeSec : null,
            min_slant_range_m: det.slantRangeM,
            max_confidence: det.confidence,
            center_xyz: [...tgt.center_xyz],
            geo: { ...tgt.geo },
            detected_via: pose.usedFallbackPass ? "fallback_orbit" : "cruise_perception",
            snapshot_data_url: thumbCanvas.toDataURL("image/jpeg", 0.84),
          });
        } else {
          if (det.locked && existing.lock_started_sec === null) {
            existing.lock_started_sec = pose.timeSec;
          }
          if (det.slantRangeM < existing.min_slant_range_m) {
            existing.min_slant_range_m = det.slantRangeM;
          }
          if (det.confidence >= existing.max_confidence) {
            existing.max_confidence = det.confidence;
            thumbCtx.drawImage(fpvCanvas, 0, 0, thumbCanvas.width, thumbCanvas.height);
            existing.snapshot_data_url = thumbCanvas.toDataURL("image/jpeg", 0.84);
          }
        }
      }

      // 4. Update Global TPV 3D visualization (UAV airframe, ribbon trail, sensor frustum, target beacons)
      helperRoot.visible = true;
      uavRig.root.position.set(pose.uavPos[0], pose.uavPos[1], pose.uavPos[2]);
      const yawRad = THREE.MathUtils.degToRad(-pose.uavAttitudeDeg.heading);
      const pitchRad = THREE.MathUtils.degToRad(pose.uavAttitudeDeg.pitch);
      const rollRad = THREE.MathUtils.degToRad(-pose.uavAttitudeDeg.roll);
      eulerHelper.set(pitchRad, yawRad, rollRad, "YXZ");
      uavRig.airframe.quaternion.setFromEuler(eulerHelper);

      lookTargetVec.set(pose.gimbalLookAt[0], pose.gimbalLookAt[1], pose.gimbalLookAt[2]);
      uavRig.turretBall.lookAt(lookTargetVec);
      for (const rotor of uavRig.rotors) rotor.rotation.z += 0.9;

      // Update Global Overview camera with gentle follow so action and scene context are always well framed
      const focusBias = lockedTargetEntry
        ? new THREE.Vector3(...lockedTargetEntry.center_xyz).multiplyScalar(0.32).addScaledVector(overviewCenter, 0.68)
        : new THREE.Vector3(pose.uavPos[0], overviewCenter.y, pose.uavPos[2]).multiplyScalar(0.24).addScaledVector(overviewCenter, 0.76);
      smoothTpvTarget.lerp(focusBias, 0.08);
      smoothTpvPos.lerp(focusBias.clone().add(tpvOffset), 0.08);
      tpvCam.position.copy(smoothTpvPos);
      tpvCam.lookAt(smoothTpvTarget);
      tpvCam.updateMatrixWorld();

      // Scale airframe slightly so projected silhouette stays legible in wide scenes
      const distToTpv = tpvCam.position.distanceTo(uavRig.root.position);
      const rigScale = clampNum(distToTpv / 95, 0.9, 2.0);
      uavRig.root.scale.setScalar(rigScale);

      const isLockedStage = Boolean(pose.lockedTargetId) || pose.stage === "STAGE2_APPROACH" || pose.stage === "STAGE2_ORBIT";
      flownRibbon.updatePoint(idx, pose.uavPos, pose.uavVel, isLockedStage);
      frustumViz.update(podCam, isLockedStage);

      for (const b of beacons) {
        const disc = discoveryMap.has(b.id);
        const isCurLocked = pose.lockedTargetId === b.id;
        const color = isCurLocked ? 0xc9ff57 : disc ? 0x4deeea : 0xffbe42;
        b.ringMat.color.setHex(color);
        b.diamondMat.color.setHex(color);
        b.bracketMat.color.setHex(color);
        b.group.children[1].rotation.y += 0.09;
      }

      // 5. Render Global TPV & composite overview telemetry bar
      params.renderView(tpvCam);
      tpvCtx.clearRect(0, 0, width, height);
      tpvCtx.drawImage(params.renderer.domElement, 0, 0, width, height);
      drawTpvHudOverlay(tpvCtx, width, height, {
        pose,
        strategy: config.strategy,
        discoveredCount: discoveryMap.size,
        totalTargets: params.targets.length,
      });

      const fpvRawDataUrl = fpvRawCanvas.toDataURL("image/jpeg", 0.92);
      const fpvHudDataUrl = fpvHudCanvas.toDataURL("image/png");
      const fpvDataUrl = fpvCanvas.toDataURL("image/jpeg", 0.9);
      const tpvDataUrl = tpvCanvas.toDataURL("image/jpeg", 0.9);
      frames.push({ index: idx, fpvDataUrl, fpvRawDataUrl, fpvHudDataUrl, tpvDataUrl });

      if (idx % 3 === 0 || pose.finished) {
        params.onProgress({
          phase: "simulating",
          frame: idx + 1,
          totalFrames: controller.maxFrames,
          stageLabel: isLockedStage
            ? `目标抵近与变焦特写 (${pose.lockedCallsign ?? ""})`
            : "高空巡航与实时目标识别",
          discoveredCount: discoveryMap.size,
          previewFpvDataUrl: fpvDataUrl,
          previewTpvDataUrl: tpvDataUrl,
        });
        await new Promise((resolve) => setTimeout(resolve, 0));
      }

      idx += 1;
      if (pose.finished && idx >= Math.min(controller.maxFrames, fps * 4)) {
        break;
      }
    }
  } finally {
    params.scene.remove(helperRoot);
    helperRoot.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      mesh.geometry?.dispose?.();
      if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose());
      else mesh.material?.dispose?.();
    });
    idTarget.dispose();
    params.restoreAfterRender();
  }

  return {
    frames,
    discoveries: Array.from(discoveryMap.values()).sort((a, b) => a.first_detected_sec - b.first_detected_sec),
    minClearanceM: Number.isFinite(minClearanceM) ? Math.round(minClearanceM * 100) / 100 : config.cruiseAltitude,
    totalDistanceM: Math.round(totalDistanceM * 10) / 10,
    usedFallbackPass,
    frameCount: frames.length,
    fps,
    width,
    height,
    cameraRig: {
      schema: "recon_camera_rig_v1",
      preset: config.strategy,
      fps,
      width,
      height,
      sensor_width_mm: 36.0,
      num_frames: rigFrames.length,
      use_motion_blur: false,
      frames: rigFrames,
    },
  };
}

export type LiveReconViewMode = "pip_split" | "tpv_free" | "fpv_pod";

export type LiveReconDiscovery = {
  target_id: string;
  callsign: string;
  label: string;
  category: string;
  first_detected_sec: number;
  min_slant_range_m: number;
  max_confidence: number;
};

export type LiveReconTelemetry = {
  active: boolean;
  paused: boolean;
  finished: boolean;
  speed: 1 | 2 | 4;
  viewMode: LiveReconViewMode;
  frame: number;
  totalFrames: number;
  timeSec: number;
  stageLabel: string;
  altitudeM: number;
  clearanceM: number;
  zoomRatio: number;
  lockedCallsign: string | null;
  detectionsCount: number;
  discoveries: LiveReconDiscovery[];
  totalDistanceM: number;
  minClearanceM: number;
  plannedPath: Array<[number, number]>;
  flownPath: TacticalMapFlightPoint[];
  uavPose: {
    x: number;
    z: number;
    y: number;
    headingDeg: number;
    frustumPoly: Array<[number, number]>;
  } | null;
};

export type LiveReconStepOutput = {
  activeCam: THREE.PerspectiveCamera;
  podCam: THREE.PerspectiveCamera;
  showPip: boolean;
  hudData: {
    pose: ReconFramePose;
    detections: PodDetection[];
    discoveredCount: number;
    totalTargets: number;
    lockedTargetGeo: TargetRegistryEntry["geo"] | null;
    strategy: ReconMissionConfig["strategy"];
  } | null;
  telemetry: LiveReconTelemetry;
};

export type LiveReconSession = {
  step: (dtSec: number, viewWidth: number, viewHeight: number, pipWidth: number, pipHeight: number) => LiveReconStepOutput;
  setPaused: (paused: boolean) => void;
  setSpeed: (speed: 1 | 2 | 4) => void;
  setViewMode: (mode: LiveReconViewMode) => void;
  setHelperVisible: (visible: boolean) => void;
  getTelemetry: () => LiveReconTelemetry;
  dispose: () => void;
};

export type CreateLiveReconParams = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  editorCamera: THREE.PerspectiveCamera;
  sceneBase: THREE.Object3D | null;
  ground: THREE.Object3D | null;
  skyDome: THREE.Object3D | null;
  gridHelper: THREE.Object3D | null;
  sceneSplat: THREE.Object3D | null;
  shadowCatcherMat: THREE.Material | null;
  targetRefs: SceneTargetItemRef[];
  propRefs: ScenePropObstacleRef[];
  targets: TargetRegistryEntry[];
  config: Partial<ReconMissionConfig>;
  groundSampler?: (x: number, z: number) => number;
};

/**
 * Real-time interactive UAV recon simulation in the main WebGL2 viewport:
 * zero video recording, zero uploads, zero FFmpeg synthesis — instant live flight,
 * Instance-ID perception, free TPV orbit + optional live PiP or full Pod FPV.
 */
export function createLiveReconSession(params: CreateLiveReconParams): LiveReconSession {
  const config = normalizeReconConfig(params.config);
  const fps = Math.max(1, config.fps);
  const dtStep = 1 / fps;

  const grid = buildObstacleGridFromThreeScene({
    sceneBase: params.sceneBase,
    ground: params.ground,
    propItems: params.propRefs,
    targets: params.targets,
    groundSampler: params.groundSampler,
  });
  const controller = createReconController(config, params.targets, grid);

  const detWidth = 384;
  const detHeight = 216;
  const idTarget = new THREE.WebGLRenderTarget(detWidth, detHeight, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: true,
    samples: 0,
  });
  const pixelBuf = new Uint8Array(detWidth * detHeight * 4);

  const podCam = new THREE.PerspectiveCamera(config.fovWide, 16 / 9, 0.35, 1600);

  const helperRoot = new THREE.Group();
  helperRoot.userData.reconHelper = true;
  helperRoot.userData.excludeFromOcclusion = true;

  const uavRig = buildReconUavRig();
  helperRoot.add(uavRig.root);

  const planPoints = controller.cruisePlan.samples.map((s) => new THREE.Vector3(s.pos[0], s.pos[1], s.pos[2]));
  const planLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(planPoints.length ? planPoints : [new THREE.Vector3(), new THREE.Vector3(0, 40, 0)]),
    new THREE.LineDashedMaterial({ color: 0x9ab8c2, transparent: true, opacity: 0.45, dashSize: 3.4, gapSize: 2.2 }),
  );
  planLine.computeLineDistances();
  planLine.userData.reconHelper = true;
  helperRoot.add(planLine);

  const flownRibbon = buildFlownRibbon(controller.maxFrames + 12);
  helperRoot.add(flownRibbon.mesh);

  const frustumViz = buildSensorFrustumVisual(grid);
  helperRoot.add(frustumViz.group);

  const beacons = buildTargetBeacons(params.targets);
  for (const b of beacons) helperRoot.add(b.group);

  helperRoot.traverse((obj) => {
    obj.userData.reconHelper = true;
    obj.userData.excludeFromOcclusion = true;
  });
  params.scene.add(helperRoot);

  const occluders: Array<THREE.Object3D | null> = [
    params.sceneBase,
    params.ground,
    ...params.propRefs.map((p) => p.object3d),
  ];
  const targetRefs = params.targets
    .map((t) => params.targetRefs.find((r) => r.id === t.id))
    .filter((r): r is SceneTargetItemRef => Boolean(r));

  let paused = false;
  let finished = false;
  let speed: 1 | 2 | 4 = 1;
  let viewMode: LiveReconViewMode = "pip_split";
  let accumSec = 0;
  let frameIdx = 0;
  let lastPose: ReconFramePose | null = null;
  let prevSamplePos: Vec3Tuple | null = null;
  let totalDistanceM = 0;
  let minClearanceM = Number.POSITIVE_INFINITY;
  let lastDetections: PodDetection[] = [];
  const discoveryMap = new Map<string, LiveReconDiscovery>();
  const eulerHelper = new THREE.Euler(0, 0, 0, "YXZ");
  const lookTargetVec = new THREE.Vector3();

  const plannedPath: Array<[number, number]> = [];
  const sampleStride = Math.max(1, Math.ceil(controller.cruisePlan.samples.length / 120));
  for (let i = 0; i < controller.cruisePlan.samples.length; i += sampleStride) {
    const p = controller.cruisePlan.samples[i].pos;
    plannedPath.push([Math.round(p[0] * 100) / 100, Math.round(p[2] * 100) / 100]);
  }
  const flownPath: TacticalMapFlightPoint[] = [];

  const buildTelemetry = (): LiveReconTelemetry => {
    const pose = lastPose;
    const isLockedStage = Boolean(pose?.lockedTargetId) || pose?.stage === "STAGE2_APPROACH" || pose?.stage === "STAGE2_ORBIT";
    const stageLabel = finished
      ? "侦察演练完成（保留轨迹与发现状态）"
      : isLockedStage
        ? `目标锁定与抵近特写 (${pose?.lockedCallsign ?? ""})`
        : "高空进场与实时目标搜索";
    return {
      active: true,
      paused,
      finished,
      speed,
      viewMode,
      frame: frameIdx,
      totalFrames: controller.maxFrames,
      timeSec: pose?.timeSec ?? 0,
      stageLabel,
      altitudeM: pose ? Math.round(pose.uavPos[1] * 10) / 10 : config.cruiseAltitude,
      clearanceM: pose ? Math.round(pose.groundClearanceM * 10) / 10 : config.cruiseAltitude,
      zoomRatio: pose ? computeOpticalZoomRatio(config.fovWide, pose.fovDeg) : 1.0,
      lockedCallsign: pose?.lockedCallsign ?? null,
      detectionsCount: lastDetections.length,
      discoveries: Array.from(discoveryMap.values()).sort((a, b) => a.first_detected_sec - b.first_detected_sec),
      totalDistanceM: Math.round(totalDistanceM * 10) / 10,
      minClearanceM: Number.isFinite(minClearanceM) ? Math.round(minClearanceM * 10) / 10 : config.cruiseAltitude,
      plannedPath,
      flownPath,
      uavPose: pose
        ? {
            x: Math.round(pose.uavPos[0] * 100) / 100,
            z: Math.round(pose.uavPos[2] * 100) / 100,
            y: Math.round(pose.uavPos[1] * 100) / 100,
            headingDeg: pose.uavAttitudeDeg.heading,
            frustumPoly: frustumViz.lastFootprintXZ.map(([fx, fz]) => [fx, fz]),
          }
        : null,
    };
  };

  const advanceOneFrame = (hudWidth: number, hudHeight: number) => {
    const pose = controller.step(lastDetections);
    if (prevSamplePos) {
      totalDistanceM += Math.hypot(
        pose.uavPos[0] - prevSamplePos[0],
        pose.uavPos[1] - prevSamplePos[1],
        pose.uavPos[2] - prevSamplePos[2],
      );
    }
    prevSamplePos = pose.uavPos;
    if (pose.groundClearanceM < minClearanceM) minClearanceM = pose.groundClearanceM;
    lastPose = pose;

    podCam.position.set(pose.uavPos[0], pose.uavPos[1], pose.uavPos[2]);
    podCam.quaternion.set(pose.gimbalQuat[0], pose.gimbalQuat[1], pose.gimbalQuat[2], pose.gimbalQuat[3]);
    podCam.fov = pose.fovDeg;
    podCam.aspect = Math.max(0.5, hudWidth / Math.max(1, hudHeight));
    podCam.updateProjectionMatrix();
    podCam.updateMatrixWorld();

    helperRoot.visible = false;
    if (frameIdx % config.detectionIntervalFrames === 0 || pose.stage === "STAGE2_ORBIT") {
      lastDetections = measurePodDetections({
        renderer: params.renderer,
        scene: params.scene,
        podCam,
        idTarget,
        pixelBuf,
        detWidth,
        detHeight,
        outWidth: hudWidth,
        outHeight: hudHeight,
        occluders,
        targetRefs,
        targets: params.targets,
        uavPos: pose.uavPos,
        lockedTargetId: pose.lockedTargetId,
        skyDome: params.skyDome,
        gridHelper: params.gridHelper,
        sceneSplat: params.sceneSplat,
        shadowCatcherMat: params.shadowCatcherMat,
      });
    } else {
      lastDetections = lastDetections.map((d) => {
        const tgt = params.targets.find((t) => t.id === d.targetId);
        const sr = tgt
          ? Math.round(
              Math.hypot(
                tgt.center_xyz[0] - pose.uavPos[0],
                tgt.center_xyz[1] - pose.uavPos[1],
                tgt.center_xyz[2] - pose.uavPos[2],
              ) * 10,
            ) / 10
          : d.slantRangeM;
        return { ...d, locked: d.targetId === pose.lockedTargetId, slantRangeM: sr };
      });
    }

    for (const det of lastDetections) {
      const tgt = params.targets.find((t) => t.id === det.targetId);
      if (!tgt) continue;
      const existing = discoveryMap.get(det.targetId);
      if (!existing) {
        discoveryMap.set(det.targetId, {
          target_id: tgt.id,
          callsign: tgt.callsign,
          label: tgt.label,
          category: tgt.category,
          first_detected_sec: pose.timeSec,
          min_slant_range_m: det.slantRangeM,
          max_confidence: det.confidence,
        });
      } else {
        if (det.slantRangeM < existing.min_slant_range_m) existing.min_slant_range_m = det.slantRangeM;
        if (det.confidence > existing.max_confidence) existing.max_confidence = det.confidence;
      }
    }

    uavRig.root.position.set(pose.uavPos[0], pose.uavPos[1], pose.uavPos[2]);
    const yawRad = THREE.MathUtils.degToRad(-pose.uavAttitudeDeg.heading);
    const pitchRad = THREE.MathUtils.degToRad(pose.uavAttitudeDeg.pitch);
    const rollRad = THREE.MathUtils.degToRad(-pose.uavAttitudeDeg.roll);
    eulerHelper.set(pitchRad, yawRad, rollRad, "YXZ");
    uavRig.airframe.quaternion.setFromEuler(eulerHelper);
    lookTargetVec.set(pose.gimbalLookAt[0], pose.gimbalLookAt[1], pose.gimbalLookAt[2]);
    uavRig.turretBall.lookAt(lookTargetVec);

    const isLockedStage = Boolean(pose.lockedTargetId) || pose.stage === "STAGE2_APPROACH" || pose.stage === "STAGE2_ORBIT";
    flownRibbon.updatePoint(frameIdx, pose.uavPos, pose.uavVel, isLockedStage);
    frustumViz.update(podCam, isLockedStage);
    if (frameIdx % 2 === 0 || pose.finished) {
      flownPath.push({
        x: Math.round(pose.uavPos[0] * 100) / 100,
        z: Math.round(pose.uavPos[2] * 100) / 100,
        y: Math.round(pose.uavPos[1] * 100) / 100,
        locked: isLockedStage,
      });
    }

    for (const b of beacons) {
      const disc = discoveryMap.has(b.id);
      const isCurLocked = pose.lockedTargetId === b.id;
      const color = isCurLocked ? 0xc9ff57 : disc ? 0x4deeea : 0xffbe42;
      b.ringMat.color.setHex(color);
      b.diamondMat.color.setHex(color);
      b.bracketMat.color.setHex(color);
    }

    frameIdx += 1;
    if (pose.finished || frameIdx >= controller.maxFrames) {
      finished = true;
    }
  };

  return {
    step(dtSec, viewWidth, viewHeight, pipWidth, pipHeight) {
      const hudW = viewMode === "fpv_pod" ? Math.max(160, viewWidth) : Math.max(160, pipWidth);
      const hudH = viewMode === "fpv_pod" ? Math.max(90, viewHeight) : Math.max(90, pipHeight);

      if (!lastPose) {
        advanceOneFrame(hudW, hudH);
      } else if (!paused && !finished) {
        accumSec += Math.min(0.08, Math.max(0.001, dtSec)) * speed;
        let subSteps = 0;
        while (accumSec >= dtStep && !finished && subSteps < 4) {
          accumSec -= dtStep;
          advanceOneFrame(hudW, hudH);
          subSteps += 1;
        }
      }

      if (lastPose) {
        podCam.aspect = Math.max(0.5, hudW / Math.max(1, hudH));
        podCam.updateProjectionMatrix();
        if (!paused) {
          for (const rotor of uavRig.rotors) rotor.rotation.z += 0.55;
          for (const b of beacons) b.group.children[1].rotation.y += 0.05;
        }
        const distToEditor = params.editorCamera.position.distanceTo(uavRig.root.position);
        uavRig.root.scale.setScalar(clampNum(distToEditor / 95, 0.9, 2.0));
      }

      helperRoot.visible = viewMode !== "fpv_pod";
      const lockedTargetEntry = lastPose?.lockedTargetId
        ? params.targets.find((t) => t.id === lastPose?.lockedTargetId) ?? null
        : null;

      return {
        activeCam: viewMode === "fpv_pod" ? podCam : params.editorCamera,
        podCam,
        showPip: viewMode === "pip_split",
        hudData: lastPose
          ? {
              pose: lastPose,
              detections: lastDetections,
              discoveredCount: discoveryMap.size,
              totalTargets: params.targets.length,
              lockedTargetGeo: lockedTargetEntry?.geo ?? null,
              strategy: config.strategy,
            }
          : null,
        telemetry: buildTelemetry(),
      };
    },
    setPaused(next) {
      paused = next;
    },
    setSpeed(next) {
      speed = next;
    },
    setViewMode(mode) {
      viewMode = mode;
    },
    setHelperVisible(visible) {
      helperRoot.visible = visible;
    },
    getTelemetry: buildTelemetry,
    dispose() {
      params.scene.remove(helperRoot);
      helperRoot.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose?.();
        if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose());
        else mesh.material?.dispose?.();
      });
      idTarget.dispose();
    },
  };
}
