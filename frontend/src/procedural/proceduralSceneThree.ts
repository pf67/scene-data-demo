/** Three.js PBR scene builder, CPU micro-texture Sobel normal generator, and GLB exporter. */

import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { buildStandalonePropBuffers } from "./buildings";
import {
  buildProceduralEquipmentBuffers,
  type EquipmentLiveryId,
  type EquipmentMaterialSlot,
} from "./equipmentModels";
import type { MaterialFamily, RawMeshBuffers } from "./geoBuilder";
import { clamp, hash01, lerp, noise2 } from "./noise";
import type { ProceduralSceneData } from "./sceneGenerator";

type FamilyCpuTextures = {
  albedo: Uint8Array;
  normal: Uint8Array;
};

const MICRO_SIZE = 256;
const familyTextureCache = new Map<MaterialFamily, FamilyCpuTextures>();
const equipmentTextureCache = new Map<EquipmentMaterialSlot, FamilyCpuTextures>();

/** Convert grayscale height map [0..255] into tangent-space RGBA normal map via Sobel filter. */
export function heightToNormalRgba(
  heightGray: Uint8Array,
  width: number,
  height: number,
  strength = 1.6,
  wrap = true,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  const sample = (x: number, y: number): number => {
    const sx = wrap ? ((x % width) + width) % width : clamp(x, 0, width - 1);
    const sy = wrap ? ((y % height) + height) % height : clamp(y, 0, height - 1);
    return heightGray[sy * width + sx] / 255;
  };

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dX = tr + 2 * r + br - (tl + 2 * l + bl);
      // Image rows run top-to-bottom while +G tangent normal points up (+V).
      const dY = tl + 2 * t + tr - (bl + 2 * b + br);

      const nx = -dX * strength;
      const ny = -dY * strength;
      const nz = 1.0;
      const len = Math.hypot(nx, ny, nz) || 1;
      const idx = (y * width + x) * 4;
      out[idx] = clamp(Math.round(((nx / len) * 0.5 + 0.5) * 255), 0, 255);
      out[idx + 1] = clamp(Math.round(((ny / len) * 0.5 + 0.5) * 255), 0, 255);
      out[idx + 2] = clamp(Math.round(((nz / len) * 0.5 + 0.5) * 255), 0, 255);
      out[idx + 3] = 255;
    }
  }
  return out;
}

/** Generate neutral-white-centered tileable micro-detail albedo + normal buffers (multiplied by vertexColors). */
function getFamilyCpuTextures(family: MaterialFamily): FamilyCpuTextures {
  const existing = familyTextureCache.get(family);
  if (existing) return existing;

  const size = MICRO_SIZE;
  const albedo = new Uint8Array(size * size * 4);
  const height = new Uint8Array(size * size);

  for (let y = 0; y < size; y += 1) {
    const v = y / size;
    for (let x = 0; x < size; x += 1) {
      const u = x / size;
      // Seamless wrapped periodic coordinates in [0, 2*PI).
      const ax = u * Math.PI * 2;
      const az = v * Math.PI * 2;
      const n1 = 0.5 + 0.5 * noise2(Math.cos(ax) * 3.2 + 5.1, Math.sin(az) * 3.2 + 1.9, 13);
      const n2 = 0.5 + 0.5 * noise2(Math.sin(ax) * 7.5 + 2.3, Math.cos(az) * 7.5 + 4.7, 31);
      const fine = hash01(x, y, 19);

      let lum = 238;
      let hVal = 128;

      switch (family) {
        case "plaster": {
          lum = 232 + (n1 - 0.5) * 18 + (fine - 0.5) * 10;
          hVal = 124 + n1 * 28 + n2 * 16;
          break;
        }
        case "brick": {
          const rows = 8;
          const cols = 4;
          const row = Math.floor(v * rows);
          const uShift = (u * cols + (row % 2 ? 0.5 : 0)) % 1;
          const vLocal = (v * rows) % 1;
          const mortar = uShift < 0.08 || vLocal < 0.14;
          const brickTone = 0.92 + 0.14 * hash01(Math.floor(u * cols + (row % 2 ? 0.5 : 0)), row, 5);
          lum = mortar ? 198 + fine * 10 : (234 + (n2 - 0.5) * 20) * brickTone;
          hVal = mortar ? 74 + fine * 16 : 162 + n2 * 32;
          break;
        }
        case "stone":
        case "rock": {
          const rows = 5;
          const cols = 3;
          const row = Math.floor(v * rows);
          const uShift = (u * cols + (row % 2 ? 0.5 : 0)) % 1;
          const vLocal = (v * rows) % 1;
          const joint = family === "stone" && (uShift < 0.06 || vLocal < 0.09);
          const cellTone = 0.91 + 0.16 * hash01(Math.floor(u * cols), row, 23);
          lum = joint ? 185 : (228 + (n1 - 0.5) * 28 + (n2 - 0.5) * 18) * cellTone;
          hVal = joint ? 65 : 135 + n1 * 55 + n2 * 25;
          break;
        }
        case "timber":
        case "bark": {
          const plank = Math.floor(u * 6);
          const seam = (u * 6) % 1 < 0.05;
          const grain = 0.5 + 0.5 * Math.sin(u * 46 + n1 * 4.5 + v * 6);
          const plankTone = 0.93 + 0.12 * hash01(plank, 3, 41);
          lum = seam ? 176 : (224 + grain * 24 + (n2 - 0.5) * 14) * plankTone;
          hVal = seam ? 72 : 120 + grain * 48 + n2 * 18;
          break;
        }
        case "roof_tile": {
          const wave = 0.5 + 0.5 * Math.cos(u * Math.PI * 2 * 10);
          const course = (v * 8) % 1;
          const lip = course < 0.12 ? 0.84 : 1.0;
          lum = (216 + wave * 34 + (fine - 0.5) * 12) * lip;
          hVal = (96 + wave * 95) * (course < 0.12 ? 0.65 : 1.0);
          break;
        }
        case "roof_slate": {
          const rows = 8;
          const cols = 6;
          const row = Math.floor(v * rows);
          const uShift = (u * cols + (row % 2 ? 0.5 : 0)) % 1;
          const vLocal = (v * rows) % 1;
          const seam = uShift < 0.05 || vLocal < 0.08;
          const tone = 0.92 + 0.14 * hash01(Math.floor(u * cols), row, 59);
          lum = seam ? 178 : (226 + (n2 - 0.5) * 18) * tone;
          hVal = seam ? 70 : 148 + n1 * 24;
          break;
        }
        case "metal": {
          const brush = 0.5 + 0.5 * Math.sin(v * 90 + n2 * 2);
          lum = 228 + brush * 18 + (fine - 0.5) * 10;
          hVal = 122 + brush * 18;
          break;
        }
        case "cloth": {
          const weave = ((x & 1) ^ (y & 1)) === 0 ? 1 : 0.92;
          lum = (234 + (n1 - 0.5) * 14) * weave;
          hVal = 118 + weave * 24;
          break;
        }
        case "foliage": {
          const dapple = lerp(0.82, 1.06, n1 * 0.6 + n2 * 0.4);
          lum = 235 * dapple;
          hVal = 105 + n2 * 95;
          break;
        }
        case "glass": {
          lum = 242 + (n1 - 0.5) * 10;
          hVal = 128;
          break;
        }
      }

      const idx = (y * size + x) * 4;
      const c = clamp(Math.round(lum), 0, 255);
      albedo[idx] = c;
      albedo[idx + 1] = c;
      albedo[idx + 2] = c;
      albedo[idx + 3] = 255;
      height[y * size + x] = clamp(Math.round(hVal), 0, 255);
    }
  }

  const normalStrength =
    family === "glass" ? 0.1 : family === "plaster" || family === "metal" ? 0.6 : 1.85;
  const normal = heightToNormalRgba(height, size, size, normalStrength, true);
  const entry = { albedo, normal };
  familyTextureCache.set(family, entry);
  return entry;
}

function makeRgbaTexture(
  rgba: Uint8Array,
  width: number,
  height: number,
  isSrgb: boolean,
  repeat: boolean,
  maxAniso: number,
): THREE.Texture {
  let texture: THREE.Texture;
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
      ctx.putImageData(imgData, 0, 0);
    }
    const canvasTex = new THREE.CanvasTexture(canvas);
    canvasTex.flipY = true;
    texture = canvasTex;
  } else {
    const dataTex = new THREE.DataTexture(rgba, width, height, THREE.RGBAFormat);
    dataTex.flipY = true;
    texture = dataTex;
  }
  texture.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  texture.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.anisotropy = Math.max(1, maxAniso);
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

function createFamilyMaterial(family: MaterialFamily, maxAniso: number): THREE.MeshStandardMaterial {
  const cpu = getFamilyCpuTextures(family);
  const map = makeRgbaTexture(cpu.albedo, MICRO_SIZE, MICRO_SIZE, true, true, maxAniso);
  const normalMap = makeRgbaTexture(cpu.normal, MICRO_SIZE, MICRO_SIZE, false, true, maxAniso);

  let roughness = 0.88;
  let metalness = 0.0;
  let envMapIntensity = 0.22;
  let normalScale = 0.65;

  switch (family) {
    case "glass":
      roughness = 0.14;
      metalness = 0.2;
      envMapIntensity = 2.2;
      normalScale = 0.15;
      break;
    case "metal":
      roughness = 0.36;
      metalness = 0.68;
      envMapIntensity = 1.7;
      normalScale = 0.35;
      break;
    case "roof_slate":
      roughness = 0.56;
      metalness = 0.08;
      envMapIntensity = 0.48;
      normalScale = 0.7;
      break;
    case "roof_tile":
      roughness = 0.72;
      metalness = 0.02;
      envMapIntensity = 0.32;
      normalScale = 0.8;
      break;
    case "foliage":
      roughness = 0.84;
      metalness = 0.0;
      envMapIntensity = 0.18;
      normalScale = 0.55;
      break;
    case "brick":
    case "stone":
    case "rock":
      roughness = 0.89;
      metalness = 0.0;
      envMapIntensity = 0.22;
      normalScale = 0.85;
      break;
    default:
      roughness = 0.86;
      metalness = 0.0;
      envMapIntensity = 0.22;
      normalScale = 0.55;
      break;
  }

  return new THREE.MeshStandardMaterial({
    name: `proc_${family}`,
    color: 0xffffff,
    map,
    normalMap,
    normalScale: new THREE.Vector2(normalScale, normalScale),
    vertexColors: true,
    roughness,
    metalness,
    envMapIntensity,
    side: family === "foliage" || family === "cloth" ? THREE.DoubleSide : THREE.FrontSide,
  });
}

function bufferToGeometry(buf: RawMeshBuffers): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(buf.positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(buf.normals, 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(buf.uvs, 2));
  geo.setAttribute("color", new THREE.BufferAttribute(buf.colors, 3));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/** Construct a Three.js Group from ProceduralSceneData ready for SceneEditor.vue. */
export function buildProceduralThreeScene(data: ProceduralSceneData, maxAniso = 8): THREE.Group {
  const root = new THREE.Group();
  root.name = `procedural_${data.spec.preset}_${data.spec.seed}`;

  // 1. Terrain mesh ("procedural_ground" -> shouldCastSceneShadow returns false to prevent terrain self-acne).
  const terrainGeo = new THREE.BufferGeometry();
  terrainGeo.setAttribute("position", new THREE.BufferAttribute(data.terrain.positions, 3));
  terrainGeo.setAttribute("normal", new THREE.BufferAttribute(data.terrain.normals, 3));
  terrainGeo.setAttribute("uv", new THREE.BufferAttribute(data.terrain.uvs, 2));
  terrainGeo.setIndex(new THREE.BufferAttribute(data.terrain.indices, 1));
  terrainGeo.computeBoundingBox();
  terrainGeo.computeBoundingSphere();

  const groundMap = makeRgbaTexture(data.groundSplatRgba, data.textureSize, data.textureSize, true, false, maxAniso);
  const groundNormalRgba = heightToNormalRgba(data.groundHeightGray, data.textureSize, data.textureSize, 1.3, false);
  const groundNormal = makeRgbaTexture(groundNormalRgba, data.textureSize, data.textureSize, false, false, maxAniso);

  const groundMat = new THREE.MeshStandardMaterial({
    name: "procedural_ground_mat",
    color: 0xffffff,
    map: groundMap,
    normalMap: groundNormal,
    normalScale: new THREE.Vector2(0.7, 0.7),
    roughness: 0.92,
    metalness: 0.0,
    envMapIntensity: 0.2,
  });

  const groundMesh = new THREE.Mesh(terrainGeo, groundMat);
  groundMesh.name = "procedural_ground";
  groundMesh.castShadow = false;
  groundMesh.receiveShadow = true;
  root.add(groundMesh);

  // 2. Merged architectural & dressing batches ("house_proc_<family>" -> picked up by fitShadowCamera()).
  for (const batch of data.batches) {
    const geo = bufferToGeometry(batch.buffers);
    const mat = createFamilyMaterial(batch.family, maxAniso);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = `house_proc_${batch.family}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    if (batch.family === "foliage") {
      mesh.userData.gtaoExclude = true;
    }
    root.add(mesh);
  }

  let orthoCanvas: HTMLCanvasElement | null = null;
  if (typeof document !== "undefined") {
    orthoCanvas = document.createElement("canvas");
    orthoCanvas.width = data.textureSize;
    orthoCanvas.height = data.textureSize;
    const oCtx = orthoCanvas.getContext("2d");
    if (oCtx) {
      const imgData = new ImageData(new Uint8ClampedArray(data.groundSplatRgba), data.textureSize, data.textureSize);
      oCtx.putImageData(imgData, 0, 0);
    }
  }

  root.userData = {
    preserve_scale: true,
    procedural_tag: data.tag,
    procedural_spec: data.spec,
    building_count: data.stats.buildingCount,
    completion_note: data.completionNote,
    spawn_points: data.spawnPoints,
    tacticalMapContext: {
      sizeM: data.spec.sizeM,
      roads: data.roads,
      buildings: data.footprints.map((f) => ({ x: f.x, z: f.z, hw: f.hw, hd: f.hd, rot: f.rot })),
      orthoCanvas,
    },
    camera_position: data.camera.position,
    camera_target: data.camera.target,
    camera_fov: data.camera.fov,
  };

  return root;
}

/** Construct a standalone procedural prop group for SCENE_PROPS placement in SceneEditor.vue. */
export function buildProceduralPropGroup(code: string, maxAniso = 8, seed = 1): THREE.Group {
  const group = new THREE.Group();
  group.name = code;
  const batches = buildStandalonePropBuffers(code, seed);
  for (const batch of batches) {
    const geo = bufferToGeometry(batch.buffers);
    const mat = createFamilyMaterial(batch.family, maxAniso);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = `${code}_${batch.family}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  return group;
}

/** Export a generated Three.js procedural scene group as a binary .glb Blob. */
export async function exportProceduralSceneGlb(root: THREE.Object3D): Promise<Blob> {
  const exporter = new GLTFExporter();
  const glb = await exporter.parseAsync(root, { binary: true });
  return new Blob([glb as ArrayBuffer], { type: "model/gltf-binary" });
}

function getEquipmentCpuTextures(slot: EquipmentMaterialSlot): FamilyCpuTextures {
  const existing = equipmentTextureCache.get(slot);
  if (existing) return existing;

  const size = MICRO_SIZE;
  const albedo = new Uint8Array(size * size * 4);
  const height = new Uint8Array(size * size);

  for (let y = 0; y < size; y += 1) {
    const v = y / size;
    for (let x = 0; x < size; x += 1) {
      const u = x / size;
      const ax = u * Math.PI * 2;
      const az = v * Math.PI * 2;
      const n1 = 0.5 + 0.5 * noise2(Math.cos(ax) * 3.8 + 4.1, Math.sin(az) * 3.8 + 2.7, 43);
      const fine = hash01(x, y, 71);

      let lum = 242;
      let hVal = 128;

      switch (slot) {
        case "armor_paint":
        case "armor_dark": {
          // Painted CARC matte armor grain + subtle panel seam lines
          const seam = u < 0.015 || v < 0.015;
          lum = seam ? 202 : 238 + (n1 - 0.5) * 14 + (fine - 0.5) * 8;
          hVal = seam ? 86 : 128 + n1 * 18 + fine * 10;
          break;
        }
        case "gunmetal": {
          const brush = 0.5 + 0.5 * noise2(Math.cos(ax) * 2.2, v * 16.0, 53);
          lum = 236 + (brush - 0.5) * 16 + (fine - 0.5) * 8;
          hVal = 126 + brush * 22;
          break;
        }
        case "rubber": {
          const lug = Math.sin(v * Math.PI * 20) > 0.2 ? 1 : 0;
          lum = lug ? 236 + (fine - 0.5) * 12 : 196 + (fine - 0.5) * 10;
          hVal = lug ? 168 : 94;
          break;
        }
        case "canvas": {
          const weave = (Math.sin(u * Math.PI * 64) + Math.sin(v * Math.PI * 64)) * 0.5;
          lum = 236 + weave * 10 + (n1 - 0.5) * 16;
          hVal = 128 + weave * 22 + n1 * 14;
          break;
        }
        case "glass": {
          lum = 248;
          hVal = 128;
          break;
        }
        case "emissive_light": {
          lum = 255;
          hVal = 128;
          break;
        }
      }

      const c = clamp(Math.round(lum), 130, 255);
      const idx = (y * size + x) * 4;
      albedo[idx] = c;
      albedo[idx + 1] = c;
      albedo[idx + 2] = c;
      albedo[idx + 3] = 255;
      height[y * size + x] = clamp(Math.round(hVal), 0, 255);
    }
  }

  const strength = slot === "glass" ? 0.08 : slot === "rubber" ? 1.55 : 0.72;
  const normal = heightToNormalRgba(height, size, size, strength, true);
  const entry = { albedo, normal };
  equipmentTextureCache.set(slot, entry);
  return entry;
}

function createEquipmentSlotMaterial(slot: EquipmentMaterialSlot, maxAniso: number): THREE.MeshStandardMaterial {
  if (slot === "emissive_light") {
    const mat = new THREE.MeshStandardMaterial({
      name: "eq_emissive_light",
      color: 0xffffff,
      emissive: new THREE.Color(0xffffff),
      emissiveIntensity: 0.45,
      vertexColors: true,
      roughness: 0.25,
      metalness: 0.1,
      envMapIntensity: 0.8,
    });
    mat.customProgramCacheKey = () => "eq_emissive_vertex_color_v1";
    mat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <emissivemap_fragment>",
        `#include <emissivemap_fragment>
#ifdef USE_COLOR
  totalEmissiveRadiance *= vColor.rgb;
#endif`,
      );
    };
    return mat;
  }

  const cpu = getEquipmentCpuTextures(slot);
  const map = makeRgbaTexture(cpu.albedo, MICRO_SIZE, MICRO_SIZE, true, true, maxAniso);
  const normalMap = makeRgbaTexture(cpu.normal, MICRO_SIZE, MICRO_SIZE, false, true, maxAniso);

  let roughness = 0.62;
  let metalness = 0.25;
  let envMapIntensity = 0.85;
  let normalScale = 0.45;

  switch (slot) {
    case "armor_paint":
      roughness = 0.56;
      metalness = 0.24;
      envMapIntensity = 0.9;
      normalScale = 0.35;
      break;
    case "armor_dark":
      roughness = 0.66;
      metalness = 0.28;
      envMapIntensity = 0.75;
      normalScale = 0.42;
      break;
    case "gunmetal":
      roughness = 0.34;
      metalness = 0.76;
      envMapIntensity = 1.55;
      normalScale = 0.3;
      break;
    case "rubber":
      roughness = 0.9;
      metalness = 0.02;
      envMapIntensity = 0.18;
      normalScale = 0.8;
      break;
    case "glass":
      roughness = 0.12;
      metalness = 0.25;
      envMapIntensity = 2.2;
      normalScale = 0.1;
      break;
    case "canvas":
      roughness = 0.88;
      metalness = 0.0;
      envMapIntensity = 0.18;
      normalScale = 0.55;
      break;
  }

  return new THREE.MeshStandardMaterial({
    name: `eq_${slot}`,
    color: 0xffffff,
    map,
    normalMap,
    normalScale: new THREE.Vector2(normalScale, normalScale),
    vertexColors: true,
    roughness,
    metalness,
    envMapIntensity,
    side: slot === "canvas" ? THREE.DoubleSide : THREE.FrontSide,
  });
}

/** Construct a multi-material PBR Three.js Group for a parametric equipment vehicle. */
export function buildProceduralEquipmentGroup(
  code: string,
  livery: EquipmentLiveryId = "olive_drab",
  maxAniso = 8,
): THREE.Group {
  const built = buildProceduralEquipmentBuffers(code, livery);
  const group = new THREE.Group();
  group.name = `${built.def.code}_${livery}`;
  for (const batch of built.batches) {
    const geo = bufferToGeometry(batch.buffers);
    const mat = createEquipmentSlotMaterial(batch.slot, maxAniso);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = `${built.def.code}_${batch.slot}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  group.userData.proceduralEquipment = { code: built.def.code, livery };
  return group;
}

/** Export any parametric equipment vehicle + paint livery as a standalone binary .GLB Blob. */
export async function exportProceduralEquipmentGlb(
  code: string,
  livery: EquipmentLiveryId = "olive_drab",
): Promise<Blob> {
  const group = buildProceduralEquipmentGroup(code, livery, 8);
  try {
    return await exportProceduralSceneGlb(group);
  } finally {
    group.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      mesh.geometry?.dispose();
      const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      for (const m of mats) {
        const std = m as THREE.MeshStandardMaterial;
        std.map?.dispose();
        std.normalMap?.dispose();
        m.dispose();
      }
    });
  }
}
