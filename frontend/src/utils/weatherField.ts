import * as THREE from "three";

type LightSource = { x: number; y: number; z: number; strength: number };
const saturate = (value: number) => Math.min(1, Math.max(0, value));

export function isRoomGlass(materialName: string, meshName: string) {
  const id = (materialName + " " + meshName).toLowerCase();
  if (/frame|trim|vehicle|car_|cars_|windshield|equipment|eq_|solar|lantern/.test(id)) return false;
  return /window[ _-]*glass|glass[ _-]*window|house_proc_glass|residential_window|window_pane/.test(id);
}

// Windows share a draw call. Find connected panes across exported UV/normal
// seams, then assign one constant light level per pane and local coordinates
// for curtains. The seed depends only on its position, never on camera or time.
export function assignRooms(mesh: THREE.Mesh): LightSource[] {
  const geo = mesh.geometry;
  const points = geo.getAttribute("position");
  if (!points?.count) return [];
  const parents = new Int32Array(points.count);
  const shared = new Map<string, number>();
  const find = (v: number): number => {
    while (parents[v] !== v) {
      parents[v] = parents[parents[v]];
      v = parents[v];
    }
    return v;
  };
  for (let i = 0; i < points.count; i++) {
    const key = Math.round(points.getX(i) * 1000) + "/" + Math.round(points.getY(i) * 1000) + "/" + Math.round(points.getZ(i) * 1000);
    const other = shared.get(key);
    parents[i] = other ?? i;
    if (other == null) shared.set(key, i);
  }
  const indices = geo.index?.array;
  for (let i = 0; i + 2 < (indices?.length ?? points.count); i += 3) {
    const a = find(indices ? indices[i] : i);
    parents[find(indices ? indices[i + 1] : i + 1)] = a;
    parents[find(indices ? indices[i + 2] : i + 2)] = a;
  }
  const rooms = new Map<number, THREE.Box3>();
  const p = new THREE.Vector3();
  for (let i = 0; i < points.count; i++) {
    const id = find(i);
    parents[i] = id;
    if (!rooms.has(id)) rooms.set(id, new THREE.Box3());
    rooms.get(id)!.expandByPoint(p.fromBufferAttribute(points, i));
  }
  const lights: LightSource[] = [];
  const values = new Map<number, { level: number; tint: number; alongX: boolean }>();
  for (const [id, box] of rooms) {
    const center = box.getCenter(p).applyMatrix4(mesh.matrixWorld);
    const hash = Math.sin(center.x * 72.13 + center.y * 18.53 + center.z * 39.47) * 48732.52;
    const rand = hash - Math.floor(hash);
    const tint = (rand * 137.37) % 1;
    const level = rand < .53 ? 0 : .19 + 1.32 * Math.pow((rand - .53) / .47, 1.65);
    const alongX = (box.max.x - box.min.x) > (box.max.z - box.min.z);
    values.set(id, { level, tint, alongX });
    if (level && center.y < 4) {
      lights.push({ x: center.x, y: center.y, z: center.z, strength: level });
    }
  }
  const roomData = new Float32Array(points.count * 4);
  for (let i = 0; i < points.count; i++) {
    const id = parents[i];
    const { min, max } = rooms.get(id)!;
    const { level, tint, alongX } = values.get(id)!;
    const axis = alongX ? "x" : "z";
    p.fromBufferAttribute(points, i);
    roomData[i * 4] = level;
    roomData[i * 4 + 1] = tint;
    roomData[i * 4 + 2] = (p[axis] - min[axis]) / Math.max(.01, max[axis] - min[axis]);
    roomData[i * 4 + 3] = (p.y - min.y) / Math.max(.01, max.y - min.y);
  }
  geo.setAttribute("roomLight", new THREE.BufferAttribute(roomData, 4));
  return lights;
}

// Topmost solid surface at each X/Z cell. Skip degenerate projected triangles
// (e.g. vertical walls) and the huge horizon skirt. This runs once per asset.
function rasterize(mesh: THREE.Mesh, bounds: THREE.Vector4, field: Float32Array, n: number, mask = false) {
  const positions = mesh.geometry.getAttribute("position");
  if (!positions) return;
  const indices = mesh.geometry.index?.array;
  const scale = n * bounds.z;
  const p = new THREE.Vector3();
  const vertices = new Float32Array(positions.count * 3);
  const instances = mesh as THREE.InstancedMesh;
  const matrix = new THREE.Matrix4();
  for (let instance = 0; instance < (instances.isInstancedMesh ? instances.count : 1); instance++) {
    if (instances.isInstancedMesh) {
      instances.getMatrixAt(instance, matrix);
      matrix.premultiply(mesh.matrixWorld);
    } else matrix.copy(mesh.matrixWorld);
    for (let i = 0; i < positions.count; i++) {
      p.fromBufferAttribute(positions, i).applyMatrix4(matrix);
      vertices[i * 3] = (p.x - bounds.x) * scale - .5;
      vertices[i * 3 + 1] = (p.z - bounds.y) * scale - .5;
      vertices[i * 3 + 2] = mask ? 1 : p.y;
    }
    for (let i = 0; i + 2 < (indices?.length ?? positions.count); i += 3) {
      const a = 3 * (indices ? indices[i] : i);
      const b = 3 * (indices ? indices[i + 1] : i + 1);
      const c = 3 * (indices ? indices[i + 2] : i + 2);
      const ax = vertices[a], az = vertices[a + 1], ay = vertices[a + 2];
      const bx = vertices[b], bz = vertices[b + 1], by = vertices[b + 2];
      const cx = vertices[c], cz = vertices[c + 1], cy = vertices[c + 2];
      const det = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
      if (Math.abs(det) < .0001) continue;
      const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx)));
      const x1 = Math.min(n - 1, Math.floor(Math.max(ax, bx, cx)));
      const z0 = Math.max(0, Math.ceil(Math.min(az, bz, cz)));
      const z1 = Math.min(n - 1, Math.floor(Math.max(az, bz, cz)));
      for (let z = z0; z <= z1; z++) {
        for (let x = x0; x <= x1; x++) {
          const w = ((x - ax) * (cz - az) - (z - az) * (cx - ax)) / det;
          const u = ((z - az) * (bx - ax) - (x - ax) * (bz - az)) / det;
          if (w < -.0001 || u < -.0001 || w + u > 1.0001) continue;
          const k = z * n + x;
          field[k] = Math.max(field[k], ay + w * (by - ay) + u * (cy - ay));
        }
      }
    }
  }
}

export type StreetView = { eye: THREE.Vector3; target: THREE.Vector3 };
export type PoleMount = { base: THREE.Vector3; toward: THREE.Vector3 };

// Fit light arms to the bases of existing utility poles near a real road.
// Isolated poles, overhead cables and screws do not produce lights.
export function findLampMounts(poles: THREE.Mesh[], mask: Float32Array, bounds: THREE.Vector4, n: number) {
  const bases: Array<{ anchor: THREE.Vector3; count: number }> = [];
  const point = new THREE.Vector3();
  for (const mesh of poles) {
    const positions = mesh.geometry.getAttribute("position");
    if (!positions) continue;
    for (let i = 0; i < positions.count; i++) {
      point.fromBufferAttribute(positions, i).applyMatrix4(mesh.matrixWorld);
      if (Math.abs(point.y) > .2) continue;
      const existing = bases.find(p => p.anchor.distanceToSquared(point) < .49);
      if (existing) existing.anchor.lerp(point, 1 / ++existing.count);
      else bases.push({ anchor: point.clone(), count: 1 });
    }
  }
  const result: PoleMount[] = [];
  const step = n * bounds.z;
  for (const { anchor: base } of bases) {
    const x = (base.x - bounds.x) * step - .5;
    const z = (base.z - bounds.y) * step - .5;
    const toward = new THREE.Vector3();
    for (let j = Math.max(0, Math.ceil(z - 10 * step)); j <= Math.min(n - 1, z + 10 * step); j++) {
      for (let i = Math.max(0, Math.ceil(x - 10 * step)); i <= Math.min(n - 1, x + 10 * step); i++) {
        if (!mask[j * n + i]) continue;
        const dx = (i - x) / step, dz = (j - z) / step;
        const d2 = dx * dx + dz * dz;
        const weight = Math.max(0, 1 - d2 / 100) / (1 + d2);
        toward.x += dx * weight;
        toward.z += dz * weight;
      }
    }
    if (toward.lengthSq() > .01) result.push({ base: base.setY(0), toward: toward.normalize() });
  }
  return result;
}

// Prefer a clear line along the asphalt near the authored point of interest.
// Where the road is part of a ground atlas, look for an open strip with
// buildings on both sides instead. Use the same height data as the rain.
export function selectStreetView(heights: Float32Array, road: Float32Array | null,
  bounds: THREE.Vector4, n: number, anchor: number[]): StreetView | null {
  const scale = n * bounds.z;
  function cell(x: number, z: number) {
    const i = Math.floor((x - bounds.x) * scale);
    const j = Math.floor((z - bounds.y) * scale);
    return i >= 0 && j >= 0 && i < n && j < n ? i + j * n : -1;
  }
  let best = -Infinity;
  let chosen: StreetView | null = null;
  for (let dz = -28; dz <= 28; dz += 2) {
    for (let dx = -28; dx <= 28; dx += 2) {
      const x = anchor[0] + dx, z = anchor[2] + dz;
      const start = cell(x, z);
      if (start < 0 || heights[start] > .45 || (road && !road[start])) continue;
      for (let i = 0; i < 36; i++) {
        const theta = Math.PI * i / 36;
        const vx = Math.cos(theta), vz = -Math.sin(theta);
        let score = -Math.hypot(dx, dz) * .061;
        let length = 0;
        for (let d = -1; d <= 47; d += 2) {
          const px = x + d * vx, pz = z + d * vz;
          const mid = cell(px, pz);
          if (mid < 0 || heights[mid] > 1.8) break;
          length = d;
          score += .38 + (road?.[mid] ? 1.35 : 0);
          for (const side of [-1, 1]) {
            const sx = -vz * side, sz = vx * side;
            const near = cell(px + sx * 2, pz + sz * 2);
            if (heights[near] > 1.8) score -= 2.5;
            if (road?.[near]) score += .42;
            const wall = heights[cell(px + sx * 7, pz + sz * 7)] > 2.5
                      || heights[cell(px + sx * 12, pz + sz * 12)] > 2.5;
            if (wall) score += d < 21 ? .92 : .43;
          }
        }
        if (length >= 25 && score > best) {
          best = score;
          chosen = { eye: new THREE.Vector3(x, 2.35, z), target: new THREE.Vector3(x + 24 * vx, 1.38, z + 24 * vz) };
        }
      }
    }
  }
  return chosen;
}

// R = surface height, G = blocked sky near the surface, B = estimated warm
// window spill. All three are world-anchored and shared by rain and materials.
export function createWeatherField(n = 768) {
  const data = new Uint8Array(n * n * 4);
  const texture = new THREE.DataTexture(data, n, n);
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  const bounds = new THREE.Vector4(0, 0, .01, 32);
  let previous: THREE.Object3D | null = null;
  let street: StreetView | null = null;
  let mounts: PoleMount[] = [];

  function rebuild(root: THREE.Object3D | null) {
    if (previous === root) return;
    previous = root;
    street = null;
    mounts = [];
    data.fill(0);
    texture.needsUpdate = true;
    if (!root) return;
    root.updateWorldMatrix(true, true);
    const solids: THREE.Mesh[] = [];
    const roads: THREE.Mesh[] = [];
    const poles: THREE.Mesh[] = [];
    const lights: LightSource[] = [];
    const area = new THREE.Box3();
    root.traverseVisible((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry?.getAttribute("position")) return;
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      if (materials.some(mat => isRoomGlass(mat.name, mesh.name))) {
        lights.push(...assignRooms(mesh));
      }
      if (/road_asphalt/i.test(mesh.name)) roads.push(mesh);
      if (/utility_poles/i.test(mesh.name)) poles.push(mesh);
      if (/horizon|skirt|foundation|broadleaf|leaf_card|leaves|pole|window|gutter|door|wire|shutter|road_|^village_ground/i.test(mesh.name)) return;
      if (materials.every(m => m.transparent || m.alphaTest > 0)) return;
      solids.push(mesh);
      if (/house|building|roof|ground|terrain/i.test(mesh.name)) area.expandByObject(mesh);
    });
    if (area.isEmpty()) area.setFromObject(root);
    if (area.isEmpty()) return;
    const center = area.getCenter(new THREE.Vector3());
    const size = area.getSize(new THREE.Vector3());
    const side = Math.max(size.x + 28, size.z + 28, 64);
    bounds.set(center.x - side * .5, center.z - side * .5, 1 / side, Math.max(32, area.max.y + 2));
    const heights = new Float32Array(n * n);
    for (const mesh of solids) rasterize(mesh, bounds, heights, n);
    if (root.userData.modeled_objects) {
      const mask = roads.length ? new Float32Array(n * n) : null;
      if (mask) for (const mesh of roads) rasterize(mesh, bounds, mask, n, true);
      street = selectStreetView(heights, mask, bounds, n, root.userData.camera_target ?? center.toArray());
      if (mask) mounts = findLampMounts(poles, mask, bounds, n);
    }

    const step = Math.max(1, Math.round(n / side * 1.3));
    const offsets = [step, step * n, step * 3 + 3 * step * n, step * 3 - 3 * step * n];
    for (let i = 0; i < heights.length; i++) {
      const h = heights[i];
      data[4 * i] = Math.round(255 * saturate(h / bounds.w));
      let blocked = 0;
      if (i % n >= 3 * step && i % n < n - 3 * step) {
        for (const offset of offsets) {
          blocked += saturate(((heights[i + offset] ?? 0) - h) * .31);
          blocked += saturate(((heights[i - offset] ?? 0) - h) * .31);
        }
      }
      data[4 * i + 1] = Math.round(255 * blocked / 8);
    }
    for (const light of lights) {
      const x = (light.x - bounds.x) / side * n - .5;
      const z = (light.z - bounds.y) / side * n - .5;
      const r = n / side * 4.6;
      for (let j = Math.max(0, Math.ceil(z - r)); j <= Math.min(n - 1, z + r); j++) {
        for (let i = Math.max(0, Math.ceil(x - r)); i <= Math.min(n - 1, x + r); i++) {
          const k = j * n + i;
          if (heights[k] > light.y + .4) continue;
          const d2 = ((i - x) ** 2 + (j - z) ** 2) / (r * r);
          if (d2 > 1) continue;
          const glow = 1.7 * light.strength * (1 - d2) ** 2 / (1 + .48 * light.y ** 2 + 5 * d2);
          data[k * 4 + 2] = Math.min(255, data[k * 4 + 2] + Math.round(glow * 255));
        }
      }
    }
  }
  return { bounds, texture, rebuild, get street() { return street; }, get mounts() { return mounts; },
    dispose() { texture.dispose(); previous = null; street = null; } };
}
