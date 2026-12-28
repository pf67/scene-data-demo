import * as THREE from "three";
import type { Asset3D } from "../api/scene3d";
import type { EquipmentLiveryId } from "../procedural/equipmentModels";

function disposeTempObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    mesh.geometry?.dispose?.();
    const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
    for (const m of mats) {
      const std = m as THREE.MeshStandardMaterial;
      std.map?.dispose?.();
      std.normalMap?.dispose?.();
      std.roughnessMap?.dispose?.();
      std.metalnessMap?.dispose?.();
      std.alphaMap?.dispose?.();
      m.dispose?.();
    }
  });
}

function nextAnimationFrame(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

export function equipmentThumbnailCacheKey(asset: Asset3D, livery: EquipmentLiveryId): string {
  return asset.is_procedural ? `${asset.code}:${livery}` : asset.code;
}

/**
 * Offscreen 1-per-frame lazy studio renderer that bakes 3/4 isometric thumbnails
 * for equipment catalog cards and disposes its temporary WebGL context immediately on finish.
 */
export async function bakeEquipmentThumbnails(params: {
  assets: Asset3D[];
  livery: EquipmentLiveryId;
  cache: Record<string, string>;
  loadAsset: (asset: Asset3D) => Promise<THREE.Object3D>;
  onThumb: (code: string, cacheKey: string, dataUrl: string) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const todo = params.assets.filter(
    (a) => (a.has_model || a.is_procedural) && !params.cache[equipmentThumbnailCacheKey(a, params.livery)],
  );
  if (!todo.length || params.signal?.aborted) return;

  const width = 208;
  const height = 140;
  let renderer: THREE.WebGLRenderer | null = null;
  try {
    renderer = new THREE.WebGLRenderer({ alpha: false, antialias: true, preserveDrawingBuffer: true });
  } catch {
    return;
  }

  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const studioScene = new THREE.Scene();
  studioScene.background = new THREE.Color(0x161b20);

  const hemi = new THREE.HemisphereLight(0xc8dcff, 0x26292e, 0.95);
  const key = new THREE.DirectionalLight(0xfff4e0, 2.7);
  key.position.set(12, 16, 11);
  const rim = new THREE.DirectionalLight(0x7aa4d6, 1.1);
  rim.position.set(-10, 6, -11);
  studioScene.add(hemi, key, rim);

  const discGeo = new THREE.CircleGeometry(14, 28);
  discGeo.rotateX(-Math.PI * 0.5);
  const discMat = new THREE.MeshStandardMaterial({ color: 0x1e242a, roughness: 0.88, metalness: 0.08 });
  const disc = new THREE.Mesh(discGeo, discMat);
  disc.position.y = -0.02;
  studioScene.add(disc);

  const grid = new THREE.GridHelper(24, 12, 0x3b483d, 0x252d28);
  grid.position.y = -0.01;
  studioScene.add(grid);

  const cam = new THREE.PerspectiveCamera(34, width / height, 0.1, 220);
  const viewDir = new THREE.Vector3(0.68, 0.44, 0.78).normalize();
  const box = new THREE.Box3();
  const center = new THREE.Vector3();
  const sphere = new THREE.Sphere();

  try {
    for (const asset of todo) {
      if (params.signal?.aborted) break;
      await nextAnimationFrame();
      if (params.signal?.aborted) break;

      const cacheKey = equipmentThumbnailCacheKey(asset, params.livery);
      if (params.cache[cacheKey]) continue;

      let obj: THREE.Object3D | null = null;
      try {
        obj = await params.loadAsset(asset);
        if (params.signal?.aborted) break;
        studioScene.add(obj);
        obj.updateMatrixWorld(true);
        box.setFromObject(obj);
        if (box.isEmpty()) continue;

        box.getCenter(center);
        box.getBoundingSphere(sphere);
        const r = Math.max(1.2, sphere.radius);
        const dist = (r / Math.sin((cam.fov * Math.PI) / 360)) * 0.88;
        cam.position.copy(center).addScaledVector(viewDir, dist);
        cam.lookAt(center);
        cam.updateProjectionMatrix();

        renderer.render(studioScene, cam);
        const url = renderer.domElement.toDataURL("image/png");
        params.onThumb(asset.code, cacheKey, url);
      } catch {
        // Ignore individual asset thumbnail failure cleanly.
      } finally {
        if (obj) {
          studioScene.remove(obj);
          disposeTempObject(obj);
        }
      }
    }
  } finally {
    studioScene.remove(disc, grid, hemi, key, rim);
    discGeo.dispose();
    discMat.dispose();
    (grid.material as THREE.Material).dispose?.();
    grid.geometry.dispose();
    hemi.dispose?.();
    key.dispose?.();
    rim.dispose?.();
    renderer.dispose();
  }
}
