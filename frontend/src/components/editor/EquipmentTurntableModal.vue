<script setup lang="ts">
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Asset3D } from "../../api/scene3d";
import {
  EQUIPMENT_LIVERIES,
  PROCEDURAL_EQUIPMENT_DEFS,
  type EquipmentLiveryId,
} from "../../procedural/equipmentModels";
import { applyEquipmentPreviewLighting } from "../../utils/weatherEffects";
import { Download, Plus, X } from "../icons";

const props = defineProps<{
  asset: Asset3D | null;
  livery: EquipmentLiveryId;
  exportingGlb: boolean;
  loadAsset: (asset: Asset3D) => Promise<THREE.Object3D>;
}>();

const emit = defineEmits<{
  close: [];
  updateLivery: [livery: EquipmentLiveryId];
  placeAsset: [asset: Asset3D];
  exportGlb: [asset: Asset3D];
}>();

const stageHost = ref<HTMLElement | null>(null);
const loading = ref(false);
const autoRotate = ref(true);
const nightPreview = ref(false);
const modelStats = reactive({
  triangles: 0,
  drawCalls: 0,
  sizeL: 0,
  sizeW: 0,
  sizeH: 0,
});

const proceduralMeta = computed(() =>
  props.asset ? PROCEDURAL_EQUIPMENT_DEFS.find((d) => d.code === props.asset?.code) ?? null : null,
);

let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene | null = null;
let camera: THREE.PerspectiveCamera | null = null;
let orbit: OrbitControls | null = null;
let keyLight: THREE.DirectionalLight | null = null;
let hemiLight: THREE.HemisphereLight | null = null;
let rimLight: THREE.DirectionalLight | null = null;
let discMesh: THREE.Mesh | null = null;
let gridHelper: THREE.GridHelper | null = null;
let currentModel: THREE.Object3D | null = null;
let resizeObserver: ResizeObserver | null = null;
let rafHandle = 0;
let interactionActive = false;
let loadSeq = 0;

function disposeObj(root: THREE.Object3D): void {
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

function renderOnce(): void {
  if (!renderer || !scene || !camera) return;
  renderer.render(scene, camera);
}

function scheduleLoop(): void {
  if (rafHandle) return;
  const step = () => {
    if (!renderer || !scene || !camera || !orbit) {
      rafHandle = 0;
      return;
    }
    orbit.autoRotate = autoRotate.value;
    const changed = orbit.update();
    renderOnce();
    if (autoRotate.value || interactionActive || changed) {
      rafHandle = requestAnimationFrame(step);
    } else {
      rafHandle = 0;
    }
  };
  rafHandle = requestAnimationFrame(step);
}

function stopLoop(): void {
  if (rafHandle) {
    cancelAnimationFrame(rafHandle);
    rafHandle = 0;
  }
}

function applyStudioTheme(): void {
  if (!scene || !renderer || !hemiLight || !keyLight || !rimLight || !discMesh) return;
  const night = nightPreview.value;
  scene.background = new THREE.Color(night ? 0x0b1220 : 0x151b21);
  renderer.toneMappingExposure = night ? 0.98 : 1.06;
  hemiLight.color.setHex(night ? 0x45669a : 0xcde0ff);
  hemiLight.groundColor.setHex(night ? 0x10141e : 0x26292e);
  hemiLight.intensity = night ? 0.42 : 0.95;
  keyLight.color.setHex(night ? 0x90b4ea : 0xfff3de);
  keyLight.intensity = night ? 0.72 : 2.65;
  rimLight.intensity = night ? 0.95 : 1.15;
  (discMesh.material as THREE.MeshStandardMaterial).color.setHex(night ? 0x141c2b : 0x1e252c);
  if (currentModel) {
    applyEquipmentPreviewLighting(currentModel, night);
  }
  renderOnce();
}

function teardownStage(): void {
  loadSeq += 1;
  stopLoop();
  resizeObserver?.disconnect();
  resizeObserver = null;
  if (currentModel && scene) {
    scene.remove(currentModel);
    disposeObj(currentModel);
    currentModel = null;
  }
  orbit?.dispose();
  orbit = null;
  if (discMesh) {
    discMesh.geometry.dispose();
    (discMesh.material as THREE.Material).dispose();
    discMesh = null;
  }
  if (gridHelper) {
    gridHelper.geometry.dispose();
    (gridHelper.material as THREE.Material).dispose();
    gridHelper = null;
  }
  hemiLight?.dispose?.();
  keyLight?.dispose?.();
  rimLight?.dispose?.();
  hemiLight = null;
  keyLight = null;
  rimLight = null;
  renderer?.dispose();
  if (renderer?.domElement.parentNode) {
    renderer.domElement.parentNode.removeChild(renderer.domElement);
  }
  renderer = null;
  scene = null;
  camera = null;
}

function ensureStage(): boolean {
  if (renderer) return true;
  const host = stageHost.value;
  if (!host) return false;

  const width = host.clientWidth || 540;
  const height = host.clientHeight || 390;
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.domElement.style.display = "block";
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  host.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 300);

  hemiLight = new THREE.HemisphereLight(0xcde0ff, 0x26292e, 0.95);
  keyLight = new THREE.DirectionalLight(0xfff3de, 2.65);
  keyLight.position.set(14, 18, 13);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 55;
  const d = 12;
  keyLight.shadow.camera.left = -d;
  keyLight.shadow.camera.right = d;
  keyLight.shadow.camera.top = d;
  keyLight.shadow.camera.bottom = -d;
  rimLight = new THREE.DirectionalLight(0x7aa4d6, 1.15);
  rimLight.position.set(-12, 8, -12);
  scene.add(hemiLight, keyLight, rimLight);

  const discGeo = new THREE.CircleGeometry(14, 48);
  discGeo.rotateX(-Math.PI * 0.5);
  const discMat = new THREE.MeshStandardMaterial({ color: 0x1e252c, roughness: 0.86, metalness: 0.08 });
  discMesh = new THREE.Mesh(discGeo, discMat);
  discMesh.receiveShadow = true;
  discMesh.position.y = -0.02;
  scene.add(discMesh);

  gridHelper = new THREE.GridHelper(24, 16, 0x425144, 0x272f29);
  gridHelper.position.y = -0.008;
  scene.add(gridHelper);

  orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.autoRotate = autoRotate.value;
  orbit.autoRotateSpeed = 1.4;
  orbit.maxPolarAngle = Math.PI * 0.49;
  orbit.addEventListener("start", () => {
    interactionActive = true;
    scheduleLoop();
  });
  orbit.addEventListener("end", () => {
    interactionActive = false;
  });
  orbit.addEventListener("change", () => {
    if (!rafHandle) renderOnce();
  });

  let lastW = width;
  let lastH = height;
  resizeObserver = new ResizeObserver(() => {
    requestAnimationFrame(() => {
      if (!renderer || !camera || !stageHost.value) return;
      const nw = stageHost.value.clientWidth || 540;
      const nh = stageHost.value.clientHeight || 390;
      if (Math.abs(nw - lastW) <= 1 && Math.abs(nh - lastH) <= 1) return;
      lastW = nw;
      lastH = nh;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh, false);
      renderOnce();
    });
  });
  resizeObserver.observe(host);
  return true;
}

async function loadPreviewModel(): Promise<void> {
  const asset = props.asset;
  if (!asset) return;
  const seq = ++loadSeq;
  loading.value = true;
  if (!ensureStage() || !scene || !camera || !orbit || !renderer) {
    loading.value = false;
    return;
  }

  if (currentModel) {
    scene.remove(currentModel);
    disposeObj(currentModel);
    currentModel = null;
  }

  try {
    const obj = await props.loadAsset(asset);
    if (seq !== loadSeq || !scene || !camera || !orbit || !renderer) {
      disposeObj(obj);
      return;
    }
    currentModel = obj;
    scene.add(obj);
    obj.updateMatrixWorld(true);

    let tris = 0;
    let calls = 0;
    obj.traverse((child) => {
      const m = child as THREE.Mesh;
      if (!m.isMesh || !m.geometry) return;
      calls += 1;
      const idx = m.geometry.getIndex();
      const pos = m.geometry.getAttribute("position");
      tris += idx ? Math.floor(idx.count / 3) : pos ? Math.floor(pos.count / 3) : 0;
    });

    const box = new THREE.Box3().setFromObject(obj);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    modelStats.triangles = tris;
    modelStats.drawCalls = calls;
    modelStats.sizeL = Number(size.z.toFixed(2));
    modelStats.sizeW = Number(size.x.toFixed(2));
    modelStats.sizeH = Number(size.y.toFixed(2));

    const r = Math.max(1.4, sphere.radius);
    const dist = (r / Math.sin((camera.fov * Math.PI) / 360)) * 0.95;
    orbit.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(dist * 0.68, dist * 0.42, dist * 0.72));
    orbit.minDistance = r * 0.9;
    orbit.maxDistance = r * 6.5;
    orbit.update();

    applyStudioTheme();
    if (autoRotate.value) scheduleLoop();
    else renderOnce();
  } finally {
    if (seq === loadSeq) loading.value = false;
  }
}

watch(
  () => [props.asset?.code ?? "", props.livery] as const,
  ([code]) => {
    if (!code) {
      teardownStage();
      return;
    }
    void loadPreviewModel();
  },
  { flush: "post" },
);

watch(autoRotate, (enabled) => {
  if (enabled && renderer) scheduleLoop();
});

watch(nightPreview, () => {
  applyStudioTheme();
});

onBeforeUnmount(() => {
  teardownStage();
});
</script>

<template>
  <Teleport to="body">
    <div v-if="asset" class="turntable-backdrop" role="dialog" aria-modal="true" aria-label="三维装备图鉴转台" @click.self="emit('close')">
      <section class="turntable-card">
        <header class="turntable-head">
          <div>
            <span class="mono badge">{{ asset.category }} · {{ asset.is_procedural ? "参数化 PBR" : ".GLB 资产" }}</span>
            <h3>{{ asset.label }}</h3>
          </div>
          <button type="button" class="close-btn" aria-label="关闭图鉴弹窗" @click="emit('close')">
            <X :size="17" />
          </button>
        </header>

        <div class="turntable-body">
          <div class="stage-wrap">
            <div ref="stageHost" class="stage-canvas" />
            <div v-if="loading" class="stage-loading mono">正在生成转台模型…</div>
            <div class="stage-overlay mono">
              <span>左键旋转 · 滚轮缩放 · 右键平移</span>
              <span>{{ modelStats.triangles.toLocaleString() }} 三角面 · {{ modelStats.drawCalls }} DC</span>
            </div>
          </div>

          <aside class="turntable-meta">
            <p v-if="proceduralMeta" class="desc">{{ proceduralMeta.description }}</p>
            <p v-else class="desc">静态外部 GLB 三维资产，支持拖放或点击部署至场景地面或屋顶。</p>

            <div class="spec-grid mono">
              <div class="spec-cell">
                <span>实测包围盒 (长×宽×高)</span>
                <strong>{{ modelStats.sizeL }} × {{ modelStats.sizeW }} × {{ modelStats.sizeH }} m</strong>
              </div>
              <div class="spec-cell">
                <span>标称战技尺寸</span>
                <strong>{{ asset.dimensions.length }} × {{ asset.dimensions.width }} × {{ asset.dimensions.height }} m</strong>
              </div>
              <div class="spec-cell">
                <span>网格复杂度</span>
                <strong>{{ modelStats.triangles.toLocaleString() }} 面 / {{ modelStats.drawCalls }} 批次</strong>
              </div>
            </div>

            <div v-if="asset.is_procedural" class="control-block">
              <span class="ctrl-label">涂装方案</span>
              <div class="pill-row">
                <button
                  v-for="item in EQUIPMENT_LIVERIES"
                  :key="item.id"
                  type="button"
                  :class="{ active: livery === item.id }"
                  @click="emit('updateLivery', item.id)"
                >
                  {{ item.label }}
                </button>
              </div>
            </div>

            <div class="control-block">
              <span class="ctrl-label">检视灯光与转台</span>
              <div class="pill-row two">
                <button type="button" :class="{ active: autoRotate }" @click="autoRotate = !autoRotate">
                  {{ autoRotate ? "自转：开" : "自转：关" }}
                </button>
                <button type="button" :class="{ active: nightPreview }" @click="nightPreview = !nightPreview">
                  {{ nightPreview ? "夜景灯效：开" : "夜景灯效：关" }}
                </button>
              </div>
            </div>

            <div class="action-row">
              <button type="button" class="primary" @click="emit('placeAsset', asset)">
                <Plus :size="14" /> 点放部署
              </button>
              <button
                v-if="asset.is_procedural"
                type="button"
                class="secondary"
                :disabled="exportingGlb"
                @click="emit('exportGlb', asset)"
              >
                <Download :size="14" /> {{ exportingGlb ? "导出中…" : "导出 .GLB" }}
              </button>
            </div>
          </aside>
        </div>
      </section>
    </div>
  </Teleport>
</template>

<style scoped>
.turntable-backdrop {
  position: fixed;
  inset: 0;
  z-index: 2200;
  display: grid;
  place-items: center;
  padding: 20px;
  background: rgba(8, 11, 14, 0.76);
  backdrop-filter: blur(6px);
}

.turntable-card {
  width: min(920px, 100%);
  max-height: 92vh;
  border: 1px solid var(--line-strong, rgba(255, 255, 255, 0.16));
  border-radius: 12px;
  background: var(--panel, #13181d);
  color: var(--text-primary, #edf2f4);
  overflow-x: hidden;
  overflow-y: auto;
  box-shadow: 0 24px 70px rgba(0, 0, 0, 0.65);
}

.turntable-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 13px 16px;
  border-bottom: 1px solid var(--line, rgba(255, 255, 255, 0.1));
}

.badge {
  display: inline-block;
  font-size: 10px;
  color: var(--signal, #c9ff57);
  letter-spacing: 0.08em;
}

.turntable-head h3 {
  margin: 3px 0 0;
  font-size: 16px;
}

.close-btn {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface, #1b2127);
  color: var(--text-secondary, #b2bcc4);
  cursor: pointer;
}

.turntable-body {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(260px, 0.95fr);
  gap: 0;
}

.stage-wrap {
  position: relative;
  height: 390px;
  overflow: hidden;
  background: #151b21;
}

.stage-canvas {
  width: 100%;
  height: 100%;
  overflow: hidden;
}

.stage-canvas :deep(canvas) {
  display: block;
  width: 100%;
  height: 100%;
}

.stage-loading {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  background: rgba(15, 20, 26, 0.65);
  color: var(--signal, #c9ff57);
  font-size: 12px;
}

.stage-overlay {
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: 10px;
  display: flex;
  justify-content: space-between;
  padding: 5px 9px;
  border-radius: 6px;
  background: rgba(12, 16, 20, 0.72);
  color: var(--text-muted, #94a1ac);
  font-size: 10.5px;
  pointer-events: none;
}

.turntable-meta {
  display: grid;
  gap: 13px;
  align-content: start;
  padding: 15px 16px;
  border-left: 1px solid var(--line);
}

.desc {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--text-secondary);
}

.spec-grid {
  display: grid;
  gap: 7px;
}

.spec-cell {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 9px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface);
  font-size: 11px;
}

.spec-cell span {
  color: var(--text-muted);
}

.spec-cell strong {
  color: var(--text-primary);
}

.control-block {
  display: grid;
  gap: 6px;
}

.ctrl-label {
  font-size: 11px;
  color: var(--text-muted);
}

.pill-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
}

.pill-row.two {
  grid-template-columns: repeat(2, 1fr);
}

.pill-row button {
  padding: 7px 6px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 11.5px;
  cursor: pointer;
}

.pill-row button.active {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.16);
  color: var(--signal);
  font-weight: 600;
}

.action-row {
  display: flex;
  gap: 8px;
  margin-top: 4px;
}

.action-row button {
  flex: 1;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 9px 10px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.action-row button.primary {
  border: 1px solid var(--signal);
  background: var(--signal);
  color: var(--signal-ink, #0f140d);
}

.action-row button.secondary {
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--text-primary);
}

@media (max-width: 760px) {
  .turntable-body {
    grid-template-columns: 1fr;
  }
}
</style>
