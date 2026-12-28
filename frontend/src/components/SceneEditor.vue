<script setup lang="ts">
import {
  computed,
  markRaw,
  nextTick,
  onBeforeUnmount,
  reactive,
  ref,
  shallowRef,
  watch,
} from "vue";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { GTAOPass } from "three/examples/jsm/postprocessing/GTAOPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { readPhotoProjectors } from "../photoProjectors";
import {
  createSceneSession,
  exportSceneFrames,
  fetchAssets3D,
  fetchSceneMeshes,
  getSceneSession,
  listSceneCaptures,
  listSceneSessions,
  listTrainingSets,
  runSceneBatch,
  saveSceneCapture,
  saveSceneSession,
  type Asset3D,
  type LightingPresetId,
  type SceneCaptureItem,
  type SceneFrame,
  type SceneLightingState,
  type SceneMeshInfo,
  type SceneObjectBBox,
  type SceneObjectState,
  type SceneSessionState,
  type SceneSessionSummary,
} from "../api/scene3d";
import {
  buildOcclusionAnnotations,
  encodeInstanceIdRgb,
  scanInstanceIdBuffer,
  type InstancePixelStats,
} from "../utils/occlusionAnnotator";
import {
  bakeEquipmentThumbnails,
  equipmentThumbnailCacheKey,
} from "../utils/equipmentThumbnails";
import { LIGHTING_PRESETS, fogRange, lightingFromLink, resolveAtmosphere, withWeatherDefaults } from "../utils/atmosphere";
import { createWeatherNoise, createWeatherSky } from "../utils/weatherSky";
import { createWeatherParticleSystem } from "../utils/weatherEffects";
import { createWeatherField } from "../utils/weatherField";
import { createWeatherSurfaces } from "../utils/weatherSurfaces";
import { createWetReflection } from "../utils/wetReflection";
import { createStreetLighting } from "../utils/streetLighting";
import { rememberWeather, restoreWeather } from "../utils/weatherSession";
import {
  createSceneDetailDressing,
  type SceneDetailDressingController,
} from "../utils/sceneDetailDressing";
import type { BuildResult, OrbitCamera } from "../api/builder";
import {
  DEFAULT_PROCEDURAL_SPEC,
  PROCEDURAL_PRESET_LIST,
  decodeProceduralTag,
  normalizeProceduralSpec,
  type ProceduralSceneSpec,
} from "../procedural/terrainField";
import { generateProceduralScene, type ProceduralSceneStats } from "../procedural/sceneGenerator";
import {
  getProceduralEquipmentAssetList,
  isProceduralEquipmentCode,
  type EquipmentLiveryId,
} from "../procedural/equipmentModels";
import {
  buildProceduralEquipmentGroup,
  buildProceduralPropGroup,
  buildProceduralThreeScene,
  exportProceduralEquipmentGlb,
  exportProceduralSceneGlb,
} from "../procedural/proceduralSceneThree";
import {
  classifySceneMeshes,
  DEMO_ASSETS,
  ROUTE_META,
  SCENE_PROPS,
  type InspectorTab,
  type LightingMode,
  type LoadedSceneMeta,
  type ScenePropDef,
  type TransformMode,
  type WorkspaceRoute,
} from "../types/workspace";
import { Download, Sparkles, Star, X } from "./icons";
import GroundPanel from "./GroundPanel.vue";
import OrbitPanel from "./OrbitPanel.vue";
import ExperimentalRoutesMenu from "./editor/ExperimentalRoutesMenu.vue";
import SceneSourcePanel from "./editor/SceneSourcePanel.vue";
import EquipmentPanel from "./editor/EquipmentPanel.vue";
import EquipmentTurntableModal from "./editor/EquipmentTurntableModal.vue";
import TacticalMapModal from "./editor/TacticalMapModal.vue";
import TransformPanel from "./editor/TransformPanel.vue";
import LightingPanel from "./editor/LightingPanel.vue";
import ExportPanel from "./editor/ExportPanel.vue";
import ReconPanel from "./editor/ReconPanel.vue";
import RedrawModal, { type RedrawCaptureBundle } from "./editor/RedrawModal.vue";
import {
  createReconMission,
  listReconMissions,
  syncReconTargets,
  synthesizeReconMission,
  uploadReconFrameBatch,
} from "../api/recon";
import {
  buildTargetRegistryEntries,
  DEFAULT_RECON_CONFIG,
  normalizeReconConfig,
  type ReconMissionConfig,
  type ReconMissionReport,
  type TargetRegistryEntry,
} from "../recon/types";
import {
  createLiveReconSession,
  executeReconMissionCapture,
  type LiveReconSession,
  type LiveReconTelemetry,
  type LiveReconViewMode,
  type ReconProgressUpdate,
} from "../recon/reconSceneViz";
import { drawMilitaryPodHud } from "../recon/podHudCanvas";
import {
  classifyTargetThreat,
  type TacticalMapBuilding,
  type TacticalMapFlightPoint,
  type TacticalMapRoad,
  type TacticalMapSnapshot,
  type TacticalMapTarget,
} from "../recon/tacticalMapGeo";
import type { ReconCameraRigFrame } from "../recon/types";

const props = withDefaults(
  defineProps<{
    visible: boolean;
    standalone?: boolean;
    route?: WorkspaceRoute;
    initialSceneCode?: string;
    initialPanel?: "ground" | "orbit";
    initialView?: string;
    initialLighting?: string;
    downloads?: Array<{ task_id: string; frames: number; url: string }>;
  }>(),
  { visible: false, standalone: false, route: "blender", downloads: () => [] },
);

const emit = defineEmits<{
  close: [];
  exported: [taskId: string];
  changeRoute: [route: WorkspaceRoute];
  openCalibrated2D: [];
}>();

type PlacedItem = {
  id: string;
  code: string;
  label: string;
  category: string;
  kind: "equipment" | "scene_prop";
  object3d: THREE.Object3D;
};

const currentRoute = computed<WorkspaceRoute>(() => props.route || "blender");
const routeInfo = computed(() => ROUTE_META[currentRoute.value]);

const canvasHost = shallowRef<HTMLDivElement | null>(null);
const assets = ref<Asset3D[]>([]);
const assetsLoading = ref(false);
const assetsError = ref("");
const placed = ref<PlacedItem[]>([]);
const selectedId = ref("");
const transformMode = ref<TransformMode>("translate");
const exporting = ref(false);
const exportMessage = ref("");
const exportViewCount = ref(8);
const exportResolution = ref(1024);
const maxOcclusionRatio = ref(0.85);
const skipOccludedFrames = ref(true);
const captures = ref<SceneCaptureItem[]>([]);
const captureBusy = ref(false);
const sceneTextureName = ref("");
const sessionId = ref("");
const sessionTitle = ref("未命名场景");
const sessions = ref<SceneSessionSummary[]>([]);
const sessionMessage = ref("");
const sessionBusy = ref(false);
const batchBusy = ref(false);
const batchMessage = ref("");
const trainingSets = ref<
  Array<{ name: string; frames?: number; classes?: string[]; has_masks?: boolean; path: string }>
>([]);
const sceneMeshes = ref<SceneMeshInfo[]>([]);
const activeSceneCode = ref("");
const sceneMeshLoading = ref(false);
const hasSplat = ref(false);
const splatLoading = ref(false);
const splatError = ref("");
const loadedMeta = ref<LoadedSceneMeta>({});

const lighting = reactive<SceneLightingState>({ ...LIGHTING_PRESETS.day });
let atmosphere = resolveAtmosphere(lighting);
const lightingMode = ref<LightingMode>("relight_all");
// Extra street props can duplicate details already captured in the photo.
// Let the user opt in independently without changing the relit scene.
const relitDetails = ref(true);
const projectedDetails = ref(false);
const detailPreference = () =>
  loadedMeta.value.modeledObjects || (loadedMeta.value.projectedPbr && lightingMode.value === "match_object")
    ? projectedDetails : relitDetails;
const detailDressingEnabled = computed({
  get: () => detailPreference().value,
  set: (enabled: boolean) => { detailPreference().value = enabled; },
});
const ambientMotionEnabled = ref(true);
const clickPlaceMode = ref(false);
const groundAlign = ref(true);
const pendingPlaceCode = ref("");
const dropActive = ref(false);
const placementBusy = ref(false);
const autoOrbit = ref(false);
const sceneReady = ref(false);
const inspectorTab = ref<InspectorTab>("scene");
const inspector = reactive({ x: 0, y: 0, z: 0, yaw: 0, scale: 1 });
const redrawModalOpen = ref(false);
const redrawCapture = ref<RedrawCaptureBundle | null>(null);
const sandboxMode = ref<"procedural" | "flat">("procedural");
const proceduralSpec = reactive<ProceduralSceneSpec>({ ...DEFAULT_PROCEDURAL_SPEC });
const proceduralStats = ref<ProceduralSceneStats | null>(null);
const proceduralBusy = ref(false);
const glbExportBusy = ref(false);
const equipmentLivery = ref<EquipmentLiveryId>("olive_drab");
const exportingEquipmentGlbCode = ref("");
const equipmentThumbnails = reactive<Record<string, string>>({});
const equipmentThumbCache = new Map<string, string>();
const turntableAsset = ref<Asset3D | null>(null);
const viewportTelemetry = reactive({ fps: 0, drawCalls: 0, triangles: 0 });
let thumbAbort: AbortController | null = null;
let fpsFrames = 0;
let fpsLastSample = performance.now();
let lastSceneDrawCalls = 0;
let lastSceneTriangles = 0;

const targetRegistry = ref<TargetRegistryEntry[]>([]);
const reconConfig = reactive<ReconMissionConfig>({ ...DEFAULT_RECON_CONFIG });
const reconRunning = ref(false);
const reconCancelRequested = ref(false);
const reconProgress = ref<ReconProgressUpdate | null>(null);
const reconError = ref("");
const reconReport = ref<ReconMissionReport | null>(null);
const reconMissions = ref<ReconMissionReport[]>([]);
const reconDeployBusy = ref(false);
const liveReconState = ref<LiveReconTelemetry | null>(null);
const liveHudCanvas = ref<HTMLCanvasElement | null>(null);
const lastTacticalSnapshot = shallowRef<TacticalMapSnapshot | null>(null);
const tacticalMapModalOpen = ref(false);
const tacticalOrthoCanvas = shallowRef<HTMLCanvasElement | null>(null);
const tacticalOrthoExtentM = ref(160);
let sceneMapRoads: TacticalMapRoad[] = [];
let sceneMapBuildings: TacticalMapBuilding[] = [];
let liveReconSession: LiveReconSession | null = null;

const classifiedScenes = computed(() => classifySceneMeshes(sceneMeshes.value));
const routeScenes = computed<SceneMeshInfo[]>(() => {
  if (currentRoute.value === "blender") return classifiedScenes.value.blender;
  if (currentRoute.value === "calibrated") return classifiedScenes.value.calibrated;
  if (currentRoute.value === "3dgs") return classifiedScenes.value.splat;
  return [];
});
const routeCounts = computed(() => ({
  calibrated: classifiedScenes.value.calibrated.length,
  splat: classifiedScenes.value.splat.length,
}));
const activeMesh = computed(() => sceneMeshes.value.find((m) => m.code === activeSceneCode.value));
const proceduralPresetLabel = computed(
  () => PROCEDURAL_PRESET_LIST.find((item) => item.id === proceduralSpec.preset)?.label || "程序化三维沙盘",
);
const activeSceneLabel = computed(
  () =>
    activeMesh.value?.label ||
    (currentRoute.value === "sandbox"
      ? sandboxMode.value === "procedural"
        ? `${proceduralPresetLabel.value} · #${proceduralSpec.seed}`
        : "平地自由沙盘"
      : ROUTE_META[currentRoute.value].shortLabel),
);
const availableTabs = computed<Array<{ key: InspectorTab; label: string }>>(() => {
  const firstLabel =
    currentRoute.value === "3dgs"
      ? "3DGS 与装备"
      : currentRoute.value === "sandbox"
        ? sandboxMode.value === "procedural"
          ? "程序化建景"
          : "沙盘与装备"
        : "场景与装备";
  const tabs: Array<{ key: InspectorTab; label: string }> = [{ key: "scene", label: firstLabel }];
  if (currentRoute.value === "calibrated" && activeMesh.value?.plan_url) {
    tabs.push({ key: "ground", label: "地面补全" });
    tabs.push({ key: "orbit", label: "补充视角" });
  }
  tabs.push(
    { key: "recon", label: "无人机侦察" },
    { key: "transform", label: "变换" },
    { key: "light", label: "光照" },
    { key: "export", label: "保存导出" },
  );
  return tabs;
});

const selectedPlaced = computed(() => placed.value.find((item) => item.id === selectedId.value) ?? null);
const placedSummaries = computed(() =>
  placed.value.map((item) => ({ id: item.id, label: item.label, kind: item.kind })),
);

let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene | null = null;
let camera: THREE.PerspectiveCamera | null = null;
let orbit: OrbitControls | null = null;
let gizmo: TransformControls | null = null;
let gizmoHelper: THREE.Object3D | null = null;
let sun: THREE.DirectionalLight | null = null;
let ambientLight: THREE.AmbientLight | null = null;
let ground: THREE.Mesh | null = null;
let groundMaterial: THREE.MeshStandardMaterial | null = null;
let sceneBase: THREE.Object3D | null = null;
let sparkMod: typeof import("@sparkjsdev/spark") | null = null;
let sparkRenderer: (THREE.Object3D & { dispose?: () => void }) | null = null;
let sceneSplat: (THREE.Object3D & { initialized?: Promise<unknown>; dispose?: () => void }) | null = null;
let shadowCatcherMat: THREE.ShadowMaterial | null = null;
let sceneLoadSeq = 0;
let splatLoadSeq = 0;
let photoProjectors: Awaited<ReturnType<typeof readPhotoProjectors>> = null;
let resizeObserver: ResizeObserver | null = null;
let animationHandle = 0;
let itemSeq = 0;
let gridHelper: THREE.GridHelper | null = null;
let hemisphere: THREE.HemisphereLight | null = null;
const weatherClock = { value: 0 };
let skyDome: THREE.Mesh<THREE.BoxGeometry, THREE.ShaderMaterial> | null = null;
let weatherSky: ReturnType<typeof createWeatherSky> | null = null;
let weatherField: ReturnType<typeof createWeatherField> | null = null;
const streetAvailable = ref(false);
let weatherSurfaces: ReturnType<typeof createWeatherSurfaces> | null = null;
let weatherNoise: THREE.DataTexture | null = null;
let wetReflection: ReturnType<typeof createWetReflection> | null = null;
let streetLighting: ReturnType<typeof createStreetLighting> | null = null;
let pmremGenerator: THREE.PMREMGenerator | null = null;
let composer: EffectComposer | null = null;
let composerTarget: THREE.WebGLRenderTarget | null = null;
let renderPass: RenderPass | null = null;
let gtaoPass: GTAOPass | null = null;
let bloomPass: UnrealBloomPass | null = null;
let outputPass: OutputPass | null = null;
let photoGradePass: ShaderPass | null = null;
let weatherParticles: ReturnType<typeof createWeatherParticleSystem> | null = null;
let sceneDetailDressing: SceneDetailDressingController | null = null;
let lastTickTime = performance.now();

class SceneGTAOPass extends GTAOPass {
  render(
    rendererRef: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget,
    deltaTime: number,
    maskActive: boolean,
  ): void {
    const hidden: THREE.Object3D[] = [];
    this.scene.traverse((obj) => {
      if (!obj.visible) return;
      if (
        obj === skyDome ||
        obj === gizmoHelper ||
        obj === gridHelper ||
        obj === sparkRenderer ||
        obj.userData.gtaoExclude === true
      ) {
        obj.visible = false;
        hidden.push(obj);
      }
    });
    try {
      super.render(rendererRef, writeBuffer, readBuffer, deltaTime, maskActive);
    } finally {
      for (const obj of hidden) obj.visible = true;
    }
  }
}

const PHOTO_GRADE_SHADER = {
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uResolution: { value: new THREE.Vector2(1600, 950) },
    uSharpness: { value: 0.12 },
    uWarmth: { value: 0 },
    uContrast: { value: 1.045 },
    uSaturation: { value: 1.025 },
    uVignette: { value: 0.035 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uResolution;
    uniform float uSharpness;
    uniform float uWarmth;
    uniform float uContrast;
    uniform float uSaturation;
    uniform float uVignette;
    varying vec2 vUv;

    void main() {
      vec2 texel = 1.0 / max(uResolution, vec2(1.0));
      vec4 base = texture2D(tDiffuse, vUv);
      vec3 c = base.rgb;

      if (uSharpness > 0.001) {
        vec3 n = texture2D(tDiffuse, vUv + vec2(0.0, texel.y)).rgb;
        vec3 s = texture2D(tDiffuse, vUv - vec2(0.0, texel.y)).rgb;
        vec3 e = texture2D(tDiffuse, vUv + vec2(texel.x, 0.0)).rgb;
        vec3 w = texture2D(tDiffuse, vUv - vec2(texel.x, 0.0)).rgb;
        vec3 blur = 0.25 * (n + s + e + w);
        vec3 highFreq = c - blur;
        float diffLuma = abs(dot(highFreq, vec3(0.299, 0.587, 0.114)));
        float clarityWeight = clamp(diffLuma * 8.0, 0.0, 1.0);
        c = clamp(c + highFreq * (uSharpness * (0.5 + 0.5 * clarityWeight)), 0.0, 1.0);
      }

      c = clamp((c - 0.5) * uContrast + 0.5, 0.0, 1.0);
      float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
      c = mix(vec3(luma), c, uSaturation);

      vec3 splitTint = mix(vec3(-0.004, 0.0, 0.008), vec3(uWarmth, uWarmth * 0.45, -uWarmth * 0.55), smoothstep(0.18, 0.88, luma));
      c = clamp(c + splitTint, 0.0, 1.0);

      vec2 centered = vUv - 0.5;
      float vig = 1.0 - dot(centered, centered) * uVignette * 2.2;
      c *= clamp(vig, 0.85, 1.0);

      gl_FragColor = vec4(c, base.a);
    }
  `,
};

function usePostProcessing(): boolean {
  // OutputPass tone maps the whole frame, including photographed materials
  // with toneMapped=false. Direct rendering keeps AgX on just the lit surfaces.
  return lightingMode.value !== "match_object" &&
    !(lightingMode.value === "splat_hybrid" && sceneSplat && hasSplat.value);
}

function invalidateLightingCache(reflection = true): void {
  if (sun) sun.shadow.needsUpdate = true;
  streetLighting?.invalidate();
  if (reflection) wetReflection?.invalidate();
}

function renderFrame(activeCam: THREE.PerspectiveCamera): void {
  if (!scene || !renderer) return;
  applyFog(activeCam);
  const moving = !!gizmo?.dragging || (detailDressingEnabled.value && ambientMotionEnabled.value)
    || exporting.value || reconRunning.value;
  if (moving) invalidateLightingCache(!!gizmo?.dragging || exporting.value);
  const flatRoad = !!loadedMeta.value.modeledObjects || !!ground;
  wetReflection?.render(renderer, scene, activeCam,
    flatRoad && usePostProcessing() ? atmosphere.wet : 0,
    [gizmoHelper, gridHelper, weatherParticles?.group], moving, weatherClock.value);
  if (!usePostProcessing() || !composer) {
    renderer.render(scene, activeCam);
    return;
  }
  if (renderPass) renderPass.camera = activeCam;
  if (gtaoPass) gtaoPass.camera = activeCam;
  if (photoGradePass && composerTarget) {
    photoGradePass.uniforms.uResolution.value.set(composerTarget.width, composerTarget.height);
  }
  composer.render();
}

type PhotoCalibration = {
  up: number[];
  size: number[];
  principal: number[];
  focalRatio: number;
  center: THREE.Vector3;
  radius: number;
  bounds: THREE.Box3;
};
let sceneCamera: { position: number[]; target: number[]; fov: number; calibration?: PhotoCalibration;
  reference?: Pick<PhotoCalibration, "size" | "principal" | "up" | "focalRatio"> } | null = null;
let matchPhoto = false;
let orbitCalibration: OrbitCamera | undefined;
const requestedView = ref<string>();
let cameraRoll = 0;
const worldUp = new THREE.Vector3(0, 1, 0);
const viewForward = new THREE.Vector3(), viewRight = new THREE.Vector3(), viewUp = new THREE.Vector3();

function alignOrbitUp(captureRoll = false): void {
  if (!camera || !orbit || !matchPhoto) return;
  viewForward.subVectors(orbit.target, camera.position).normalize();
  viewRight.crossVectors(viewForward, worldUp);
  if (viewRight.lengthSq() < 1e-12) return;
  viewRight.normalize();
  viewUp.crossVectors(viewRight, viewForward);
  if (captureRoll) cameraRoll = Math.atan2(camera.up.dot(viewRight), camera.up.dot(viewUp));
  camera.up.copy(viewUp).multiplyScalar(Math.cos(cameraRoll)).addScaledVector(viewRight, Math.sin(cameraRoll));
  camera.lookAt(orbit.target);
}

function updateViewportProjection(): void {
  if (!camera) return;
  // Preserve centimetre-scale road layers in the depth buffer at survey
  // altitude, restoring the short near plane for street-level inspection.
  camera.near = aerialNearPlane();
  camera.updateProjectionMatrix();
  const cal = matchPhoto && (orbitCalibration || sceneCamera?.calibration || sceneCamera?.reference || photoProjectors?.reference);
  if (!cal) return;
  const ratio = cal.size[0] / cal.size[1];
  // Fill the main viewport without exposing unobserved strips at the image
  // boundary. The calibration editor still needs every source pixel visible.
  const cover = (loadedMeta.value.projectedPbr || sceneCamera?.reference) && !orbitCalibration && currentRoute.value === "blender";
  const fit = cover ? Math.max(1, camera.aspect / ratio) : Math.min(1, camera.aspect / ratio);
  const m = camera.projectionMatrix.elements;
  m[0] *= cal.focalRatio * fit;
  m[5] *= fit;
  m[8] = (1 - 2 * cal.principal[0]) * fit * ratio / camera.aspect;
  m[9] = (2 * cal.principal[1] - 1) * fit;
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

function aerialNearPlane(): number {
  if (!camera || !(loadedMeta.value.projectedPbr || loadedMeta.value.modeledObjects)) return 0.1;
  return THREE.MathUtils.clamp(camera.position.y * .01, .1, 5);
}

const litMaterials = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();
const photoMaterials = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();
const pointerStart = new THREE.Vector2();
let shadowRadius = 120;
let sceneFogBasis = { radius: 45, cameraDistance: 30 };

function applyFog(activeCam = camera): void {
  if (!scene) return;
  const range = fogRange(atmosphere.density, activeCam?.position.y ?? 0);
  if (!range) {
    scene.fog = null;
    return;
  }
  if (!(scene.fog instanceof THREE.Fog)) scene.fog = new THREE.Fog(0xffffff);
  scene.fog.color.copy(atmosphere.haze);
  scene.fog.near = range.near;
  scene.fog.far = range.far;
}

function shouldCastSceneShadow(name: string): boolean {
  const lower = name.toLowerCase();
  return (
    !lower.includes("ground") &&
    !lower.includes("foundation") &&
    !lower.includes("horizon") &&
    !lower.includes("skirt") &&
    !lower.includes("road_asphalt") &&
    !lower.includes("road_concrete")
  );
}

function clearSceneDetailDressing(): void {
  if (sceneDetailDressing && scene) scene.remove(sceneDetailDressing.group);
  sceneDetailDressing?.dispose();
  sceneDetailDressing = null;
}

function rebuildSceneDetailDressing(): void {
  clearSceneDetailDressing();
  if (!scene || !sceneBase) return;
  sceneDetailDressing = markRaw(
    createSceneDetailDressing(sceneBase, {
      sampleHeight: surfaceYAt,
    }),
  );
  scene.add(sceneDetailDressing.group);
}

function stepSceneDetailDressing(dtSec: number): void {
  sceneDetailDressing?.update(dtSec, {
    motionEnabled: ambientMotionEnabled.value && detailDressingEnabled.value,
    windFactor: (lighting.weather ?? "clear") === "clear" ? 0.35 : 0.65 + (lighting.rain_intensity ?? 0) * 0.9,
    duskFactor: atmosphere.dusk,
    nightMode: Boolean(lighting.night_mode),
    obstacles: placed.value.map((p) => ({
      x: p.object3d.position.x,
      z: p.object3d.position.z,
      radius: 4.2,
    })),
  });
}

function applyLighting(): void {
  if (!sun || !ambientLight || !scene) return;
  atmosphere = resolveAtmosphere(lighting);
  const { night: isNight, dusk: duskFactor, wet: wetness } = atmosphere;
  const splatMode = lightingMode.value === "splat_hybrid" && !!sceneSplat && hasSplat.value;
  const matchObject = lightingMode.value === "match_object";
  const envUnlit = matchObject && !loadedMeta.value.projectedPbr;
  if (sceneSplat) sceneSplat.visible = splatMode;
  sun.position.copy(sun.target.position).addScaledVector(atmosphere.direction, shadowRadius * 2.5);
  sun.intensity = atmosphere.direct;
  sun.color.copy(atmosphere.sun);
  sun.shadow.radius = atmosphere.shadowRadius;
  sun.shadow.intensity = atmosphere.shadowStrength;
  invalidateLightingCache();
  ambientLight.intensity = atmosphere.ambient;
  if (hemisphere) {
    hemisphere.color.copy(atmosphere.skyFill);
    hemisphere.groundColor.copy(atmosphere.bounce);
    hemisphere.intensity = atmosphere.hemi;
  }
  if (renderer) {
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = splatMode ? 1.08 : atmosphere.exposure;
  }
  if (skyDome) skyDome.visible = !splatMode;
  if (weatherSky && pmremGenerator) scene.environment = weatherSky.update(atmosphere, pmremGenerator);
  scene.environmentIntensity = envUnlit ? .14 : atmosphere.environment;
  scene.background = atmosphere.haze;
  applyFog();
  if (gtaoPass) {
    gtaoPass.enabled = usePostProcessing();
    gtaoPass.blendIntensity = isNight ? .49 : .68 + .1 * atmosphere.cover;
  }
  if (bloomPass) {
    const bloom = THREE.MathUtils.clamp(lighting.bloom_strength ?? 0, 0, 1);
    bloomPass.enabled = usePostProcessing() && bloom > .005;
    bloomPass.strength = bloom * (isNight ? .76 : .36);
    bloomPass.threshold = isNight ? .65 : 1.35;
    bloomPass.radius = isNight ? .22 : .16;
  }
  if (photoGradePass) {
    photoGradePass.enabled = usePostProcessing();
    photoGradePass.uniforms.uWarmth.value = isNight ? -.004 : duskFactor * .012;
    photoGradePass.uniforms.uContrast.value = isNight ? 1.005 : 1.052;
    photoGradePass.uniforms.uSaturation.value = isNight ? .95 : 1.045 - .065 * atmosphere.cover;
  }
  weatherField?.rebuild(sceneBase);
  streetAvailable.value = !!weatherField?.street;
  if (weatherField) streetLighting?.set(weatherField.mounts, !splatMode && !matchObject && !detailDressingEnabled.value, isNight, duskFactor);
  if (sceneBase) {
    const originalColors = sceneBase.userData.global_surface === true || !!photoProjectors;
    sceneBase.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh) return;
      if (!litMaterials.has(mesh)) litMaterials.set(mesh, mesh.material);
      if (splatMode && shadowCatcherMat) {
        mesh.material = shadowCatcherMat;
        mesh.receiveShadow = true;
        mesh.castShadow = false;
        mesh.renderOrder = 20;
      } else {
        if (matchObject && !photoMaterials.has(mesh)) {
          const originals = litMaterials.get(mesh)!;
          let receiver: THREE.Object3D | null = mesh;
          while (receiver && receiver.userData.photo_projectors !== false) receiver = receiver.parent;
          const convert = (mat: THREE.Material) => {
            const projectable = !receiver && !mat.transparent;
            if (loadedMeta.value.projectedPbr && photoProjectors) {
              return projectable ? photoProjectors.projectedPBR(mat) : mat;
            }
            const source = mat as THREE.MeshStandardMaterial;
            const material = new THREE.MeshBasicMaterial({
              map: source.map || null,
              color: source.color || 0xffffff,
              vertexColors: source.vertexColors,
              side: source.side,
              alphaMap: source.alphaMap ?? null,
              alphaTest: source.alphaTest,
              alphaToCoverage: source.alphaToCoverage,
              transparent: source.transparent,
              opacity: source.opacity,
              depthTest: source.depthTest,
              depthWrite: source.depthWrite,
              toneMapped: !originalColors,
            });
            if (projectable && !mat.alphaTest) photoProjectors?.bind(material);
            return material;
          };
          photoMaterials.set(mesh, Array.isArray(originals) ? originals.map(convert) : convert(originals));
        }
        mesh.material = (matchObject ? photoMaterials : litMaterials).get(mesh)!;
        mesh.renderOrder = 0;
        mesh.receiveShadow = !envUnlit;
        mesh.castShadow = shouldCastSceneShadow(mesh.name);
      }
    });
  }
  if (ground) ground.receiveShadow = true;
  for (const item of placed.value) {
    item.object3d.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    });
  }
  weatherSurfaces?.set(atmosphere, !splatMode && !matchObject);
  if (!splatMode && !matchObject) {
    weatherSurfaces?.attach(sceneBase);
    weatherSurfaces?.attach(ground);
    for (const item of placed.value) weatherSurfaces?.attach(item.object3d, item.kind === "equipment");
  }
  weatherParticles?.set(lighting.weather ?? "clear", lighting.rain_intensity ?? 0, isNight);
  sceneDetailDressing?.applyLighting({
    enabled: detailDressingEnabled.value && !envUnlit && !splatMode,
    duskFactor: envUnlit || splatMode ? 0 : duskFactor,
    nightMode: isNight && !envUnlit && !splatMode,
    wetness: envUnlit || splatMode ? 0 : wetness,
  });
}

function lightingPreset(preset: LightingPresetId): void {
  if (currentRoute.value !== "3dgs") {
    lightingMode.value = "relight_all";
  }
  Object.assign(lighting, LIGHTING_PRESETS[preset]);
}

function syncGizmoVisibility(): void {
  if (!gizmo || !gizmoHelper) return;
  const target = inspectorTab.value === "transform" ? selectedPlaced.value?.object3d ?? null : null;
  if (target) {
    gizmo.attach(target);
    gizmo.enabled = true;
    gizmoHelper.visible = true;
    syncInspector();
  } else {
    gizmo.detach();
    gizmo.enabled = false;
    gizmoHelper.visible = false;
  }
}

function deselectItem(): void {
  selectedId.value = "";
  syncGizmoVisibility();
}

watch(lighting, applyLighting, { deep: true });
watch(lightingMode, applyLighting);
watch(detailDressingEnabled, applyLighting);
watch(ambientMotionEnabled, () => stepSceneDetailDressing(0));
watch([inspectorTab, selectedId], syncGizmoVisibility);
watch(equipmentLivery, (livery) => {
  for (const a of assets.value) {
    const cached = equipmentThumbCache.get(equipmentThumbnailCacheKey(a, livery));
    if (cached) equipmentThumbnails[a.code] = cached;
  }
  void refreshEquipmentThumbnails();
});

function refreshEquipmentThumbnails(): void {
  if (!assets.value.length) return;
  thumbAbort?.abort();
  thumbAbort = new AbortController();
  const cacheObj = Object.fromEntries(equipmentThumbCache.entries());
  void bakeEquipmentThumbnails({
    assets: assets.value,
    livery: equipmentLivery.value,
    cache: cacheObj,
    loadAsset: loadAssetObject,
    onThumb: (code, cacheKey, dataUrl) => {
      equipmentThumbCache.set(cacheKey, dataUrl);
      equipmentThumbnails[code] = dataUrl;
    },
    signal: thumbAbort.signal,
  });
}

function disposeObject(root: THREE.Object3D): void {
  root.traverse((child) => {
    if (child === sparkRenderer || child === sceneSplat || child.userData.isSparkObject === true) return;
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.geometry?.dispose();
    const materials = new Set(
      [mesh.material, litMaterials.get(mesh), photoMaterials.get(mesh)].flat().filter(Boolean) as THREE.Material[],
    );
    for (const material of materials) {
      if (material === shadowCatcherMat) continue;
      for (const key of ["map", "alphaMap", "normalMap", "roughnessMap", "metalnessMap", "aoMap"] as const) {
        const texture = (material as THREE.MeshStandardMaterial)[key];
        texture?.dispose();
      }
      material.dispose();
    }
  });
}

function clearSceneSplat(): void {
  if (sceneSplat && scene) scene.remove(sceneSplat);
  sceneSplat?.dispose?.();
  sceneSplat = null;
  hasSplat.value = false;
  splatLoading.value = false;
  splatError.value = "";
}

async function ensureSparkRenderer(): Promise<typeof import("@sparkjsdev/spark") | null> {
  if (!scene || !renderer) return null;
  if (!sparkMod) sparkMod = await import("@sparkjsdev/spark");
  if (!sparkRenderer) {
    const inst = markRaw(new sparkMod.SparkRenderer({ renderer }));
    inst.userData.isSparkObject = true;
    scene.add(inst);
    sparkRenderer = inst;
  }
  return sparkMod;
}

function buildGround(): void {
  if (!scene) return;
  sceneLoadSeq += 1;
  splatLoadSeq += 1;
  clearSceneSplat();
  clearSceneDetailDressing();
  photoProjectors?.dispose();
  photoProjectors = null;
  loadedMeta.value = {};
  if (ground) {
    scene.remove(ground);
    disposeObject(ground);
  }
  if (sceneBase) {
    scene.remove(sceneBase);
    disposeObject(sceneBase);
    sceneBase = null;
  }
  const geometry = new THREE.PlaneGeometry(60, 60);
  geometry.rotateX(-Math.PI / 2);
  groundMaterial = new THREE.MeshStandardMaterial({
    color: 0x2a3128,
    roughness: 0.92,
    metalness: 0.0,
  });
  ground = new THREE.Mesh(geometry, groundMaterial);
  ground.receiveShadow = true;
  ground.name = "ground";
  scene.add(ground);
}

function tuneSceneMaterialPBR(
  mesh: THREE.Mesh,
  mat: THREE.MeshStandardMaterial,
  maxAniso: number,
  isEquipment = false,
): void {
  if (mat.map) {
    mat.map.colorSpace = THREE.SRGBColorSpace;
    mat.map.anisotropy = maxAniso;
  }
  if (mat.normalMap) mat.normalMap.anisotropy = maxAniso;
  if (mat.roughnessMap) mat.roughnessMap.anisotropy = maxAniso;
  if (mat.metalnessMap) mat.metalnessMap.anisotropy = maxAniso;
  if (mat.aoMap) mat.aoMap.anisotropy = maxAniso;

  if (isEquipment) {
    mat.roughness = mat.roughnessMap ? 0.58 : Math.min(mat.roughness, 0.38);
    mat.metalness = mat.metalnessMap ? 1.0 : Math.max(mat.metalness, 0.35);
    mat.envMapIntensity = 1.95;
    mat.needsUpdate = true;
    return;
  }

  if (mat.alphaTest >= 0.35) {
    mat.transparent = false;
    mat.depthWrite = true;
    mat.side = THREE.DoubleSide;
    mat.envMapIntensity = 0.16;
    mat.roughness = Math.max(mat.roughness, 0.84);
    mesh.userData.gtaoExclude = true;
    mat.needsUpdate = true;
    return;
  }

  const lower = (mat.name || "").toLowerCase();
  if (
    lower.includes("glass") ||
    lower.includes("solarcollector") ||
    lower.includes("headlight") ||
    lower.includes("taillight")
  ) {
    mat.roughness = mat.roughnessMap ? 0.16 : Math.min(mat.roughness, 0.12);
    mat.metalness = Math.max(mat.metalness, 0.18);
    mat.envMapIntensity = 2.4;
  } else if (
    lower.includes("car_paint") ||
    lower.includes("roofsilver") ||
    lower.includes("roofblue") ||
    lower.includes("windowframe") ||
    lower.includes("solartank") ||
    lower.includes("shopshutter") ||
    lower.includes("steel") ||
    lower.includes("irongate")
  ) {
    mat.envMapIntensity = 1.8;
    if (lower.includes("roofblue") || lower.includes("roofsilver")) {
      mat.roughness = mat.roughnessMap ? 0.4 : Math.min(mat.roughness, 0.34);
      mat.metalness = Math.max(mat.metalness, 0.45);
    }
  } else {
    mat.envMapIntensity = 0.18;
  }
  mat.needsUpdate = true;
}

/** Load a GLB scene base (and optionally lazy-load 3DGS splats only when in the 3DGS route). */
async function loadSceneMesh(mesh: SceneMeshInfo, keepView = false, loadSplat = currentRoute.value === "3dgs"): Promise<void> {
  if (!scene) return;
  stopLiveRecon();
  const targetScene = scene;
  const myLoadSeq = ++sceneLoadSeq;
  sceneMeshLoading.value = true;
  exportMessage.value = "";
  try {
    const gltf = await new GLTFLoader().loadAsync(mesh.url);
    const root = gltf.scene;
    const maxAniso = Math.min(16, renderer?.capabilities.getMaxAnisotropy() || 1);
    const nextProjectors = await readPhotoProjectors(gltf.parser, root.userData.photo_projectors, maxAniso);
    if (scene !== targetScene || myLoadSeq !== sceneLoadSeq) {
      nextProjectors?.dispose();
      disposeObject(root);
      return;
    }
    photoProjectors?.dispose();
    photoProjectors = nextProjectors;
    splatLoadSeq += 1;
    clearSceneSplat();
    if (ground) {
      scene.remove(ground);
      disposeObject(ground);
      ground = null;
      groundMaterial = null;
    }
    if (sceneBase) {
      scene.remove(sceneBase);
      disposeObject(sceneBase);
      sceneBase = null;
    }
    proceduralStats.value = null;
    root.traverse((child) => {
      const m = child as THREE.Mesh;
      if (m.isMesh) {
        for (const material of Array.isArray(m.material) ? m.material : [m.material]) {
          tuneSceneMaterialPBR(m, material as THREE.MeshStandardMaterial, maxAniso, false);
        }
        m.castShadow = shouldCastSceneShadow(m.name);
        m.receiveShadow = true;
      }
    });

    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    const completed = mesh.kind === "photo_completed_village" || root.userData.preserve_scale === true;
    const uniform = completed ? 1 : 80 / maxDim;
    root.scale.setScalar(uniform);
    const scaled = new THREE.Box3().setFromObject(root);
    const center = scaled.getCenter(new THREE.Vector3());
    if (!completed) {
      root.position.x -= center.x;
      root.position.z -= center.z;
      root.position.y -= scaled.min.y;
    }
    root.name = `scene_${mesh.code}`;
    scene.add(root);
    sceneBase = markRaw(root);
    syncMapContextFromMeshRoot(root);
    lastTacticalSnapshot.value = null;
    activeSceneCode.value = mesh.code;
    sceneTextureName.value = `scene:${mesh.code}`;
    loadedMeta.value = {
      modeledObjects: root.userData.modeled_objects,
      projectedPbr: mesh.kind === "photo_completed_village" && !!photoProjectors,
      buildingCount: Number(root.userData.building_count) || undefined,
      referenceImageUrl:
        typeof root.userData.reference_image_url === "string" ? root.userData.reference_image_url : undefined,
      completionNote:
        typeof root.userData.completion_note === "string" ? root.userData.completion_note : undefined,
    };

    sceneCamera = completed
      ? {
          position: root.userData.camera_position || [6.3, 37.6, 87.8],
          target: root.userData.camera_target || [0, 2, -10],
          fov: Number(root.userData.camera_fov) || 40,
        }
      : { position: [45, 45, 55], target: [0, 5, 0], fov: 45 };
    if (mesh.kind === "calibrated_building_scene" && root.userData.reference_size) {
      const meta = root.userData;
      const fit = scaled.clone();
      const footprint = meta.footprint_bounds_xz;
      if (
        Array.isArray(footprint) &&
        footprint.length === 2 &&
        footprint.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))
      ) {
        fit.min.x = footprint[0][0];
        fit.min.z = footprint[0][1];
        fit.max.x = footprint[1][0];
        fit.max.z = footprint[1][1];
      }
      sceneCamera.calibration = {
        up: meta.camera_up,
        size: meta.reference_size,
        principal: meta.principal,
        focalRatio: meta.focal_ratio,
        center: fit.getCenter(new THREE.Vector3()),
        bounds: fit,
        radius: Math.max(1, fit.getSize(new THREE.Vector3()).length() / 2),
      };
    }
    if (loadedMeta.value.modeledObjects && root.userData.reference_size) {
      const meta = root.userData;
      sceneCamera.reference = { size: meta.reference_size, up: meta.camera_up,
        principal: meta.principal, focalRatio: meta.focal_ratio };
    }
    if (loadedMeta.value.projectedPbr && photoProjectors) {
      sceneCamera.fov = photoProjectors.reference.fov;
    }
    photoProjectors?.center.copy(sceneCamera.calibration?.center || new THREE.Vector3().fromArray(sceneCamera.target));
    if (orbit && camera) {
      const radius = sceneCamera.calibration?.radius;
      const distance = new THREE.Vector3().fromArray(sceneCamera.position).distanceTo(
        loadedMeta.value.modeledObjects ? new THREE.Vector3().fromArray(sceneCamera.target) : center);
      const meshRadius = Math.max(15, scaled.getSize(new THREE.Vector3()).length() * 0.5);
      sceneFogBasis = {
        radius: Math.max(meshRadius, radius ?? 0),
        cameraDistance: distance,
      };
      orbit.minDistance = radius ? Math.min(5, radius / 5) : 5;
      const halfFov = THREE.MathUtils.degToRad(sceneCamera.fov / 2);
      orbit.maxDistance = radius
        ? Math.max(650, 8 * radius, 2 * distance, (2 * radius) / (Math.tan(halfFov) * Math.min(1, camera.aspect)))
        : Math.max(650, 2 * distance, 4 * meshRadius);
      camera.far = Math.max(2400, orbit.maxDistance * 2, orbit.maxDistance + size.length());
      applyFog();
    }
    if (gridHelper) gridHelper.visible = false;

    if (loadSplat && mesh.splat_url) {
      const token = ++splatLoadSeq;
      splatLoading.value = true;
      splatError.value = "";
      try {
        const spark = await ensureSparkRenderer();
        if (!spark || scene !== targetScene || token !== splatLoadSeq || myLoadSeq !== sceneLoadSeq) return;
        const nextSplat = markRaw(new spark.SplatMesh({ url: mesh.splat_url }));
        nextSplat.userData.isSparkObject = true;
        const tf = mesh.splat_transform;
        if (tf?.position?.length === 3) nextSplat.position.fromArray(tf.position);
        if (tf?.rotation?.length === 3) nextSplat.rotation.set(tf.rotation[0], tf.rotation[1], tf.rotation[2]);
        if (tf?.scale?.length === 3) nextSplat.scale.fromArray(tf.scale);
        nextSplat.name = `splat_${mesh.code}`;
        scene.add(nextSplat);
        await nextSplat.initialized;
        if (scene !== targetScene || token !== splatLoadSeq || myLoadSeq !== sceneLoadSeq) {
          targetScene.remove(nextSplat);
          nextSplat.dispose();
          return;
        }
        sceneSplat = nextSplat;
        hasSplat.value = true;
        if (!keepView) lightingMode.value = "splat_hybrid";
      } catch (err) {
        console.warn("3DGS 加载失败，回退至网格底座:", err);
        splatError.value = `3DGS 点云未就绪（已回退代理网格）：${err instanceof Error ? err.message : String(err)}`;
        if (!keepView) {
          lightingMode.value = root.userData.global_surface === true || photoProjectors ? "match_object" : "relight_all";
        }
      } finally {
        if (token === splatLoadSeq) splatLoading.value = false;
      }
    } else if (currentRoute.value === "calibrated") {
      if (!keepView) {
        lightingMode.value = root.userData.global_surface === true || photoProjectors ? "match_object" : "relight_all";
      }
    } else {
      lightingMode.value = "relight_all";
    }

    sceneReady.value = true;
    rebuildSceneDetailDressing();
    applyLighting();
    if (!keepView) cameraView("photo");
    fitShadowCamera();
  } catch (error) {
    if (myLoadSeq === sceneLoadSeq) {
      exportMessage.value = `场景底座加载失败：${error instanceof Error ? error.message : String(error)}`;
    }
  } finally {
    if (myLoadSeq === sceneLoadSeq) sceneMeshLoading.value = false;
  }
}

async function applyBuiltScene(result: BuildResult, message: string): Promise<void> {
  sceneMeshes.value = [result.scene, ...sceneMeshes.value.filter((s) => s.code !== result.scene.code)];
  await loadSceneMesh(result.scene, true, false);
  if (activeSceneCode.value === result.scene.code) exportMessage.value = message;
}

function resetFlatGround(): void {
  stopLiveRecon(false);
  sceneMapRoads = [];
  sceneMapBuildings = [];
  tacticalOrthoCanvas.value = null;
  lastTacticalSnapshot.value = null;
  sandboxMode.value = "flat";
  proceduralStats.value = null;
  activeSceneCode.value = "";
  sceneTextureName.value = "";
  buildGround();
  lightingMode.value = "relight_all";
  sceneReady.value = true;
  sceneCamera = null;
  sceneFogBasis = { radius: 45, cameraDistance: 30 };
  applyFog();
  if (gridHelper) gridHelper.visible = true;
  applyLighting();
  cameraView("photo");
  fitShadowCamera();
}

function surfaceYAt(x: number, z: number): number | null {
  const targets = [sceneBase, ground].filter(Boolean) as THREE.Object3D[];
  if (!targets.length) return null;
  const ray = new THREE.Raycaster(new THREE.Vector3(x, 500, z), new THREE.Vector3(0, -1, 0));
  for (const hit of ray.intersectObjects(targets, true)) {
    const n = hit.face?.normal.clone().transformDirection(hit.object.matrixWorld);
    if (!n || n.y > 0.35) return hit.point.y;
  }
  return null;
}

function applyProceduralScene(patch?: Partial<ProceduralSceneSpec>, keepView = false): void {
  if (!scene || proceduralBusy.value) return;
  stopLiveRecon(false);
  lastTacticalSnapshot.value = null;
  proceduralBusy.value = true;
  sandboxMode.value = "procedural";
  try {
    const nextSpec = normalizeProceduralSpec({ ...proceduralSpec, ...patch });
    Object.assign(proceduralSpec, nextSpec);
    sceneLoadSeq += 1;
    splatLoadSeq += 1;
    clearSceneSplat();
    photoProjectors?.dispose();
    photoProjectors = null;
    if (ground) {
      scene.remove(ground);
      disposeObject(ground);
      ground = null;
      groundMaterial = null;
    }
    if (sceneBase) {
      scene.remove(sceneBase);
      disposeObject(sceneBase);
      sceneBase = null;
    }

    const data = generateProceduralScene(nextSpec);
    const maxAniso = Math.min(16, renderer?.capabilities.getMaxAnisotropy() || 1);
    const root = buildProceduralThreeScene(data, maxAniso);
    scene.add(root);
    sceneBase = markRaw(root);
    syncMapContextFromProcedural(root);
    activeSceneCode.value = `PROC_${data.spec.preset.toUpperCase()}`;
    sceneTextureName.value = data.tag;
    proceduralStats.value = data.stats;
    loadedMeta.value = {
      buildingCount: data.stats.buildingCount,
      completionNote: data.completionNote,
    };
    sceneCamera = {
      position: [...data.camera.position],
      target: [...data.camera.target],
      fov: data.camera.fov,
    };

    if (orbit && camera) {
      const dist = Math.hypot(
        data.camera.position[0] - data.camera.target[0],
        data.camera.position[1] - data.camera.target[1],
        data.camera.position[2] - data.camera.target[2],
      );
      sceneFogBasis = { radius: data.spec.sizeM * 0.65, cameraDistance: dist };
      orbit.minDistance = 5;
      orbit.maxDistance = Math.max(650, data.spec.sizeM * 4);
      camera.far = Math.max(2400, orbit.maxDistance * 2);
      applyFog();
    }
    if (gridHelper) gridHelper.visible = false;
    lightingMode.value = "relight_all";
    sceneReady.value = true;
    rebuildSceneDetailDressing();
    applyLighting();
    if (!keepView) cameraView("photo");

    if (groundAlign.value && placed.value.length > 0) {
      for (const item of placed.value) {
        const y = surfaceYAt(item.object3d.position.x, item.object3d.position.z);
        if (y !== null) item.object3d.position.y = y;
      }
      syncInspector();
    }

    fitShadowCamera();
    exportMessage.value = `已生成${data.label}（${data.stats.buildingCount} 栋建筑 · ${data.stats.drawCalls} 次绘制）`;
  } finally {
    proceduralBusy.value = false;
  }
}

async function downloadProceduralGlb(): Promise<void> {
  if (!sceneBase || glbExportBusy.value) return;
  glbExportBusy.value = true;
  exportMessage.value = "正在打包导出程序化场景 .GLB…";
  try {
    const blob = await exportProceduralSceneGlb(sceneBase);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${proceduralSpec.preset}_seed${proceduralSpec.seed}.glb`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    exportMessage.value = `已导出 ${link.download}（${(blob.size / (1024 * 1024)).toFixed(2)} MB）`;
  } catch (error) {
    exportMessage.value = `GLB 导出失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    glbExportBusy.value = false;
  }
}

function stopCameraMotion(): void {
  if (!orbit) return;
  autoOrbit.value = false;
  orbit.autoRotate = false;
  const damped = orbit.enableDamping;
  orbit.enableDamping = false;
  orbit.update();
  orbit.enableDamping = damped;
}

function showOrbitCamera(pose: OrbitCamera): void {
  if (!camera || !orbit) return;
  stopCameraMotion();
  orbitCalibration = pose;
  requestedView.value = undefined;
  matchPhoto = true;
  camera.position.fromArray(pose.position);
  camera.up.fromArray(pose.up);
  camera.fov = pose.fov;
  orbit.target.fromArray(pose.target);
  camera.lookAt(orbit.target);
  alignOrbitUp(true);
  updateViewportProjection();
  orbit.update();
}

function cameraView(view: "photo" | "back" | "left" | "right" | "top" | "focus" | "drone" | "street"): void {
  if (!camera || !orbit) return;
  stopCameraMotion();
  orbitCalibration = undefined;
  const target = new THREE.Vector3().fromArray(sceneCamera?.target || [0, 1, 0]);
  const cal = sceneCamera?.calibration;
  const photo = cal || sceneCamera?.reference || (loadedMeta.value.projectedPbr ? photoProjectors?.reference : undefined);
  autoOrbit.value = false;
  orbit.autoRotate = false;
  matchPhoto = view === "photo" && !!photo;
  if (cal && (view === "back" || view === "top")) target.copy(cal.center);
  if (view === "photo") {
    camera.position.fromArray(sceneCamera?.position || [25, 25, 30]);
    camera.fov = sceneCamera?.fov || 45;
  } else if (view === "street" && weatherField?.street) {
    target.copy(weatherField.street.target);
    camera.position.copy(weatherField.street.eye);
    camera.fov = 49;
  } else if (view === "drone") {
    if (placed.value.length > 0) {
      const box = new THREE.Box3();
      for (const item of placed.value) box.expandByObject(item.object3d);
      if (!box.isEmpty()) box.getCenter(target);
    }
    const span = Math.max(36, Math.min(95, sceneFogBasis.radius * 0.92));
    camera.position.copy(target).add(new THREE.Vector3(span * 0.65, span * 0.72, span * 0.65));
    camera.fov = 45;
  } else if ((view === "left" || view === "right") && sceneCamera) {
    const offset = new THREE.Vector3().fromArray(sceneCamera.position).sub(target);
    if (Math.hypot(offset.x, offset.z) < 1) offset.set(0, .55, 1).setLength(Math.max(20, offset.length()));
    offset.applyAxisAngle(worldUp, view === "left" ? -Math.PI/2 : Math.PI/2);
    camera.position.copy(target).add(offset);
    camera.fov = sceneCamera.fov;
  } else if (view === "back" || view === "top") {
    const offset = view === "back" ? new THREE.Vector3(-45, 48, -85) : new THREE.Vector3(0, 155, 0.001);
    if ((loadedMeta.value.projectedPbr || loadedMeta.value.modeledObjects) && sceneCamera) {
      // A fixed 100 m orbit crops most of a high-altitude aerial survey.
      const front = new THREE.Vector3().fromArray(sceneCamera.position).sub(target);
      camera.fov = sceneCamera.fov;
      if (view === "back") offset.set(-front.x, front.y, -front.z);
      else offset.setLength(front.length() * 1.15);
    }
    if (cal) {
      if (view === "back" && sceneCamera) {
        const front = new THREE.Vector3()
          .fromArray(sceneCamera.position)
          .sub(new THREE.Vector3().fromArray(sceneCamera.target));
        if (Math.hypot(front.x, front.z) > 0.001) offset.set(-front.x, front.y, -front.z);
      }
      const direction = offset.clone().normalize();
      const right = new THREE.Vector3(0, 1, 0).cross(direction).normalize();
      const up = direction.clone().cross(right);
      const tanY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const tanX = tanY * camera.aspect;
      let fit = 1;
      for (const x of [cal.bounds.min.x, cal.bounds.max.x]) {
        for (const y of [cal.bounds.min.y, cal.bounds.max.y]) {
          for (const z of [cal.bounds.min.z, cal.bounds.max.z]) {
            const corner = new THREE.Vector3(x, y, z).sub(target);
            fit = Math.max(fit, corner.dot(direction) + Math.max(Math.abs(corner.dot(right)) / tanX, Math.abs(corner.dot(up)) / tanY));
          }
        }
      }
      offset.setLength(1.12 * fit);
    }
    camera.position.copy(target).add(offset);
  } else if (selectedPlaced.value) {
    const bounds = new THREE.Box3().setFromObject(selectedPlaced.value.object3d);
    bounds.getCenter(target);
    camera.position.copy(target).add(new THREE.Vector3(14, 12, 18));
  }
  camera.up.set(0, 1, 0);
  if (matchPhoto && photo) camera.up.fromArray(photo.up);
  orbit.target.copy(target);
  camera.lookAt(target);
  alignOrbitUp(true);
  updateViewportProjection();
  orbit.update();
}

async function refreshCaptures(): Promise<void> {
  try {
    captures.value = await listSceneCaptures();
  } catch {
    captures.value = [];
  }
}

async function snapshot(): Promise<void> {
  if (!renderer || !scene || !camera || captureBusy.value) return;
  if (gizmoHelper) gizmoHelper.visible = false;
  captureBusy.value = true;
  try {
    photoProjectors?.update(camera.position);
    renderFrame(camera);
    const dataUrl = renderer.domElement.toDataURL("image/png");
    const saved = await saveSceneCapture({
      image_base64: dataUrl,
      scene_code: activeSceneCode.value,
      scene_label: activeSceneLabel.value,
      lighting: { ...lighting },
    });
    exportMessage.value = `已直存本地：${saved.rel_path}（${saved.width}×${saved.height}）`;
    await refreshCaptures();
  } catch (error) {
    exportMessage.value = `直存截图失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    captureBusy.value = false;
    syncGizmoVisibility();
  }
}

function downloadSnapshot(): void {
  if (!renderer || !scene || !camera) return;
  if (gizmoHelper) gizmoHelper.visible = false;
  try {
    photoProjectors?.update(camera.position);
    renderFrame(camera);
    const link = document.createElement("a");
    link.download = `village-${Date.now()}.png`;
    link.href = renderer.domElement.toDataURL("image/png");
    link.click();
  } finally {
    syncGizmoVisibility();
  }
}

function createMaskReplacement(original: THREE.Material, isWhite: boolean, tempMats: THREE.Material[]): THREE.Material {
  if (isWhite) {
    const mat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: original.side });
    tempMats.push(mat);
    return mat;
  }
  const std = original as THREE.MeshStandardMaterial;
  const useCutout = std.alphaTest > 0 && (std.map || std.alphaMap);
  const mat = new THREE.MeshBasicMaterial({
    color: 0x000000,
    side: original.side,
    ...(useCutout
      ? {
          map: std.map ?? null,
          alphaMap: std.alphaMap ?? null,
          alphaTest: std.alphaTest,
        }
      : {}),
  });
  tempMats.push(mat);
  return mat;
}

function captureRedrawBundle(): RedrawCaptureBundle | null {
  if (!renderer || !scene || !camera) return null;
  if (gizmoHelper) gizmoHelper.visible = false;
  let screenshot = "";
  let environment: string | null = null;
  let protectionMask: string | null = null;
  const equipmentItems = placed.value.filter((item) => item.kind === "equipment");
  try {
    photoProjectors?.update(camera.position);
    renderFrame(camera);
    screenshot = renderer.domElement.toDataURL("image/png");

    if (equipmentItems.length > 0) {
      const prevVis = equipmentItems.map((item) => item.object3d.visible);
      try {
        for (const item of equipmentItems) item.object3d.visible = false;
        wetReflection?.invalidate();
        renderFrame(camera);
        environment = renderer.domElement.toDataURL("image/png");
      } finally {
        equipmentItems.forEach((item, index) => {
          item.object3d.visible = prevVis[index] ?? true;
        });
        wetReflection?.invalidate();
      }

      const prevBg = scene.background;
      const prevFog = scene.fog;
      const prevSky = skyDome?.visible ?? false;
      const prevParticles = weatherParticles?.group.visible ?? false;
      const prevDetails = sceneDetailDressing?.group.visible ?? false;
      const prevLamps = streetLighting?.group.visible ?? false;
      const prevGrid = gridHelper?.visible ?? false;
      const prevSplat = sceneSplat?.visible ?? false;
      const prevTone = renderer.toneMapping;
      const prevExp = renderer.toneMappingExposure;
      const savedMeshes: Array<{
        mesh: THREE.Mesh;
        material: THREE.Material | THREE.Material[];
        visible: boolean;
      }> = [];
      const tempMats: THREE.Material[] = [];

      try {
        const swapGroup = (root: THREE.Object3D | null | undefined, isWhite: boolean) => {
          if (!root) return;
          root.traverse((child) => {
            const m = child as THREE.Mesh;
            if (!m.isMesh) return;
            savedMeshes.push({ mesh: m, material: m.material, visible: m.visible });
            if (!isWhite && m.material === shadowCatcherMat) {
              m.visible = false;
              return;
            }
            m.material = Array.isArray(m.material)
              ? m.material.map((entry) => createMaskReplacement(entry, isWhite, tempMats))
              : createMaskReplacement(m.material, isWhite, tempMats);
          });
        };

        swapGroup(sceneBase, false);
        swapGroup(ground, false);
        for (const item of placed.value) {
          swapGroup(item.object3d, item.kind === "equipment");
        }

        scene.background = new THREE.Color(0x000000);
        scene.fog = null;
        if (skyDome) skyDome.visible = false;
        if (weatherParticles) weatherParticles.group.visible = false;
        if (sceneDetailDressing) sceneDetailDressing.group.visible = false;
        if (streetLighting) streetLighting.group.visible = false;
        if (gridHelper) gridHelper.visible = false;
        if (sceneSplat) sceneSplat.visible = false;
        renderer.toneMapping = THREE.NoToneMapping;
        renderer.toneMappingExposure = 1;
        renderer.setRenderTarget(null);
        renderer.render(scene, camera);
        protectionMask = renderer.domElement.toDataURL("image/png");
      } finally {
        for (const entry of savedMeshes) {
          entry.mesh.material = entry.material;
          entry.mesh.visible = entry.visible;
        }
        for (const mat of tempMats) mat.dispose();
        scene.background = prevBg;
        scene.fog = prevFog;
        if (skyDome) skyDome.visible = prevSky;
        if (weatherParticles) weatherParticles.group.visible = prevParticles;
        if (sceneDetailDressing) sceneDetailDressing.group.visible = prevDetails;
        if (streetLighting) streetLighting.group.visible = prevLamps;
        if (gridHelper) gridHelper.visible = prevGrid;
        if (sceneSplat) sceneSplat.visible = prevSplat;
        renderer.toneMapping = prevTone;
        renderer.toneMappingExposure = prevExp;
      }
    }

    renderFrame(camera);
    return {
      screenshot,
      environment,
      protectionMask,
      width: renderer.domElement.width,
      height: renderer.domElement.height,
      equipmentCount: equipmentItems.length,
    };
  } finally {
    syncGizmoVisibility();
  }
}

function openRedrawStudio(): void {
  const bundle = captureRedrawBundle();
  if (!bundle) return;
  redrawCapture.value = bundle;
  redrawModalOpen.value = true;
}

async function refreshSceneMeshes(): Promise<void> {
  try {
    sceneMeshes.value = await fetchSceneMeshes();
  } catch {
    sceneMeshes.value = [];
  }
}

async function applySceneTexture(file: File): Promise<void> {
  if (!groundMaterial) return;
  const url = URL.createObjectURL(file);
  try {
    const texture = await new THREE.TextureLoader().loadAsync(url);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.wrapS = THREE.ClampToEdgeWrapping;
    texture.wrapT = THREE.ClampToEdgeWrapping;
    groundMaterial.map = texture;
    groundMaterial.color.setHex(0xffffff);
    groundMaterial.needsUpdate = true;
    sceneTextureName.value = file.name;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function handleUploadGroundTexture(file: File): void {
  resetFlatGround();
  void applySceneTexture(file);
}

function createPlaceholderMesh(asset: Asset3D, color = 0xb8a0ff): THREE.Object3D {
  const { length, width, height } = asset.dimensions;
  const geometry = new THREE.BoxGeometry(width, height, length);
  const material = new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.55 });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  const group = new THREE.Group();
  group.add(mesh);
  mesh.position.y = height / 2;
  return group;
}

function nextSpawnPose(): { x: number; y: number; z: number; yaw: number } {
  const idx = itemSeq;
  itemSeq += 1;
  const spawns = sceneBase?.userData?.spawn_points as
    | Array<{ x: number; y: number; z: number; yaw: number }>
    | undefined;
  let x = (idx % 5) * 3 - 6;
  let z = ((idx * 2) % 5) * 3 - 6;
  let yaw = 0;
  if (spawns && spawns.length > 0) {
    const sp = spawns[idx % spawns.length];
    const lap = Math.floor(idx / spawns.length);
    const jitter = lap > 0 ? lap * 2.8 : 0;
    x = sp.x + Math.cos(sp.yaw) * jitter;
    z = sp.z - Math.sin(sp.yaw) * jitter;
    yaw = sp.yaw;
  }
  const y = surfaceYAt(x, z) ?? 0;
  return { x, y, z, yaw };
}

function fitShadowCamera(): void {
  if (!sun || !scene) return;
  const bounds = new THREE.Box3();
  if (sceneBase) {
    sceneBase.updateMatrixWorld(true);
    sceneBase.traverse((child) => {
      if (child.name.startsWith("house_")) bounds.expandByObject(child);
    });
    if (bounds.isEmpty()) {
      if (sceneCamera?.calibration) bounds.copy(sceneCamera.calibration.bounds);
      else bounds.expandByObject(sceneBase);
    }
  }
  for (const item of placed.value) bounds.expandByObject(item.object3d);
  if (ground) bounds.expandByObject(ground);
  if (bounds.isEmpty()) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  const radius = Math.max(Math.hypot(size.x, size.z), size.y, 30) * .51 + 4;
  shadowRadius = radius;
  sun.target.position.copy(center);
  sun.target.updateMatrixWorld();
  const texel = (2 * radius) / sun.shadow.mapSize.x;
  sun.shadow.normalBias = THREE.MathUtils.clamp(texel * .38, .007, .055);
  sun.shadow.bias = -.28 / sun.shadow.mapSize.x;
  const shadowCam = sun.shadow.camera as THREE.OrthographicCamera;
  shadowCam.left = -radius;
  shadowCam.right = radius;
  shadowCam.top = radius;
  shadowCam.bottom = -radius;
  shadowCam.near = Math.max(1, radius * 1.1);
  shadowCam.far = radius * 4.0;
  shadowCam.updateProjectionMatrix();
  applyLighting();
}

async function loadAssetObject(asset: Asset3D): Promise<THREE.Object3D> {
  if (isProceduralEquipmentCode(asset.code)) {
    const maxAniso = Math.min(16, renderer?.capabilities.getMaxAnisotropy() || 1);
    return buildProceduralEquipmentGroup(asset.code, equipmentLivery.value, maxAniso);
  }
  if (!asset.has_model || !asset.url) return createPlaceholderMesh(asset);
  const gltf = await new GLTFLoader().loadAsync(asset.url);
  const root = gltf.scene;
  if (asset.up_axis.toLowerCase() === "z") root.rotation.x = -Math.PI / 2;
  if (asset.up_axis.toLowerCase() === "x") root.rotation.z = Math.PI / 2;
  root.updateMatrixWorld(true);
  const maxAniso = Math.min(16, renderer?.capabilities.getMaxAnisotropy() || 1);
  root.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.isMesh) {
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        tuneSceneMaterialPBR(mesh, material as THREE.MeshStandardMaterial, maxAniso, true);
      }
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
  });

  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const target = asset.dimensions;
  const group = new THREE.Group();
  group.add(root);

  const uniform = size.z > 1e-6 ? target.length / size.z : 1;
  root.scale.setScalar(uniform * (asset.default_scale || 1));

  const scaled = new THREE.Box3().setFromObject(root);
  root.position.y -= scaled.min.y;
  root.position.x -= (scaled.min.x + scaled.max.x) / 2;
  root.position.z -= (scaled.min.z + scaled.max.z) / 2;

  if (asset.yaw_offset) root.rotation.y = (asset.yaw_offset * Math.PI) / 180;
  return group;
}

async function placeAsset(
  asset: Asset3D,
  transform?: { id?: string; position?: number[]; rotation?: number[]; scale?: number[] },
  hit?: { point: THREE.Vector3; normal?: THREE.Vector3 },
): Promise<void> {
  if (!scene || !gizmo || placementBusy.value) return;
  placementBusy.value = true;
  exportMessage.value = `正在加载「${asset.label}」…`;
  try {
    const object3d = await loadAssetObject(asset);
    if (!scene || !gizmo) {
      disposeObject(object3d);
      return;
    }
    object3d.name = asset.code;
    if (transform?.position) {
      object3d.position.fromArray(transform.position);
    } else if (hit) {
      object3d.position.copy(hit.point);
      if (groundAlign.value && hit.normal) {
        const up = new THREE.Vector3(0, 1, 0);
        const quat = new THREE.Quaternion().setFromUnitVectors(up, hit.normal.clone().normalize());
        object3d.quaternion.copy(quat);
      }
    } else {
      const sp = nextSpawnPose();
      object3d.position.set(sp.x, sp.y, sp.z);
      object3d.rotation.y = sp.yaw;
    }
    if (transform?.rotation) object3d.rotation.fromArray(transform.rotation as [number, number, number]);
    if (transform?.scale) object3d.scale.fromArray(transform.scale);
    scene.add(object3d);

    const item: PlacedItem = {
      id: transform?.id || `placed_${Date.now()}_${++itemSeq}`,
      code: asset.code,
      label: asset.label,
      category: asset.category || "地面装备",
      kind: "equipment",
      object3d: markRaw(object3d),
    };
    placed.value = [...placed.value, item];
    refreshTargetRegistry(true);
    if (!transform?.id) selectItem(item.id);
    fitShadowCamera();
    exportMessage.value = `已放置「${asset.label}」· 可拖动坐标轴调整位置`;
  } catch (error) {
    exportMessage.value = `装备加载失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    placementBusy.value = false;
  }
}

function placeSceneProp(
  prop: ScenePropDef,
  transform?: { id?: string; position?: number[]; rotation?: number[]; scale?: number[] },
): void {
  if (!scene) return;
  const maxAniso = Math.min(16, renderer?.capabilities.getMaxAnisotropy() || 1);
  const object3d = buildProceduralPropGroup(prop.code, maxAniso, itemSeq + 1);
  object3d.name = prop.code;
  if (transform?.position) {
    object3d.position.fromArray(transform.position);
  } else {
    const sp = nextSpawnPose();
    object3d.position.set(sp.x, sp.y, sp.z);
    object3d.rotation.y = sp.yaw;
  }
  if (transform?.rotation) object3d.rotation.fromArray(transform.rotation as [number, number, number]);
  if (transform?.scale) object3d.scale.fromArray(transform.scale);
  scene.add(object3d);
  fitShadowCamera();
  const item: PlacedItem = {
    id: transform?.id || `prop_${Date.now()}_${itemSeq}`,
    code: prop.code,
    label: prop.label,
    category: "场景物件",
    kind: "scene_prop",
    object3d: markRaw(object3d),
  };
  placed.value = [...placed.value, item];
  refreshTargetRegistry(false);
  if (!transform?.id) selectItem(item.id);
}

function syncMapContextFromProcedural(root: THREE.Object3D): void {
  const ctx = root.userData?.tacticalMapContext as
    | {
        sizeM?: number;
        roads?: TacticalMapRoad[];
        buildings?: TacticalMapBuilding[];
        orthoCanvas?: HTMLCanvasElement | null;
      }
    | undefined;
  sceneMapRoads = Array.isArray(ctx?.roads) ? ctx.roads : [];
  sceneMapBuildings = Array.isArray(ctx?.buildings) ? ctx.buildings : [];
  tacticalOrthoExtentM.value = Number(ctx?.sizeM) || 160;
  tacticalOrthoCanvas.value = ctx?.orthoCanvas ?? null;
}

function syncMapContextFromMeshRoot(root: THREE.Object3D): void {
  sceneMapRoads = [];
  tacticalOrthoCanvas.value = null;
  const buildings: TacticalMapBuilding[] = [];
  const box = new THREE.Box3();
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  root.updateMatrixWorld(true);
  root.traverse((obj) => {
    if (buildings.length >= 300) return;
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !/^house_/i.test(mesh.name || "")) return;
    box.setFromObject(mesh);
    if (box.isEmpty()) return;
    box.getCenter(center);
    box.getSize(size);
    if (size.x < 0.8 || size.z < 0.8 || size.x > 60 || size.z > 60) return;
    buildings.push({
      x: Math.round(center.x * 100) / 100,
      z: Math.round(center.z * 100) / 100,
      hw: Math.round(size.x * 50) / 100,
      hd: Math.round(size.z * 50) / 100,
      rot: 0,
    });
  });
  sceneMapBuildings = buildings;
}

function buildLiveTacticalSnapshot(
  live: LiveReconTelemetry,
  mode: "live" | "completed_live",
): TacticalMapSnapshot {
  const discMap = new Map(live.discoveries.map((d) => [d.target_id, d]));
  const targets: TacticalMapTarget[] = targetRegistry.value.map((t) => {
    const disc = discMap.get(t.id);
    const threat = classifyTargetThreat(t.asset_code, t.category, t.label);
    return {
      id: t.id,
      callsign: t.callsign,
      asset_code: t.asset_code,
      label: t.label,
      category: t.category,
      x: t.center_xyz[0],
      z: t.center_xyz[2],
      yaw_deg: t.yaw_deg,
      geo: t.geo,
      discovered: Boolean(disc),
      locked: live.lockedCallsign === t.callsign,
      first_detected_sec: disc?.first_detected_sec ?? null,
      min_slant_range_m: disc?.min_slant_range_m ?? null,
      max_confidence: disc?.max_confidence ?? null,
      threatKind: threat.threatKind,
      threatRadiusM: threat.threatRadiusM,
    };
  });
  return {
    title: mode === "live" ? "实时侦察态势图" : "演练态势复盘图",
    sceneLabel: activeSceneLabel.value,
    strategy: reconConfig.strategy,
    mode,
    timestampIso: new Date().toISOString(),
    durationSec: live.timeSec,
    totalDistanceM: live.totalDistanceM,
    minClearanceM: live.minClearanceM,
    roads: sceneMapRoads,
    buildings: sceneMapBuildings,
    plannedPath: live.plannedPath,
    flownPath: live.flownPath,
    uavPose: mode === "live" ? live.uavPose : null,
    targets,
  };
}

function buildReportTacticalSnapshot(
  report: ReconMissionReport,
  rigFrames?: ReconCameraRigFrame[],
): TacticalMapSnapshot {
  const discMap = new Map(report.discoveries.map((d) => [d.target_id, d]));
  const targets: TacticalMapTarget[] = report.target_registry.map((t) => {
    const disc = discMap.get(t.id);
    const threat = classifyTargetThreat(t.asset_code, t.category, t.label);
    return {
      id: t.id,
      callsign: t.callsign,
      asset_code: t.asset_code,
      label: t.label,
      category: t.category,
      x: t.center_xyz[0],
      z: t.center_xyz[2],
      yaw_deg: t.yaw_deg,
      geo: t.geo,
      discovered: Boolean(disc),
      locked: false,
      first_detected_sec: disc?.first_detected_sec ?? null,
      min_slant_range_m: disc?.min_slant_range_m ?? null,
      max_confidence: disc?.max_confidence ?? null,
      threatKind: threat.threatKind,
      threatRadiusM: threat.threatRadiusM,
    };
  });
  const flownPath: TacticalMapFlightPoint[] = [];
  if (Array.isArray(rigFrames) && rigFrames.length) {
    const stride = Math.max(1, Math.floor(rigFrames.length / 180));
    for (let i = 0; i < rigFrames.length; i += stride) {
      const f = rigFrames[i];
      flownPath.push({
        x: f.eye_three[0],
        z: f.eye_three[2],
        y: f.eye_three[1],
        locked: Boolean(f.locked_target_id),
      });
    }
  }
  return {
    title: "侦察成片态势报告",
    sceneLabel: report.scene_label || activeSceneLabel.value,
    strategy: report.strategy,
    mode: "report",
    timestampIso: report.created_at,
    durationSec: report.duration_sec,
    totalDistanceM: report.total_distance_m,
    minClearanceM: report.min_clearance_m,
    roads: sceneMapRoads,
    buildings: sceneMapBuildings,
    plannedPath: [],
    flownPath,
    uavPose: null,
    targets,
  };
}

function loadReportTacticalSnapshot(report: ReconMissionReport): void {
  lastTacticalSnapshot.value = buildReportTacticalSnapshot(report);
  if (!report.rig_url) return;
  void fetch(report.rig_url)
    .then((r) => (r.ok ? r.json() : null))
    .then((payload) => {
      if (reconReport.value?.mission_id === report.mission_id && Array.isArray(payload?.frames)) {
        lastTacticalSnapshot.value = buildReportTacticalSnapshot(report, payload.frames as ReconCameraRigFrame[]);
      }
    })
    .catch(() => {});
}

const activeTacticalSnapshot = computed<TacticalMapSnapshot | null>(() => {
  if (liveReconState.value?.active) {
    return buildLiveTacticalSnapshot(liveReconState.value, liveReconState.value.finished ? "completed_live" : "live");
  }
  return lastTacticalSnapshot.value;
});

function selectItem(id: string): void {
  selectedId.value = id;
  inspectorTab.value = "transform";
  syncGizmoVisibility();
}

function focusReconTarget(id: string): void {
  selectedId.value = id;
  reconConfig.focusTargetId = id;
  if (!camera || !orbit) return;
  const item = placed.value.find((entry) => entry.id === id);
  if (!item) return;
  const bounds = new THREE.Box3().setFromObject(item.object3d);
  const target = bounds.getCenter(new THREE.Vector3());
  stopCameraMotion();
  orbit.target.copy(target);
  camera.position.copy(target).add(new THREE.Vector3(14, 12, 18));
  camera.lookAt(target);
  updateViewportProjection();
  orbit.update();
}

function toggleClickPlace(asset: Asset3D): void {
  pendingPlaceCode.value = asset.code;
  clickPlaceMode.value = true;
  exportMessage.value = `点击放置：在场景表面放下「${asset.label}」`;
}

function surfaceAt(clientX: number, clientY: number): { point: THREE.Vector3; normal: THREE.Vector3 } | null {
  if (!renderer || !camera) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((clientX - rect.left) / rect.width) * 2 - 1,
    -((clientY - rect.top) / rect.height) * 2 + 1,
  );
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc, camera);
  const targets: THREE.Object3D[] = [];
  if (sceneBase) targets.push(sceneBase);
  if (ground) targets.push(ground);
  for (const hit of ray.intersectObjects(targets, true)) {
    const normal = hit.face?.normal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(hit.object.matrixWorld)).normalize();
    if (normal && normal.y > 0.45) return { point: hit.point.clone(), normal };
  }
  return null;
}

function onAssetDrag(event: DragEvent, asset: Asset3D): void {
  event.dataTransfer?.setData("application/x-scene-asset", asset.code);
  if (event.dataTransfer) event.dataTransfer.effectAllowed = "copy";
  pendingPlaceCode.value = asset.code;
}

function onAssetDrop(event: DragEvent): void {
  event.preventDefault();
  dropActive.value = false;
  clickPlaceMode.value = false;
  const code = event.dataTransfer?.getData("application/x-scene-asset");
  const asset = assets.value.find((entry) => entry.code === code);
  const hit = surfaceAt(event.clientX, event.clientY);
  if (asset && hit) void placeAsset(asset, undefined, hit);
  else exportMessage.value = "请把装备拖到道路、院落或屋顶表面。";
}

function onCanvasPointerDown(event: PointerEvent): void {
  autoOrbit.value = false;
  pointerStart.set(event.clientX, event.clientY);
}

function onCanvasPointerUp(event: PointerEvent): void {
  if (!renderer || !camera || event.button !== 0 || gizmo?.dragging) return;
  if (pointerStart.distanceTo(new THREE.Vector2(event.clientX, event.clientY)) > 4) return;
  if (clickPlaceMode.value) {
    const asset = assets.value.find((item) => item.code === pendingPlaceCode.value);
    const hit = surfaceAt(event.clientX, event.clientY);
    if (asset && hit) {
      void placeAsset(asset, undefined, hit);
      clickPlaceMode.value = false;
    } else exportMessage.value = "请点击道路、院落或屋顶表面。";
    return;
  }
  if (gizmo?.axis) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ray = new THREE.Raycaster();
  ray.setFromCamera(
    new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1),
    camera,
  );
  const hit = ray.intersectObjects(placed.value.map((item) => item.object3d), true)[0];
  if (hit) {
    const item = placed.value.find((entry) => {
      let node: THREE.Object3D | null = hit.object;
      while (node) {
        if (node === entry.object3d) return true;
        node = node.parent;
      }
      return false;
    });
    if (item) selectItem(item.id);
  } else {
    deselectItem();
  }
}

function syncInspector(): void {
  const obj = selectedPlaced.value?.object3d;
  if (!obj) return;
  Object.assign(inspector, {
    x: +obj.position.x.toFixed(2),
    y: +obj.position.y.toFixed(2),
    z: +obj.position.z.toFixed(2),
    yaw: +THREE.MathUtils.radToDeg(obj.rotation.y).toFixed(1),
    scale: +obj.scale.x.toFixed(2),
  });
  refreshTargetRegistry(false);
}

function updateTransformField(field: "x" | "y" | "z" | "yaw" | "scale", value: number): void {
  inspector[field] = value;
  const obj = selectedPlaced.value?.object3d;
  if (!obj || Object.values(inspector).some((v) => !Number.isFinite(v))) return;
  obj.position.set(inspector.x, inspector.y, inspector.z);
  obj.rotation.y = THREE.MathUtils.degToRad(inspector.yaw);
  obj.scale.setScalar(Math.max(0.05, inspector.scale));
  fitShadowCamera();
  refreshTargetRegistry(true);
}

function snapSelected(): void {
  const obj = selectedPlaced.value?.object3d;
  if (!obj) return;
  const ray = new THREE.Raycaster(new THREE.Vector3(obj.position.x, 500, obj.position.z), new THREE.Vector3(0, -1, 0));
  const hits = ray.intersectObjects([sceneBase, ground].filter(Boolean) as THREE.Object3D[], true);
  const hit = hits.find((h) => (h.face?.normal.clone().transformDirection(h.object.matrixWorld).y || 0) > 0.45);
  if (hit) obj.position.y = hit.point.y;
  invalidateLightingCache();
  syncInspector();
  refreshTargetRegistry(true);
}

function removeSelected(): void {
  const item = selectedPlaced.value;
  if (!item || !scene || !gizmo) return;
  gizmo.detach();
  scene.remove(item.object3d);
  disposeObject(item.object3d);
  placed.value = placed.value.filter((entry) => entry.id !== item.id);
  selectedId.value = "";
  fitShadowCamera();
  refreshTargetRegistry(true);
}

function setTransformMode(mode: TransformMode): void {
  transformMode.value = mode;
  gizmo?.setMode(mode);
}

function projectBBox(
  object3d: THREE.Object3D,
  cam: THREE.Camera,
  width: number,
  height: number,
): Pick<SceneObjectBBox, "xmin" | "ymin" | "xmax" | "ymax"> {
  const box = new THREE.Box3().setFromObject(object3d);
  const corners = [
    new THREE.Vector3(box.min.x, box.min.y, box.min.z),
    new THREE.Vector3(box.min.x, box.min.y, box.max.z),
    new THREE.Vector3(box.min.x, box.max.y, box.min.z),
    new THREE.Vector3(box.min.x, box.max.y, box.max.z),
    new THREE.Vector3(box.max.x, box.min.y, box.min.z),
    new THREE.Vector3(box.max.x, box.min.y, box.max.z),
    new THREE.Vector3(box.max.x, box.max.y, box.min.z),
    new THREE.Vector3(box.max.x, box.max.y, box.max.z),
  ];
  let xmin = Number.POSITIVE_INFINITY;
  let ymin = Number.POSITIVE_INFINITY;
  let xmax = Number.NEGATIVE_INFINITY;
  let ymax = Number.NEGATIVE_INFINITY;
  for (const corner of corners) {
    const projected = corner.clone().project(cam);
    const px = (projected.x * 0.5 + 0.5) * width;
    const py = (-projected.y * 0.5 + 0.5) * height;
    xmin = Math.min(xmin, px);
    xmax = Math.max(xmax, px);
    ymin = Math.min(ymin, py);
    ymax = Math.max(ymax, py);
  }
  const clamp = (value: number, max: number) => Math.min(max, Math.max(0, value));
  return {
    xmin: clamp(xmin, width),
    ymin: clamp(ymin, height),
    xmax: clamp(xmax, width),
    ymax: clamp(ymax, height),
  };
}

function createIdShaderMaterial(
  original: THREE.Material,
  rgb: [number, number, number],
  tempMats: THREE.Material[],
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
          vec4 samplePx = texture2D(uCutoutMap, vUv);
          float alpha = uUseAlphaOnly == 1 ? samplePx.r : samplePx.a;
          if (alpha < uAlphaTest) discard;
        }
        gl_FragColor = vec4(uIdColor, 1.0);
      }
    `,
  });
  tempMats.push(mat);
  return mat;
}

function measureFrameOcclusion(
  rendererRef: THREE.WebGLRenderer,
  sceneRef: THREE.Scene,
  cam: THREE.PerspectiveCamera,
  size: number,
  items: PlacedItem[],
  idTarget: THREE.WebGLRenderTarget,
  pixelBuf: Uint8Array,
): { objects: SceneObjectBBox[]; filteredOccludedCount: number } {
  const prevTarget = rendererRef.getRenderTarget();
  const prevBg = sceneRef.background;
  const prevFog = sceneRef.fog;
  const prevSky = skyDome?.visible ?? false;
  const prevGrid = gridHelper?.visible ?? false;
  const prevSplat = sceneSplat?.visible ?? false;
  const prevTone = rendererRef.toneMapping;
  const prevExp = rendererRef.toneMappingExposure;
  const prevClearColor = rendererRef.getClearColor(new THREE.Color());
  const prevClearAlpha = rendererRef.getClearAlpha();

  const savedMeshes: Array<{
    mesh: THREE.Mesh;
    material: THREE.Material | THREE.Material[];
    visible: boolean;
  }> = [];
  const excludedObjects: Array<{ obj: THREE.Object3D; visible: boolean }> = [];
  for (const child of sceneRef.children) {
    if (child.userData.excludeFromOcclusion === true) {
      excludedObjects.push({ obj: child, visible: child.visible });
      child.visible = false;
    }
  }
  const tempMats: THREE.Material[] = [];
  const fallbackBoxes = items.map((item) => projectBBox(item.object3d, cam, size, size));

  try {
    const swapGroup = (root: THREE.Object3D | null | undefined, rgb: [number, number, number]) => {
      if (!root) return;
      root.traverse((child) => {
        const m = child as THREE.Mesh;
        if (!m.isMesh) return;
        savedMeshes.push({ mesh: m, material: m.material, visible: m.visible });
        if (m.material === shadowCatcherMat) {
          m.visible = false;
          return;
        }
        m.material = Array.isArray(m.material)
          ? m.material.map((entry) => createIdShaderMaterial(entry, rgb, tempMats))
          : createIdShaderMaterial(m.material, rgb, tempMats);
      });
    };

    swapGroup(sceneBase, [0, 0, 0]);
    swapGroup(ground, [0, 0, 0]);
    items.forEach((item, idx) => {
      swapGroup(item.object3d, encodeInstanceIdRgb(idx + 1));
    });

    sceneRef.background = null;
    sceneRef.fog = null;
    if (skyDome) skyDome.visible = false;
    if (gridHelper) gridHelper.visible = false;
    if (sceneSplat) sceneSplat.visible = false;
    rendererRef.toneMapping = THREE.NoToneMapping;
    rendererRef.toneMappingExposure = 1;
    rendererRef.setRenderTarget(idTarget);
    rendererRef.setClearColor(0x000000, 1);

    // Pass A: all scene occluders (black) + all placed objects (unique Instance ID RGB)
    rendererRef.clear(true, true, true);
    rendererRef.render(sceneRef, cam);
    rendererRef.readRenderTargetPixels(idTarget, 0, 0, size, size, pixelBuf);
    const occludedStats = scanInstanceIdBuffer(pixelBuf, size, size, items.length, true);

    // Pass B: unoccluded mask per object (hide background + other objects so occlusion_ratio is exact)
    const prevBaseVis = sceneBase?.visible ?? false;
    const prevGroundVis = ground?.visible ?? false;
    const prevItemVis = items.map((item) => item.object3d.visible);
    if (sceneBase) sceneBase.visible = false;
    if (ground) ground.visible = false;
    const unoccludedStats: InstancePixelStats[] = [];

    try {
      for (let idx = 0; idx < items.length; idx += 1) {
        items.forEach((entry, j) => {
          entry.object3d.visible = j === idx && (prevItemVis[j] ?? true);
        });
        rendererRef.clear(true, true, true);
        rendererRef.render(sceneRef, cam);
        rendererRef.readRenderTargetPixels(idTarget, 0, 0, size, size, pixelBuf);
        const single = scanInstanceIdBuffer(pixelBuf, size, size, items.length, true);
        unoccludedStats.push(single[idx]);
      }
    } finally {
      if (sceneBase) sceneBase.visible = prevBaseVis;
      if (ground) ground.visible = prevGroundVis;
      items.forEach((entry, j) => {
        entry.object3d.visible = prevItemVis[j] ?? true;
      });
    }

    return buildOcclusionAnnotations({
      items: items.map((item, idx) => ({ name: item.code, fallbackBBox: fallbackBoxes[idx] })),
      occludedStats,
      unoccludedStats,
      width: size,
      height: size,
      maxOcclusionRatio: maxOcclusionRatio.value,
      minVisiblePixels: 16,
    });
  } finally {
    for (const entry of savedMeshes) {
      entry.mesh.material = entry.material;
      entry.mesh.visible = entry.visible;
    }
    for (const entry of excludedObjects) entry.obj.visible = entry.visible;
    for (const mat of tempMats) mat.dispose();
    sceneRef.background = prevBg;
    sceneRef.fog = prevFog;
    if (skyDome) skyDome.visible = prevSky;
    if (gridHelper) gridHelper.visible = prevGrid;
    if (sceneSplat) sceneSplat.visible = prevSplat;
    rendererRef.toneMapping = prevTone;
    rendererRef.toneMappingExposure = prevExp;
    rendererRef.setClearColor(prevClearColor, prevClearAlpha);
    rendererRef.setRenderTarget(prevTarget);
  }
}

async function runExport(): Promise<void> {
  const rendererRef = renderer;
  const sceneRef = scene;
  const cam = camera;
  if (!rendererRef || !sceneRef || !cam || exporting.value) return;
  stopLiveRecon();
  if (!placed.value.length) {
    exportMessage.value = "先放置至少一个装备再导出。";
    return;
  }
  exporting.value = true;
  exportMessage.value = "正在渲染多角度视图并分析可见性遮挡…";
  const size = exportResolution.value;
  const previousSize = rendererRef.getSize(new THREE.Vector2());
  const previousRatio = rendererRef.getPixelRatio();
  const previousPosition = cam.position.clone();
  const previousQuaternion = cam.quaternion.clone();
  const previousAspect = cam.aspect;
  const idTarget = new THREE.WebGLRenderTarget(size, size, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: true,
    samples: 0,
  });
  const pixelBuf = new Uint8Array(size * size * 4);
  try {
    rendererRef.setPixelRatio(1);
    rendererRef.setSize(size, size, false);
    if (composer) {
      composer.setPixelRatio(1);
      composer.setSize(size, size);
    }
    cam.aspect = 1;
    cam.updateProjectionMatrix();
    if (gizmoHelper) gizmoHelper.visible = false;

    const frames: SceneFrame[] = [];
    const count = exportViewCount.value;
    let skippedFrames = 0;
    const focus = new THREE.Box3();
    for (const item of placed.value) focus.expandByObject(item.object3d);
    const center = focus.getCenter(new THREE.Vector3());
    const radius = Math.max(28, focus.getSize(new THREE.Vector3()).length() * 1.2);
    const height = center.y + radius * 0.65;

    for (let index = 0; index < count; index += 1) {
      const azimuth = (index / count) * Math.PI * 2;
      cam.position.set(center.x + radius * Math.cos(azimuth), height, center.z + radius * Math.sin(azimuth));
      cam.lookAt(center);
      cam.updateMatrixWorld();
      photoProjectors?.update(cam.position);
      renderFrame(cam);

      const dataUrl = rendererRef.domElement.toDataURL("image/png");
      const image_base64 = dataUrl.slice(dataUrl.indexOf(",") + 1);
      const { objects, filteredOccludedCount } = measureFrameOcclusion(
        rendererRef,
        sceneRef,
        cam,
        size,
        placed.value,
        idTarget,
        pixelBuf,
      );
      if (skipOccludedFrames.value && objects.length === 0) {
        skippedFrames += 1;
        continue;
      }
      frames.push({
        image_base64,
        width: size,
        height: size,
        objects,
        filtered_occluded_count: filteredOccludedCount,
        filename: `view_${String(frames.length + 1).padStart(2, "0")}`,
        folder: "scene_export",
      });
    }

    if (!frames.length) {
      exportMessage.value = "所有视角装备均超出遮挡阈值，请调高最大遮挡阈值或调整装备摆放位置。";
      return;
    }

    exportMessage.value = "正在提交双格式标注导出任务…";
    const result = await exportSceneFrames(frames, {
      annotation_mode: "instance_mask_occlusion_aware",
      max_occlusion_threshold: maxOcclusionRatio.value,
      skipped_frames: skippedFrames,
    });
    exportMessage.value = `已导出 ${frames.length} 帧 · 有效目标 ${result.total_objects ?? 0} 个 · 过滤遮挡 ${result.filtered_occluded_objects ?? 0} 个 · 跳过空帧 ${skippedFrames} 帧`;
    emit("exported", result.task_id);
  } catch (error) {
    exportMessage.value = `导出失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    idTarget.dispose();
    syncGizmoVisibility();
    rendererRef.setPixelRatio(previousRatio);
    rendererRef.setSize(previousSize.x, previousSize.y, false);
    if (composer) {
      composer.setPixelRatio(previousRatio);
      composer.setSize(previousSize.x, previousSize.y);
    }
    cam.position.copy(previousPosition);
    cam.quaternion.copy(previousQuaternion);
    cam.aspect = previousAspect;
    updateViewportProjection();
    exporting.value = false;
  }
}

function initThree(): void {
  if (renderer || !canvasHost.value) return;

  const width = canvasHost.value.clientWidth || 640;
  const height = canvasHost.value.clientHeight || 480;

  scene = markRaw(new THREE.Scene());
  scene.background = new THREE.Color(0xd8cbb4);
  scene.fog = new THREE.Fog(0xd8cbb4, 260, 860);

  camera = markRaw(new THREE.PerspectiveCamera(45, width / height, 0.1, 2400));
  camera.position.set(18, 14, 18);
  camera.lookAt(0, 1, 0);

  renderer = markRaw(new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }));
  renderer.localClippingEnabled = true;
  const pixelRatio = Math.min(window.devicePixelRatio, 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(width, height, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 0.94;
  canvasHost.value.innerHTML = "";
  canvasHost.value.appendChild(renderer.domElement);
  renderer.domElement.addEventListener("pointerdown", onCanvasPointerDown);
  renderer.domElement.addEventListener("pointerup", onCanvasPointerUp);

  weatherClock.value = 0;
  weatherNoise = createWeatherNoise();
  weatherSky = createWeatherSky(weatherNoise, weatherClock);
  skyDome = weatherSky.dome;
  weatherField = createWeatherField();
  wetReflection = createWetReflection();
  weatherSurfaces = createWeatherSurfaces(weatherNoise, weatherClock, weatherField, wetReflection);
  scene.add(skyDome);

  pmremGenerator = markRaw(new THREE.PMREMGenerator(renderer));

  // Note: SparkRenderer is instantiated lazily only when route === '3dgs' so default Blender PBR triggers zero WASM.
  shadowCatcherMat = markRaw(
    new THREE.ShadowMaterial({
      opacity: 0.48,
      depthWrite: false,
      fog: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }),
  );

  ambientLight = markRaw(new THREE.AmbientLight(0xffffff, lighting.ambient));
  scene.add(ambientLight);

  hemisphere = markRaw(new THREE.HemisphereLight(0x90b9eb, 0x32291f, 0.08));
  scene.add(hemisphere);

  sun = markRaw(new THREE.DirectionalLight(0xffffff, lighting.intensity));
  sun.castShadow = true;
  const mapSize = Math.min(4096, renderer.capabilities.maxTextureSize);
  sun.shadow.mapSize.set(mapSize, mapSize);
  // Static shadows do not depend on the camera. Avoid rebuilding the same
  // large depth map for each post-processing and wet-road reflection pass.
  sun.shadow.autoUpdate = false;
  sun.shadow.needsUpdate = true;
  sun.shadow.bias = -0.00012;
  sun.shadow.normalBias = 0.012;
  sun.shadow.radius = 1.25;
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 120;
  const shadowSize = 35;
  const shadowCam = sun.shadow.camera as THREE.OrthographicCamera;
  shadowCam.left = -shadowSize;
  shadowCam.right = shadowSize;
  shadowCam.top = shadowSize;
  shadowCam.bottom = -shadowSize;
  scene.add(sun);
  scene.add(sun.target);

  composerTarget = markRaw(
    new THREE.WebGLRenderTarget(Math.max(1, Math.round(width * pixelRatio)), Math.max(1, Math.round(height * pixelRatio)), {
      samples: 4,
      type: THREE.HalfFloatType,
    }),
  );
  composer = markRaw(new EffectComposer(renderer, composerTarget));
  composer.setPixelRatio(pixelRatio);
  renderPass = markRaw(new RenderPass(scene, camera));
  const origSceneRender = renderPass.render.bind(renderPass);
  renderPass.render = (r, wb, rb, dt, mask) => {
    origSceneRender(r, wb, rb, dt, mask);
    lastSceneDrawCalls = r.info.render.calls;
    lastSceneTriangles = r.info.render.triangles;
  };
  composer.addPass(renderPass);
  gtaoPass = markRaw(new SceneGTAOPass(scene, camera, width, height));
  gtaoPass.output = GTAOPass.OUTPUT.Default;
  gtaoPass.updateGtaoMaterial({ radius: 1.7, distanceExponent: 1.25, thickness: 1.25, scale: 1.1, samples: 12 });
  gtaoPass.updatePdMaterial({ lumaPhi: 10, depthPhi: 2.5, normalPhi: 3.5, radius: 6, samples: 12 });
  composer.addPass(gtaoPass);
  bloomPass = markRaw(new UnrealBloomPass(new THREE.Vector2(width, height), 0, 0.45, 0.82));
  bloomPass.enabled = false;
  composer.addPass(bloomPass);
  outputPass = markRaw(new OutputPass());
  composer.addPass(outputPass);
  photoGradePass = markRaw(new ShaderPass(PHOTO_GRADE_SHADER));
  composer.addPass(photoGradePass);
  composer.setSize(width, height);

  weatherParticles = createWeatherParticleSystem(weatherField, weatherClock);
  scene.add(weatherParticles.group);
  streetLighting = createStreetLighting();
  scene.add(streetLighting.group);

  buildGround();
  applyLighting();

  orbit = markRaw(new OrbitControls(camera, renderer.domElement));
  orbit.enableDamping = true;
  orbit.maxPolarAngle = Math.PI * 0.49;
  orbit.minDistance = 5;
  orbit.maxDistance = 650;
  orbit.autoRotateSpeed = 0.6;
  orbit.addEventListener("change", () => {
    alignOrbitUp();
    if (camera && Math.abs(camera.near - aerialNearPlane()) > .01) updateViewportProjection();
  });
  orbit.target.set(0, 1, 0);

  gizmo = markRaw(new TransformControls(camera, renderer.domElement));
  gizmo.setMode(transformMode.value);
  gizmo.addEventListener("dragging-changed", (event) => {
    if (orbit) orbit.enabled = !(event as { value: boolean }).value;
    if (!(event as { value: boolean }).value) {
      if (groundAlign.value && transformMode.value === "translate") snapSelected();
      fitShadowCamera();
      refreshTargetRegistry(true);
    }
  });
  gizmo.addEventListener("objectChange", syncInspector);
  gizmo.setSize(0.85);
  gizmoHelper = markRaw(gizmo.getHelper());
  scene.add(gizmoHelper);
  syncGizmoVisibility();

  const grid = new THREE.GridHelper(60, 30, 0x3a4438, 0x232823);
  gridHelper = markRaw(grid);
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.35;
  scene.add(grid);

  resizeObserver = new ResizeObserver(() => {
    if (!renderer || !camera || !canvasHost.value || exporting.value || reconRunning.value) return;
    const nextWidth = canvasHost.value.clientWidth || 640;
    const nextHeight = canvasHost.value.clientHeight || 480;
    camera.aspect = nextWidth / nextHeight;
    updateViewportProjection();
    renderer.setSize(nextWidth, nextHeight, false);
    composer?.setSize(nextWidth, nextHeight);
  });
  resizeObserver.observe(canvasHost.value);

  lastTickTime = performance.now();
  fpsLastSample = lastTickTime;
  fpsFrames = 0;
  const tick = () => {
    animationHandle = requestAnimationFrame(tick);
    const now = performance.now();
    const elapsed = THREE.MathUtils.clamp((now - lastTickTime) / 1000, 0, .25);
    const dt = Math.min(.05, elapsed);
    lastTickTime = now;
    fpsFrames += 1;
    if (orbit) {
      orbit.autoRotate = autoOrbit.value;
      if (!exporting.value && !reconRunning.value) orbit.update(dt);
    }
    if (!exporting.value && !reconRunning.value && scene && camera) {
      weatherClock.value += elapsed;
      if (liveReconSession && renderer) {
        const cssW = canvasHost.value?.clientWidth || renderer.domElement.clientWidth || 640;
        const cssH = canvasHost.value?.clientHeight || renderer.domElement.clientHeight || 480;
        const pipW = Math.min(320, Math.max(192, Math.round(cssW * 0.28)));
        const pipH = Math.round((pipW * 9) / 16);
        const step = liveReconSession.step(dt, cssW, cssH, pipW, pipH);
        liveReconState.value = step.telemetry;

        photoProjectors?.update(step.activeCam.position);
        stepSceneDetailDressing(dt);
        renderFrame(step.activeCam);

        const marginX = 14;
        const marginBottom = 42;
        const pipX = Math.max(0, cssW - pipW - marginX);
        if (step.showPip && step.hudData) {
          renderer.setRenderTarget(null);
          liveReconSession.setHelperVisible(false);
          const prevAutoClear = renderer.autoClear;
          renderer.autoClear = false;
          renderer.setScissorTest(true);
          renderer.setViewport(pipX, marginBottom, pipW, pipH);
          renderer.setScissor(pipX, marginBottom, pipW, pipH);
          renderer.clearDepth();
          renderer.render(scene, step.podCam);
          renderer.setScissorTest(false);
          renderer.setViewport(0, 0, cssW, cssH);
          renderer.autoClear = prevAutoClear;
          liveReconSession.setHelperVisible(true);
        }

        const hudEl = liveHudCanvas.value;
        if (hudEl) {
          if (hudEl.width !== cssW) hudEl.width = cssW;
          if (hudEl.height !== cssH) hudEl.height = cssH;
          const ctx = hudEl.getContext("2d");
          if (ctx) {
            ctx.clearRect(0, 0, cssW, cssH);
            if (step.telemetry.viewMode === "fpv_pod" && step.hudData) {
              drawMilitaryPodHud(ctx, cssW, cssH, step.hudData);
            } else if (step.showPip && step.hudData) {
              const topY = cssH - marginBottom - pipH;
              ctx.save();
              ctx.beginPath();
              ctx.rect(pipX, topY, pipW, pipH);
              ctx.clip();
              ctx.translate(pipX, topY);
              drawMilitaryPodHud(ctx, pipW, pipH, step.hudData);
              ctx.restore();

              ctx.save();
              ctx.strokeStyle = step.telemetry.lockedCallsign ? "#c9ff57" : "#4deeea";
              ctx.lineWidth = 1.5;
              ctx.strokeRect(pipX + 0.75, topY + 0.75, pipW - 1.5, pipH - 1.5);
              ctx.restore();
            }
          }
        }
      } else {
        photoProjectors?.update(camera.position);
        stepSceneDetailDressing(dt);
        renderFrame(camera);
      }

      if (renderer && now - fpsLastSample >= 500) {
        viewportTelemetry.fps = Math.round((fpsFrames * 1000) / (now - fpsLastSample));
        const usingComposer = Boolean(composer) && usePostProcessing() && liveReconState.value?.viewMode !== "pip_split";
        viewportTelemetry.drawCalls = usingComposer ? lastSceneDrawCalls : renderer.info.render.calls;
        viewportTelemetry.triangles = usingComposer ? lastSceneTriangles : renderer.info.render.triangles;
        fpsFrames = 0;
        fpsLastSample = now;
      }
    }
  };
  tick();
}

function teardownThree(): void {
  reconCancelRequested.value = true;
  stopLiveRecon();
  thumbAbort?.abort();
  thumbAbort = null;
  turntableAsset.value = null;
  if (reconSyncTimer) {
    clearTimeout(reconSyncTimer);
    reconSyncTimer = null;
  }
  sceneLoadSeq += 1;
  splatLoadSeq += 1;
  clearSceneSplat();
  photoProjectors?.dispose();
  photoProjectors = null;
  cancelAnimationFrame(animationHandle);
  resizeObserver?.disconnect();
  resizeObserver = null;
  gizmo?.detach();
  gizmo?.dispose();
  orbit?.dispose();
  if (gizmoHelper && scene) scene.remove(gizmoHelper);
  gizmoHelper = null;
  if (streetLighting && scene) scene.remove(streetLighting.group);
  streetLighting?.dispose();
  streetLighting = null;
  if (weatherParticles && scene) scene.remove(weatherParticles.group);
  if (skyDome && scene) scene.remove(skyDome);
  clearSceneDetailDressing();
  sun?.shadow.dispose();
  if (sparkRenderer && scene) scene.remove(sparkRenderer);
  sparkRenderer?.dispose?.();
  sparkRenderer = null;
  if (scene) {
    for (const item of placed.value) {
      scene.remove(item.object3d);
      disposeObject(item.object3d);
    }
    disposeObject(scene);
  }
  shadowCatcherMat?.dispose();
  shadowCatcherMat = null;
  weatherSky?.dispose();
  weatherSky = null;
  skyDome = null;
  weatherField?.dispose();
  weatherField = null;
  weatherNoise?.dispose();
  weatherNoise = null;
  weatherSurfaces = null;
  wetReflection?.dispose();
  wetReflection = null;
  pmremGenerator?.dispose();
  pmremGenerator = null;
  gtaoPass?.dispose();
  gtaoPass = null;
  bloomPass?.dispose();
  bloomPass = null;
  renderPass?.dispose();
  renderPass = null;
  outputPass?.dispose();
  outputPass = null;
  photoGradePass?.dispose();
  photoGradePass = null;
  weatherParticles?.dispose();
  weatherParticles = null;
  composer?.dispose();
  composer = null;
  composerTarget?.dispose();
  composerTarget = null;
  if (scene) scene.environment = null;
  ground = null;
  sceneBase = null;
  gridHelper = null;
  hemisphere = null;
  sceneReady.value = false;
  autoOrbit.value = false;
  groundMaterial = null;
  placed.value = [];
  selectedId.value = "";
  targetRegistry.value = [];
  gizmo = null;
  orbit = null;
  sun = null;
  ambientLight = null;
  scene = null;
  camera = null;
  if (renderer) {
    renderer.dispose();
    renderer.domElement.remove();
    renderer = null;
  }
}

function captureObjects(): SceneObjectState[] {
  return placed.value.map((item, index) => ({
    id: item.id,
    asset_code: item.code,
    label: item.label,
    kind: item.kind,
    position: item.object3d.position.toArray(),
    rotation: [item.object3d.rotation.x, item.object3d.rotation.y, item.object3d.rotation.z],
    scale: item.object3d.scale.toArray(),
    sort_order: index,
  }));
}

function clearPlaced(): void {
  if (gizmo) gizmo.detach();
  if (placed.value.length) invalidateLightingCache();
  for (const item of placed.value) {
    scene?.remove(item.object3d);
    disposeObject(item.object3d);
  }
  placed.value = [];
  selectedId.value = "";
  refreshTargetRegistry(true);
}

let reconSyncTimer: ReturnType<typeof setTimeout> | null = null;

function refreshTargetRegistry(syncBackend = true): void {
  const raw = placed.value
    .filter((item) => item.kind === "equipment")
    .map((item) => {
      item.object3d.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(item.object3d);
      return {
        id: item.id,
        asset_code: item.code,
        label: item.label,
        category: item.category || "地面装备",
        kind: item.kind,
        world_min: [box.min.x, box.min.y, box.min.z] as [number, number, number],
        world_max: [box.max.x, box.max.y, box.max.z] as [number, number, number],
        yaw_deg: THREE.MathUtils.radToDeg(item.object3d.rotation.y),
      };
    });
  targetRegistry.value = buildTargetRegistryEntries(raw);
  if (reconConfig.focusTargetId && !targetRegistry.value.some((t) => t.id === reconConfig.focusTargetId)) {
    reconConfig.focusTargetId = null;
  }
  if (!syncBackend) return;
  if (reconSyncTimer) clearTimeout(reconSyncTimer);
  reconSyncTimer = setTimeout(() => {
    void syncReconTargets({
      scene_code: activeSceneCode.value,
      scene_label: activeSceneLabel.value,
      target_registry: targetRegistry.value,
    }).catch(() => {});
  }, 180);
}

function patchReconConfig(patch: Partial<ReconMissionConfig>): void {
  Object.assign(reconConfig, normalizeReconConfig({ ...reconConfig, ...patch }));
}

async function refreshReconMissions(): Promise<void> {
  try {
    reconMissions.value = await listReconMissions();
    if (!reconReport.value && reconMissions.value.length) {
      reconReport.value = reconMissions.value[0];
      if (!lastTacticalSnapshot.value && !liveReconState.value?.active) {
        loadReportTacticalSnapshot(reconMissions.value[0]);
      }
    } else if (reconReport.value) {
      const updated = reconMissions.value.find((m) => m.mission_id === reconReport.value?.mission_id);
      if (updated) {
        reconReport.value = updated;
      }
    }
  } catch {
    reconMissions.value = [];
  }
}

function selectReconMission(missionId: string): void {
  const found = reconMissions.value.find((m) => m.mission_id === missionId);
  if (!found) return;
  reconReport.value = found;
  loadReportTacticalSnapshot(found);
}

async function quickDeployReconTargets(): Promise<void> {
  if (reconDeployBusy.value || !scene) return;
  const pickAsset = (codes: string[]) =>
    codes.map((c) => assets.value.find((a) => a.code === c)).find(Boolean) ??
    assets.value.find((a) => a.has_model) ??
    assets.value[0] ??
    DEMO_ASSETS[0];
  const fleet = [
    pickAsset(["Tank_model1", "PROC_MBT_T99"]),
    pickAsset(["PROC_IFV_8X8", "PROC_SAM_LAUNCHER", "Tank_model1"]),
    pickAsset(["PROC_RADAR_TRUCK", "PROC_MIL_TRUCK", "PROC_RECON_JEEP"]),
  ];
  if (!fleet[0]) return;
  reconDeployBusy.value = true;
  reconError.value = "";
  try {
    const spawns = sceneBase?.userData?.spawn_points as
      | Array<{ x: number; y: number; z: number; yaw: number }>
      | undefined;

    let candidates: Array<{ x: number; y: number; z: number; yaw: number }> = [];
    if (spawns && spawns.length >= 2) {
      candidates = spawns.slice(0, 3);
    } else {
      const sampleGrid: Array<[number, number]> = [
        [-14, 10],
        [8, -6],
        [20, 14],
        [-22, -14],
        [0, 18],
        [14, -22],
      ];
      const measured = sampleGrid
        .map(([x, z], i) => ({ x, z, y: surfaceYAt(x, z), yaw: (i * 0.9) % (Math.PI * 2) }))
        .filter((p): p is { x: number; y: number; z: number; yaw: number } => p.y !== null);
      if (measured.length >= 2) {
        const minY = Math.min(...measured.map((m) => m.y));
        const roadLevel = measured.filter((m) => m.y <= minY + 3.0);
        candidates = (roadLevel.length >= 2 ? roadLevel : measured).slice(0, 3);
      } else {
        candidates = [
          { x: -12, y: 0, z: 8, yaw: 0.4 },
          { x: 10, y: 0, z: -8, yaw: 2.1 },
          { x: 18, y: 0, z: 12, yaw: 1.2 },
        ];
      }
    }

    const existingEq = placed.value.filter((p) => p.kind === "equipment").length;
    const toPlace = existingEq >= 3 ? candidates.slice(0, 1) : candidates.slice(0, Math.max(1, 3 - existingEq));
    for (let i = 0; i < toPlace.length; i += 1) {
      const pose = toPlace[i];
      const unitAsset = fleet[(existingEq + i) % fleet.length];
      await placeAsset(unitAsset, {
        position: [pose.x, pose.y, pose.z],
        rotation: [0, pose.yaw, 0],
        scale: [1, 1, 1],
      });
    }
    refreshTargetRegistry(true);
    exportMessage.value = `已快速部署 ${toPlace.length} 辆多型装备目标，已更新目标底册`;
  } catch (error) {
    reconError.value = `快速部署失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    reconDeployBusy.value = false;
  }
}

function cancelReconMission(): void {
  reconCancelRequested.value = true;
}

function stopLiveRecon(preserveMap = false): void {
  if (preserveMap && liveReconState.value?.active) {
    lastTacticalSnapshot.value = buildLiveTacticalSnapshot(liveReconState.value, "completed_live");
  }
  if (liveReconSession) {
    liveReconSession.dispose();
    liveReconSession = null;
  }
  liveReconState.value = null;
  const hudEl = liveHudCanvas.value;
  if (hudEl) {
    hudEl.getContext("2d")?.clearRect(0, 0, hudEl.width, hudEl.height);
  }
  syncGizmoVisibility();
}

function startLiveRecon(): void {
  if (!renderer || !scene || !camera || reconRunning.value || exporting.value) return;
  refreshTargetRegistry(false);
  if (!targetRegistry.value.length) {
    reconError.value = "请先在场景中部署至少一个装备目标，或点击「部署多目标阵地」。";
    return;
  }
  stopLiveRecon();
  reconError.value = "";
  if (gizmo) {
    gizmo.detach();
    gizmo.enabled = false;
  }
  if (gizmoHelper) gizmoHelper.visible = false;
  cameraView("drone");

  const groundSampler =
    currentRoute.value === "sandbox" && sandboxMode.value === "procedural"
      ? (x: number, z: number) => surfaceYAt(x, z) ?? 0
      : undefined;

  liveReconSession = createLiveReconSession({
    renderer,
    scene,
    editorCamera: camera,
    sceneBase,
    ground,
    skyDome,
    gridHelper,
    sceneSplat,
    shadowCatcherMat,
    targetRefs: placed.value
      .filter((p) => p.kind === "equipment")
      .map((p) => ({ id: p.id, object3d: p.object3d })),
    propRefs: placed.value
      .filter((p) => p.kind === "scene_prop")
      .map((p) => ({ id: p.id, label: p.label, object3d: p.object3d })),
    targets: targetRegistry.value,
    config: reconConfig,
    groundSampler,
  });
  liveReconState.value = liveReconSession.getTelemetry();
}

function toggleLiveReconPause(): void {
  if (!liveReconSession || !liveReconState.value) return;
  const next = !liveReconState.value.paused;
  liveReconSession.setPaused(next);
  liveReconState.value = liveReconSession.getTelemetry();
}

function setLiveReconSpeed(speed: 1 | 2 | 4): void {
  if (!liveReconSession) return;
  liveReconSession.setSpeed(speed);
  liveReconState.value = liveReconSession.getTelemetry();
}

function setLiveReconView(mode: LiveReconViewMode): void {
  if (!liveReconSession) return;
  liveReconSession.setViewMode(mode);
  liveReconState.value = liveReconSession.getTelemetry();
}

async function runReconMission(): Promise<void> {
  const rendererRef = renderer;
  const sceneRef = scene;
  const cam = camera;
  if (!rendererRef || !sceneRef || !cam || reconRunning.value || exporting.value) return;
  stopLiveRecon();

  refreshTargetRegistry(false);
  if (!targetRegistry.value.length) {
    reconError.value = "请先在场景中部署至少一个 .glb 装备目标，或点击「部署多目标阵地」。";
    return;
  }

  reconRunning.value = true;
  reconCancelRequested.value = false;
  reconError.value = "";
  const cfg = normalizeReconConfig(reconConfig);
  const previousSize = rendererRef.getSize(new THREE.Vector2());
  const previousRatio = rendererRef.getPixelRatio();
  if (gizmoHelper) gizmoHelper.visible = false;

  const groundSampler =
    currentRoute.value === "sandbox" && sandboxMode.value === "procedural"
      ? (x: number, z: number) => surfaceYAt(x, z) ?? 0
      : undefined;

  try {
    const simResult = await executeReconMissionCapture({
      renderer: rendererRef,
      scene: sceneRef,
      editorCamera: cam,
      renderView: (activeCam) => {
        photoProjectors?.update(activeCam.position);
        const dtRecon = 1 / Math.max(1, cfg.fps);
        weatherClock.value += dtRecon;
        stepSceneDetailDressing(dtRecon);
        renderFrame(activeCam);
      },
      resizeForRender: (w, h, ratio) => {
        rendererRef.setPixelRatio(ratio);
        rendererRef.setSize(w, h, false);
        if (composer) {
          composer.setPixelRatio(ratio);
          composer.setSize(w, h);
        }
      },
      restoreAfterRender: () => {
        rendererRef.setPixelRatio(previousRatio);
        rendererRef.setSize(previousSize.x, previousSize.y, false);
        if (composer) {
          composer.setPixelRatio(previousRatio);
          composer.setSize(previousSize.x, previousSize.y);
        }
        updateViewportProjection();
      },
      sceneBase,
      ground,
      skyDome,
      gridHelper,
      sceneSplat,
      shadowCatcherMat,
      targetRefs: placed.value
        .filter((p) => p.kind === "equipment")
        .map((p) => ({ id: p.id, object3d: p.object3d })),
      propRefs: placed.value
        .filter((p) => p.kind === "scene_prop")
        .map((p) => ({ id: p.id, label: p.label, object3d: p.object3d })),
      targets: targetRegistry.value,
      config: cfg,
      groundSampler,
      shouldCancel: () => reconCancelRequested.value,
      onProgress: (info) => {
        reconProgress.value = info;
      },
    });

    if (reconCancelRequested.value) {
      throw new Error("任务推演已取消");
    }

    const total = simResult.frames.length;
    const { mission_id } = await createReconMission({
      scene_code: activeSceneCode.value,
      scene_label: activeSceneLabel.value,
      width: simResult.width,
      height: simResult.height,
      fps: simResult.fps,
      config: cfg,
      target_registry: targetRegistry.value,
    });

    const batchSize = 12;
    for (let start = 0; start < total; start += batchSize) {
      if (reconCancelRequested.value) throw new Error("任务推演已取消");
      const slice = simResult.frames.slice(start, start + batchSize).map((f) => ({
        index: f.index,
        fpv_raw_base64: f.fpvRawDataUrl,
        fpv_hud_base64: f.fpvHudDataUrl,
        tpv_base64: f.tpvDataUrl,
      }));
      reconProgress.value = {
        phase: "uploading",
        frame: Math.min(total, start + slice.length),
        totalFrames: total,
        stageLabel: "上传纯净底片、透明 HUD 与第三视角帧序列…",
        discoveredCount: simResult.discoveries.length,
        previewFpvDataUrl: reconProgress.value?.previewFpvDataUrl,
        previewTpvDataUrl: reconProgress.value?.previewTpvDataUrl,
      };
      await uploadReconFrameBatch(mission_id, slice);
    }

    reconProgress.value = {
      phase: "synthesizing",
      frame: total,
      totalFrames: total,
      stageLabel: "FFmpeg 编码纯净底片、矢量 HUD 与画中画 MP4…",
      discoveredCount: simResult.discoveries.length,
      previewFpvDataUrl: reconProgress.value?.previewFpvDataUrl,
      previewTpvDataUrl: reconProgress.value?.previewTpvDataUrl,
    };

    const completedReport = await synthesizeReconMission(mission_id, {
      discoveries: simResult.discoveries,
      min_clearance_m: simResult.minClearanceM,
      total_distance_m: simResult.totalDistanceM,
      used_fallback_pass: simResult.usedFallbackPass,
      camera_rig: simResult.cameraRig,
    });

    reconReport.value = completedReport;
    lastTacticalSnapshot.value = buildReportTacticalSnapshot(completedReport, simResult.cameraRig.frames);
    await refreshReconMissions();
    exportMessage.value = `侦察视频已生成（发现 ${completedReport.discovered_count}/${completedReport.total_targets} 个目标 · ${completedReport.duration_sec}s MP4）`;
  } catch (error) {
    reconError.value = error instanceof Error ? error.message : String(error);
  } finally {
    reconRunning.value = false;
    syncGizmoVisibility();
  }
}

async function applySessionState(state: SceneSessionState): Promise<void> {
  clearPlaced();
  sessionId.value = state.id;
  sessionTitle.value = state.title;
  Object.assign(lighting, {
    fog_density: 0.25,
    weather: "clear",
    rain_intensity: 0,
    wetness: 0,
    night_mode: false,
    bloom_strength: 0,
    ...withWeatherDefaults(restoreWeather(state)),
  });
  if (state.recon_config && typeof state.recon_config === "object") {
    Object.assign(reconConfig, normalizeReconConfig(state.recon_config as Partial<ReconMissionConfig>));
  }
  sceneTextureName.value = state.ground_texture || "";
  if (state.ground_texture?.startsWith("proc:")) {
    const decoded = decodeProceduralTag(state.ground_texture);
    if (decoded) {
      applyProceduralScene(decoded, false);
    } else {
      resetFlatGround();
    }
  } else if (state.ground_texture?.startsWith("scene:")) {
    const mesh = sceneMeshes.value.find((m) => m.code === state.ground_texture?.slice(6));
    if (mesh && mesh.code !== activeSceneCode.value) {
      await loadSceneMesh(mesh, false, currentRoute.value === "3dgs");
    }
  } else {
    resetFlatGround();
  }
  for (const obj of state.objects) {
    const transform = {
      id: obj.id || undefined,
      position: obj.position,
      rotation: obj.rotation,
      scale: obj.scale,
    };
    if (obj.kind === "scene_prop") {
      const prop = SCENE_PROPS.find((entry) => entry.code === obj.asset_code);
      if (prop) {
        placeSceneProp(prop, transform);
        continue;
      }
    }
    const asset =
      assets.value.find((entry) => entry.code === obj.asset_code) ??
      ({
        code: obj.asset_code,
        label: obj.label || obj.asset_code,
        category: "会话",
        has_model: false,
        url: null,
        dimensions: { length: 4, width: 2, height: 2 },
        origin: [0, 0, 0],
        up_axis: "y",
        yaw_offset: 0,
        default_scale: 1,
        thumbnail: null,
      } satisfies Asset3D);
    await placeAsset(asset, transform);
  }
  fitShadowCamera();
  refreshTargetRegistry(true);
}

async function refreshSessions(): Promise<void> {
  try {
    sessions.value = await listSceneSessions();
  } catch {
    sessions.value = [];
  }
}

async function saveCurrentSession(): Promise<void> {
  if (sessionBusy.value) return;
  sessionBusy.value = true;
  sessionMessage.value = "保存中…";
  try {
    refreshTargetRegistry(false);
    const payload = {
      title: sessionTitle.value || "未命名场景",
      lighting: { ...lighting },
      objects: captureObjects(),
      ground_texture: sceneTextureName.value || null,
      target_registry: targetRegistry.value,
      recon_config: { ...reconConfig },
    };
    const state = sessionId.value
      ? await saveSceneSession(sessionId.value, payload)
      : await createSceneSession(payload);
    sessionId.value = state.id;
    sessionTitle.value = state.title;
    const weatherStorage = rememberWeather(state, payload.lighting);
    sessionMessage.value = weatherStorage === "browser"
      ? "场景已保存。当前服务暂未保存的天气参数已保留在此浏览器。"
      : weatherStorage === "incomplete"
        ? "场景已保存。服务版本较旧且浏览器存储不可用，部分天气参数无法保存。"
        : "场景已保存";
    await refreshSessions();
  } catch (error) {
    sessionMessage.value = `保存失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    sessionBusy.value = false;
  }
}

async function openSession(id: string): Promise<void> {
  if (sessionBusy.value) return;
  sessionBusy.value = true;
  sessionMessage.value = "加载中…";
  try {
    const state = await getSceneSession(id);
    await applySessionState(state);
    sessionMessage.value = `已加载「${state.title}」`;
  } catch (error) {
    sessionMessage.value = `加载失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    sessionBusy.value = false;
  }
}

function startNewSession(): void {
  clearPlaced();
  sessionId.value = "";
  sessionTitle.value = "未命名场景";
  if (currentRoute.value === "sandbox") {
    if (sandboxMode.value === "procedural") applyProceduralScene(undefined, false);
    else resetFlatGround();
  }
  sessionMessage.value = "已新建空白放置会话";
}

async function activateRouteScene(route: WorkspaceRoute): Promise<void> {
  if (!scene) return;
  inspectorTab.value = "scene";
  exportMessage.value = "";
  splatError.value = "";

  const groups = classifiedScenes.value;
  if (route === "sandbox") {
    applyProceduralScene(undefined, false);
    sessionTitle.value = "程序化三维沙盘";
    return;
  }
  if (route === "3dgs") {
    const target =
      (props.initialSceneCode ? groups.splat.find((m) => m.code === props.initialSceneCode) : undefined) ||
      groups.splat[0];
    if (target) {
      await loadSceneMesh(target, false, true);
      sessionTitle.value = target.label;
    } else {
      resetFlatGround();
      splatError.value = "当前暂无可用 3DGS 点云场景";
    }
    return;
  }
  if (route === "calibrated") {
    const target =
      (props.initialSceneCode ? groups.calibrated.find((m) => m.code === props.initialSceneCode) : undefined) ||
      groups.calibrated.find((m) => m.code === "VILLAGE_CALIBRATED") ||
      groups.calibrated[0];
    if (target) {
      await loadSceneMesh(target, false, false);
      sessionTitle.value = target.label;
      if (props.initialPanel && target.plan_url) {
        requestedView.value = props.initialView;
        inspectorTab.value = props.initialPanel;
        if (props.initialPanel === "ground") cameraView("back");
      }
    } else {
      resetFlatGround();
    }
    return;
  }

  // Default route: blender
  const target =
    (props.initialSceneCode ? groups.blender.find((m) => m.code === props.initialSceneCode) : undefined) ||
    groups.blender.find((m) => m.code === "VILLAGE_BLENDER") ||
    groups.blender[0] ||
    sceneMeshes.value[0];
  if (target) {
    await loadSceneMesh(target, false, false);
    sessionTitle.value = target.label;
    if (activeSceneCode.value !== target.code || currentRoute.value !== "blender") return;
    const light = lightingFromLink(props.initialLighting);
    if (light) {
      lightingMode.value = "relight_all";
      Object.assign(lighting, light);
      inspectorTab.value = "light";
    }
    if (props.initialView === "street" && streetAvailable.value) cameraView("street");
    if (props.initialView === "left" || props.initialView === "right" ||
        props.initialView === "back" || props.initialView === "top") cameraView(props.initialView);
  }
}

async function bootstrap(): Promise<void> {
  await nextTick();
  sessionId.value = "";
  sessionMessage.value = "";
  exportMessage.value = "";
  inspectorTab.value = "scene";
  lightingMode.value = "relight_all";
  clickPlaceMode.value = false;
  activeSceneCode.value = "";
  initThree();
  lightingPreset("day");
  assetsLoading.value = true;
  assetsError.value = "";
  try {
    const serverAssets = await fetchAssets3D(true);
    serverAssets.sort((a, b) => Number(b.code === "Tank_model1") - Number(a.code === "Tank_model1"));
    const proceduralAssets = getProceduralEquipmentAssetList();
    const seen = new Set(serverAssets.map((a) => a.code));
    const merged: Asset3D[] = [...serverAssets];
    for (const pa of proceduralAssets) {
      if (!seen.has(pa.code)) {
        merged.push(pa);
        seen.add(pa.code);
      }
    }
    assets.value = merged.length ? merged : DEMO_ASSETS;
    if (!assets.value.length) {
      assets.value = DEMO_ASSETS;
      assetsError.value = "资产库为空，已载入演示占位体。";
    }
    refreshEquipmentThumbnails();
    await refreshSessions();
    await refreshCaptures();
    await refreshTrainingSets();
    await refreshReconMissions();
    await refreshSceneMeshes();
    await activateRouteScene(currentRoute.value);
  } catch (error) {
    assetsError.value = `资产加载失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    assetsLoading.value = false;
  }
}

watch(
  () => props.visible,
  (visible) => {
    if (visible) {
      void bootstrap();
    } else {
      if (sessionId.value && placed.value.length) {
        void saveCurrentSession();
      }
      teardownThree();
    }
  },
  { immediate: true },
);

watch(
  () => [props.route, props.initialSceneCode, props.initialPanel, props.initialView] as const,
  ([nextRoute]) => {
    if (props.visible && scene && nextRoute) {
      void activateRouteScene(nextRoute);
    }
  },
);

function onEditorKeyDown(event: KeyboardEvent): void {
  if (event.key === "Escape" && props.visible && !redrawModalOpen.value) {
    clickPlaceMode.value = false;
    deselectItem();
  }
}

window.addEventListener("keydown", onEditorKeyDown);

onBeforeUnmount(() => {
  window.removeEventListener("keydown", onEditorKeyDown);
  teardownThree();
});

async function runPhase3Batch(): Promise<void> {
  if (batchBusy.value) return;
  batchBusy.value = true;
  batchMessage.value = "批量渲染中…";
  try {
    const objects = captureObjects().map((item) => ({
      asset_code: item.asset_code,
      label: item.label,
      kind: item.kind,
      position: item.position,
      rotation: item.rotation,
      scale: item.scale,
    }));
    const baseObjects = objects.length
      ? objects
      : [{ asset_code: "K1", label: "K1坦克", kind: "equipment", position: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] }];
    const summary = await runSceneBatch({
      name: `scene_batch_${Date.now()}`,
      include_masks: true,
      defaults: {
        map_id: "A001",
        weather: "晴天",
        scene: "城乡结合部",
        camera: {
          mode: "drone",
          views: exportViewCount.value,
          resolution: Math.min(exportResolution.value, 768),
          radius: 24,
          height: 14,
          look_at: [0, 1.2, 0],
          fov: 45,
        },
      },
      jobs: [
        { id: "noon", lighting: { ...lighting, azimuth: 45, elevation: 70, temperature: 5800 }, objects: baseObjects },
        {
          id: "dusk",
          lighting: { ...lighting, azimuth: 250, elevation: 18, temperature: 3600, ambient: 0.22 },
          objects: baseObjects,
        },
      ],
    });
    batchMessage.value = `已生成 ${summary.frames} 帧 → ${summary.output_dir}`;
    trainingSets.value = await listTrainingSets();
  } catch (error) {
    batchMessage.value = `批量失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    batchBusy.value = false;
  }
}

async function refreshTrainingSets(): Promise<void> {
  try {
    trainingSets.value = await listTrainingSets();
  } catch {
    trainingSets.value = [];
  }
}

function patchLighting(patch: Partial<SceneLightingState>): void {
  Object.assign(lighting, patch);
}

function setLightingModeSafe(mode: LightingMode): void {
  lightingMode.value = mode;
}

async function downloadProceduralEquipmentGlb(asset: Asset3D): Promise<void> {
  if (!isProceduralEquipmentCode(asset.code) || exportingEquipmentGlbCode.value) return;
  exportingEquipmentGlbCode.value = asset.code;
  exportMessage.value = `正在打包导出「${asset.label}」.GLB 模型…`;
  try {
    const blob = await exportProceduralEquipmentGlb(asset.code, equipmentLivery.value);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${asset.code.toLowerCase()}_${equipmentLivery.value}.glb`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    exportMessage.value = `已导出 ${link.download}（${(blob.size / 1024).toFixed(1)} KB）`;
  } catch (error) {
    exportMessage.value = `装备 GLB 导出失败：${error instanceof Error ? error.message : String(error)}`;
  } finally {
    exportingEquipmentGlbCode.value = "";
  }
}
</script>

<template>
  <template v-if="props.standalone">
    <div v-if="props.visible" class="scene-shell">
      <header class="scene-header">
        <div class="scene-title">
          <span class="scene-mark"><Star :size="16" /></span>
          <div class="title-stack">
            <span class="mono">3D SCENE WORKSPACE</span>
            <h2 id="scene-editor-title" class="display-font">3D 场景编辑器</h2>
          </div>
          <span class="route-pill" :class="{ exp: routeInfo.isExperimental }">
            {{ routeInfo.badge }}
          </span>
        </div>

        <div class="header-actions">
          <div v-if="currentRoute === 'calibrated'" class="subview-switch" role="group" aria-label="照片标定视图">
            <button type="button" @click="emit('openCalibrated2D')">2D 照片标定</button>
            <button type="button" class="active">3D 标定预览</button>
          </div>
          <button
            v-if="currentRoute !== 'blender'"
            type="button"
            class="hdr-btn back"
            @click="emit('changeRoute', 'blender')"
          >
            ← 返回 Blender 主工作台
          </button>
          <span class="ready-badge">
            {{ sceneMeshLoading || splatLoading ? "加载三维场景…" : sceneReady ? "场景已就绪" : "准备场景" }}
          </span>
          <button class="hdr-btn" type="button" @click="snapshot">
            <Download :size="14" /> 保存当前画面
          </button>
          <button class="hdr-btn accent" type="button" @click="openRedrawStudio">
            <Sparkles :size="14" /> 截图并渲染
          </button>
          <ExperimentalRoutesMenu
            :active-route="currentRoute"
            :counts="routeCounts"
            @select="emit('changeRoute', $event)"
          />
        </div>
      </header>

      <div class="scene-body">
        <div
          class="scene-viewport"
          :class="{ 'drag-active': dropActive, placing: clickPlaceMode }"
          @dragover.prevent="dropActive = true"
          @dragleave="dropActive = false"
          @drop="onAssetDrop"
        >
          <div ref="canvasHost" class="scene-canvas" />
          <canvas v-show="liveReconState?.active" ref="liveHudCanvas" class="recon-live-hud" />
          <div class="stage-label">
            <span class="mono">{{ routeInfo.badge }}</span>
            <strong>{{ activeSceneLabel }}</strong>
          </div>
          <div v-if="liveReconState?.active" class="live-recon-pill">
            <span class="mono live-tag">{{ liveReconState.paused ? "已暂停" : "实时演练" }}</span>
            <span>{{ liveReconState.stageLabel }}</span>
            <button type="button" @click="toggleLiveReconPause">{{ liveReconState.paused ? "继续" : "暂停" }}</button>
            <button
              v-for="spd in ([1, 2, 4] as const)"
              :key="spd"
              type="button"
              :class="{ active: liveReconState.speed === spd }"
              @click="setLiveReconSpeed(spd)"
            >
              {{ spd }}×
            </button>
            <button
              type="button"
              :class="{ active: liveReconState.viewMode === 'pip_split' }"
              @click="setLiveReconView('pip_split')"
            >
              画中画
            </button>
            <button
              type="button"
              :class="{ active: liveReconState.viewMode === 'tpv_free' }"
              @click="setLiveReconView('tpv_free')"
            >
              第三视角
            </button>
            <button
              type="button"
              :class="{ active: liveReconState.viewMode === 'fpv_pod' }"
              @click="setLiveReconView('fpv_pod')"
            >
              第一视角
            </button>
            <button type="button" class="stop-btn" @click="stopLiveRecon(true)">停止</button>
          </div>
          <div class="viewport-toolbar" role="group" aria-label="场景视角">
            <button type="button" @click="cameraView('photo')">原图视角</button>
            <button v-if="loadedMeta.modeledObjects" type="button" @click="cameraView('left')">左侧</button>
            <button v-if="loadedMeta.modeledObjects" type="button" @click="cameraView('right')">右侧</button>
            <button type="button" @click="cameraView('back')">背面视角</button>
            <button type="button" @click="cameraView('top')">俯视</button>
            <button v-if="streetAvailable" type="button" @click="cameraView('street')">街道视角</button>
            <button type="button" @click="cameraView('drone')">侦察视角</button>
            <button type="button" :class="{ active: autoOrbit }" @click="autoOrbit = !autoOrbit">
              {{ autoOrbit ? "暂停环绕" : "自动环绕" }}
            </button>
            <button type="button" :disabled="!selectedPlaced" @click="cameraView('focus')">聚焦装备</button>
          </div>
          <div v-if="dropActive" class="drop-prompt">松开，将装备放到场景表面</div>
          <div v-if="sceneMeshLoading || splatLoading || placementBusy" class="loading-indicator">
            <span />{{
              placementBusy
                ? "正在加载装备模型…"
                : splatLoading
                  ? "正在加载 3DGS 高斯点云…"
                  : "正在加载三维场景…"
            }}
          </div>
          <div class="viewport-status" role="status">
            <span>{{ exportMessage || (clickPlaceMode ? "点击场景表面放置装备" : "左键环绕 · 右键平移 · 滚轮缩放") }}</span>
            <span class="mono">{{ placed.length }} 个装备 · {{ viewportTelemetry.fps }} FPS · {{ viewportTelemetry.drawCalls }} DC · {{ (viewportTelemetry.triangles / 1000).toFixed(1) }}k 面</span>
          </div>
        </div>

        <aside class="scene-side">
          <nav class="inspector-tabs" aria-label="编辑工具">
            <button
              v-for="tab in availableTabs"
              :key="tab.key"
              type="button"
              :class="{ active: inspectorTab === tab.key }"
              @click="inspectorTab = tab.key"
            >
              {{ tab.label }}
            </button>
          </nav>

          <div class="side-scroll">
            <template v-if="inspectorTab === 'scene'">
              <SceneSourcePanel
                :route="currentRoute"
                :active-mesh="activeMesh"
                :route-scenes="routeScenes"
                :loaded-meta="loadedMeta"
                :scene-mesh-loading="sceneMeshLoading"
                :splat-loading="splatLoading"
                :has-splat="hasSplat"
                :splat-error="splatError"
                :lighting-mode="lightingMode"
                :scene-texture-name="sceneTextureName"
                :active-scene-code="activeSceneCode"
                :sandbox-mode="sandboxMode"
                :procedural-spec="proceduralSpec"
                :procedural-stats="proceduralStats"
                :procedural-busy="proceduralBusy"
                :glb-export-busy="glbExportBusy"
                @select-scene="loadSceneMesh($event, false, currentRoute === '3dgs')"
                @open-calibrated2d="emit('openCalibrated2D')"
                @set-lighting-mode="setLightingModeSafe"
                @reset-flat-ground="resetFlatGround"
                @upload-ground-texture="handleUploadGroundTexture"
                @place-prop="placeSceneProp($event)"
                @generate-procedural="applyProceduralScene($event, false)"
                @export-procedural-glb="downloadProceduralGlb"
              />
              <EquipmentPanel
                :assets="assets"
                :loading="assetsLoading"
                :error="assetsError"
                :click-place-mode="clickPlaceMode"
                :pending-place-code="pendingPlaceCode"
                :equipment-livery="equipmentLivery"
                :exporting-glb-code="exportingEquipmentGlbCode"
                :thumbnails="equipmentThumbnails"
                @drag-asset="onAssetDrag"
                @drag-end="dropActive = false"
                @toggle-click-place="toggleClickPlace"
                @cancel-click-place="clickPlaceMode = false"
                @update-livery="equipmentLivery = $event"
                @export-equipment-glb="downloadProceduralEquipmentGlb"
                @inspect-asset="turntableAsset = $event"
              />
            </template>

            <section v-else-if="inspectorTab === 'ground' && currentRoute === 'calibrated' && activeMesh?.plan_url">
              <GroundPanel
                :scene="activeMesh"
                @result="applyBuiltScene($event, '地面已更新，新版本已保存到场景库。')"
              />
            </section>

            <section v-else-if="inspectorTab === 'orbit' && currentRoute === 'calibrated' && activeMesh?.plan_url">
              <OrbitPanel
                :scene="activeMesh"
                :initial-view="requestedView"
                @camera="showOrbitCamera"
                @result="applyBuiltScene($event, '补充视角已写入新版场景。')"
              />
            </section>

            <ReconPanel
              v-else-if="inspectorTab === 'recon'"
              :targets="targetRegistry"
              :selected-target-id="selectedId"
              :config="reconConfig"
              :running="reconRunning"
              :progress="reconProgress"
              :live-state="liveReconState"
              :tactical-snapshot="activeTacticalSnapshot"
              :tactical-ortho-canvas="tacticalOrthoCanvas"
              :tactical-ortho-extent-m="tacticalOrthoExtentM"
              :error-message="reconError"
              :report="reconReport"
              :missions="reconMissions"
              :deploy-busy="reconDeployBusy"
              @update-config="patchReconConfig"
              @focus-target="focusReconTarget"
              @quick-deploy="quickDeployReconTargets"
              @start-live-recon="startLiveRecon"
              @stop-live-recon="stopLiveRecon(true)"
              @toggle-live-pause="toggleLiveReconPause"
              @set-live-speed="setLiveReconSpeed"
              @set-live-view="setLiveReconView"
              @open-tactical-map="tacticalMapModalOpen = true"
              @start-mission="runReconMission"
              @cancel-mission="cancelReconMission"
              @select-mission="selectReconMission"
            />

            <TransformPanel
              v-else-if="inspectorTab === 'transform'"
              :placed="placedSummaries"
              :selected-id="selectedId"
              :transform-mode="transformMode"
              :inspector="inspector"
              :ground-align="groundAlign"
              @select="selectItem"
              @deselect="deselectItem"
              @set-mode="setTransformMode"
              @update-field="updateTransformField"
              @snap="snapSelected"
              @update:ground-align="groundAlign = $event"
              @remove="removeSelected"
            />

            <LightingPanel
              v-else-if="inspectorTab === 'light'"
              :route="currentRoute"
              :projected-pbr="loadedMeta.projectedPbr"
              :lighting="lighting"
              :lighting-mode="lightingMode"
              :detail-dressing-enabled="detailDressingEnabled"
              :ambient-motion-enabled="ambientMotionEnabled"
              @preset="lightingPreset"
              @update-lighting="patchLighting"
              @set-lighting-mode="setLightingModeSafe"
              @toggle-detail-dressing="detailDressingEnabled = !detailDressingEnabled"
              @toggle-ambient-motion="ambientMotionEnabled = !ambientMotionEnabled"
            />

            <ExportPanel
              v-else-if="inspectorTab === 'export'"
              :standalone="props.standalone"
              :session-title="sessionTitle"
              :session-id="sessionId"
              :sessions="sessions"
              :session-busy="sessionBusy"
              :session-message="sessionMessage"
              :export-view-count="exportViewCount"
              :export-resolution="exportResolution"
              :max-occlusion-ratio="maxOcclusionRatio"
              :skip-occluded-frames="skipOccludedFrames"
              :exporting="exporting"
              :export-message="exportMessage"
              :placed-count="placed.length"
              :downloads="props.downloads"
              :captures="captures"
              :capture-busy="captureBusy"
              :batch-busy="batchBusy"
              :batch-message="batchMessage"
              :training-sets="trainingSets"
              @update:session-title="sessionTitle = $event"
              @save-session="saveCurrentSession"
              @new-session="startNewSession"
              @open-session="openSession"
              @snapshot="snapshot"
              @download-snapshot="downloadSnapshot"
              @open-redraw="openRedrawStudio"
              @update:export-view-count="exportViewCount = $event"
              @update:export-resolution="exportResolution = $event"
              @update:max-occlusion-ratio="maxOcclusionRatio = $event"
              @update:skip-occluded-frames="skipOccludedFrames = $event"
              @run-export="runExport"
              @run-batch="runPhase3Batch"
            />
          </div>
        </aside>
      </div>
    </div>
  </template>

  <Teleport v-else to="body">
    <div v-if="props.visible" class="scene-overlay" role="dialog" aria-modal="true" aria-labelledby="scene-editor-title">
      <button class="scene-scrim" type="button" aria-label="关闭场景编辑器" @click="emit('close')" />
      <section class="scene-shell modal-panel">
        <header class="scene-header">
          <div class="scene-title">
            <span class="scene-mark"><Star :size="16" /></span>
            <div class="title-stack">
              <span class="mono">3D SCENE WORKSPACE</span>
              <h2 id="scene-editor-title" class="display-font">3D 场景编辑器</h2>
            </div>
            <span class="route-pill" :class="{ exp: routeInfo.isExperimental }">{{ routeInfo.badge }}</span>
          </div>
          <div class="header-actions">
            <span class="ready-badge">
              {{ sceneMeshLoading || splatLoading ? "加载三维场景…" : sceneReady ? "场景已就绪" : "准备场景" }}
            </span>
            <button class="hdr-btn" type="button" @click="snapshot"><Download :size="14" /> 保存当前画面</button>
            <button class="hdr-btn accent" type="button" @click="openRedrawStudio"><Sparkles :size="14" /> 截图并渲染</button>
            <button class="icon-button" type="button" aria-label="关闭" @click="emit('close')"><X :size="18" /></button>
          </div>
        </header>

        <div class="scene-body">
          <div
            class="scene-viewport"
            :class="{ 'drag-active': dropActive, placing: clickPlaceMode }"
            @dragover.prevent="dropActive = true"
            @dragleave="dropActive = false"
            @drop="onAssetDrop"
          >
            <div ref="canvasHost" class="scene-canvas" />
            <canvas v-show="liveReconState?.active" ref="liveHudCanvas" class="recon-live-hud" />
            <div class="stage-label">
              <span class="mono">{{ routeInfo.badge }}</span>
              <strong>{{ activeSceneLabel }}</strong>
            </div>
            <div v-if="liveReconState?.active" class="live-recon-pill">
              <span class="mono live-tag">{{ liveReconState.paused ? "已暂停" : "实时演练" }}</span>
              <span>{{ liveReconState.stageLabel }}</span>
              <button type="button" @click="toggleLiveReconPause">{{ liveReconState.paused ? "继续" : "暂停" }}</button>
              <button
                v-for="spd in ([1, 2, 4] as const)"
                :key="spd"
                type="button"
                :class="{ active: liveReconState.speed === spd }"
                @click="setLiveReconSpeed(spd)"
              >
                {{ spd }}×
              </button>
              <button
                type="button"
                :class="{ active: liveReconState.viewMode === 'pip_split' }"
                @click="setLiveReconView('pip_split')"
              >
                画中画
              </button>
              <button
                type="button"
                :class="{ active: liveReconState.viewMode === 'tpv_free' }"
                @click="setLiveReconView('tpv_free')"
              >
                第三视角
              </button>
              <button
                type="button"
                :class="{ active: liveReconState.viewMode === 'fpv_pod' }"
                @click="setLiveReconView('fpv_pod')"
              >
                第一视角
              </button>
              <button type="button" class="stop-btn" @click="stopLiveRecon(true)">停止</button>
            </div>
            <div class="viewport-toolbar" role="group" aria-label="场景视角">
              <button type="button" @click="cameraView('photo')">原图视角</button>
              <button v-if="loadedMeta.modeledObjects" type="button" @click="cameraView('left')">左侧</button>
              <button v-if="loadedMeta.modeledObjects" type="button" @click="cameraView('right')">右侧</button>
              <button type="button" @click="cameraView('back')">背面视角</button>
              <button type="button" @click="cameraView('top')">俯视</button>
              <button v-if="streetAvailable" type="button" @click="cameraView('street')">街道视角</button>
              <button type="button" @click="cameraView('drone')">侦察视角</button>
              <button type="button" :class="{ active: autoOrbit }" @click="autoOrbit = !autoOrbit">
                {{ autoOrbit ? "暂停环绕" : "自动环绕" }}
              </button>
              <button type="button" :disabled="!selectedPlaced" @click="cameraView('focus')">聚焦装备</button>
            </div>
            <div v-if="dropActive" class="drop-prompt">松开，将装备放到场景表面</div>
            <div v-if="sceneMeshLoading || splatLoading || placementBusy" class="loading-indicator">
              <span />{{ placementBusy ? "正在加载装备模型…" : splatLoading ? "正在加载 3DGS 高斯点云…" : "正在加载三维场景…" }}
            </div>
            <div class="viewport-status" role="status">
              <span>{{ exportMessage || (clickPlaceMode ? "点击场景表面放置装备" : "左键环绕 · 右键平移 · 滚轮缩放") }}</span>
              <span class="mono">{{ placed.length }} 个装备 · {{ viewportTelemetry.fps }} FPS · {{ viewportTelemetry.drawCalls }} DC · {{ (viewportTelemetry.triangles / 1000).toFixed(1) }}k 面</span>
            </div>
          </div>

          <aside class="scene-side">
            <nav class="inspector-tabs" aria-label="编辑工具">
              <button
                v-for="tab in availableTabs"
                :key="tab.key"
                type="button"
                :class="{ active: inspectorTab === tab.key }"
                @click="inspectorTab = tab.key"
              >
                {{ tab.label }}
              </button>
            </nav>
            <div class="side-scroll">
              <template v-if="inspectorTab === 'scene'">
                <SceneSourcePanel
                  :route="currentRoute"
                  :active-mesh="activeMesh"
                  :route-scenes="routeScenes"
                  :loaded-meta="loadedMeta"
                  :scene-mesh-loading="sceneMeshLoading"
                  :splat-loading="splatLoading"
                  :has-splat="hasSplat"
                  :splat-error="splatError"
                  :lighting-mode="lightingMode"
                  :scene-texture-name="sceneTextureName"
                  :active-scene-code="activeSceneCode"
                  :sandbox-mode="sandboxMode"
                  :procedural-spec="proceduralSpec"
                  :procedural-stats="proceduralStats"
                  :procedural-busy="proceduralBusy"
                  :glb-export-busy="glbExportBusy"
                  @select-scene="loadSceneMesh($event, false, currentRoute === '3dgs')"
                  @open-calibrated2d="emit('close')"
                  @set-lighting-mode="setLightingModeSafe"
                  @reset-flat-ground="resetFlatGround"
                  @upload-ground-texture="handleUploadGroundTexture"
                  @place-prop="placeSceneProp($event)"
                  @generate-procedural="applyProceduralScene($event, false)"
                  @export-procedural-glb="downloadProceduralGlb"
                />
                <EquipmentPanel
                  :assets="assets"
                  :loading="assetsLoading"
                  :error="assetsError"
                  :click-place-mode="clickPlaceMode"
                  :pending-place-code="pendingPlaceCode"
                  :equipment-livery="equipmentLivery"
                  :exporting-glb-code="exportingEquipmentGlbCode"
                  :thumbnails="equipmentThumbnails"
                  @drag-asset="onAssetDrag"
                  @drag-end="dropActive = false"
                  @toggle-click-place="toggleClickPlace"
                  @cancel-click-place="clickPlaceMode = false"
                  @update-livery="equipmentLivery = $event"
                  @export-equipment-glb="downloadProceduralEquipmentGlb"
                  @inspect-asset="turntableAsset = $event"
                />
              </template>
              <ReconPanel
                v-else-if="inspectorTab === 'recon'"
                :targets="targetRegistry"
                :selected-target-id="selectedId"
                :config="reconConfig"
                :running="reconRunning"
                :progress="reconProgress"
                :live-state="liveReconState"
                :tactical-snapshot="activeTacticalSnapshot"
                :tactical-ortho-canvas="tacticalOrthoCanvas"
                :tactical-ortho-extent-m="tacticalOrthoExtentM"
                :error-message="reconError"
                :report="reconReport"
                :missions="reconMissions"
                :deploy-busy="reconDeployBusy"
                @update-config="patchReconConfig"
                @focus-target="focusReconTarget"
                @quick-deploy="quickDeployReconTargets"
                @start-live-recon="startLiveRecon"
                @stop-live-recon="stopLiveRecon(true)"
                @toggle-live-pause="toggleLiveReconPause"
                @set-live-speed="setLiveReconSpeed"
                @set-live-view="setLiveReconView"
                @open-tactical-map="tacticalMapModalOpen = true"
                @start-mission="runReconMission"
                @cancel-mission="cancelReconMission"
                @select-mission="selectReconMission"
              />
              <TransformPanel
                v-else-if="inspectorTab === 'transform'"
                :placed="placedSummaries"
                :selected-id="selectedId"
                :transform-mode="transformMode"
                :inspector="inspector"
                :ground-align="groundAlign"
                @select="selectItem"
                @deselect="deselectItem"
                @set-mode="setTransformMode"
                @update-field="updateTransformField"
                @snap="snapSelected"
                @update:ground-align="groundAlign = $event"
                @remove="removeSelected"
              />
              <LightingPanel
                v-else-if="inspectorTab === 'light'"
                :route="currentRoute"
                :projected-pbr="loadedMeta.projectedPbr"
                :lighting="lighting"
                :lighting-mode="lightingMode"
                :detail-dressing-enabled="detailDressingEnabled"
                :ambient-motion-enabled="ambientMotionEnabled"
                @preset="lightingPreset"
                @update-lighting="patchLighting"
                @set-lighting-mode="setLightingModeSafe"
                @toggle-detail-dressing="detailDressingEnabled = !detailDressingEnabled"
                @toggle-ambient-motion="ambientMotionEnabled = !ambientMotionEnabled"
              />
              <ExportPanel
                v-else-if="inspectorTab === 'export'"
                :standalone="props.standalone"
                :session-title="sessionTitle"
                :session-id="sessionId"
                :sessions="sessions"
                :session-busy="sessionBusy"
                :session-message="sessionMessage"
                :export-view-count="exportViewCount"
                :export-resolution="exportResolution"
                :max-occlusion-ratio="maxOcclusionRatio"
                :skip-occluded-frames="skipOccludedFrames"
                :exporting="exporting"
                :export-message="exportMessage"
                :placed-count="placed.length"
                :downloads="props.downloads"
                :captures="captures"
                :capture-busy="captureBusy"
                :batch-busy="batchBusy"
                :batch-message="batchMessage"
                :training-sets="trainingSets"
                @update:session-title="sessionTitle = $event"
                @save-session="saveCurrentSession"
                @new-session="startNewSession"
                @open-session="openSession"
                @snapshot="snapshot"
                @download-snapshot="downloadSnapshot"
                @open-redraw="openRedrawStudio"
                @update:export-view-count="exportViewCount = $event"
                @update:export-resolution="exportResolution = $event"
                @update:max-occlusion-ratio="maxOcclusionRatio = $event"
                @update:skip-occluded-frames="skipOccludedFrames = $event"
                @run-export="runExport"
                @run-batch="runPhase3Batch"
              />
            </div>
          </aside>
        </div>
      </section>
    </div>
  </Teleport>

  <RedrawModal
    :visible="redrawModalOpen"
    :capture="redrawCapture"
    :scene-code="activeSceneCode"
    :scene-label="activeSceneLabel"
    :default-reference-url="activeMesh?.source_url || loadedMeta.referenceImageUrl || '/scene-demo/village-source.png'"
    @close="redrawModalOpen = false"
    @recapture="openRedrawStudio"
  />

  <EquipmentTurntableModal
    :asset="turntableAsset"
    :livery="equipmentLivery"
    :exporting-glb="Boolean(turntableAsset && exportingEquipmentGlbCode === turntableAsset.code)"
    :load-asset="loadAssetObject"
    @close="turntableAsset = null"
    @update-livery="equipmentLivery = $event"
    @place-asset="(a) => { turntableAsset = null; toggleClickPlace(a); }"
    @export-glb="downloadProceduralEquipmentGlb"
  />

  <TacticalMapModal
    :visible="tacticalMapModalOpen"
    :snapshot="activeTacticalSnapshot"
    :ortho-canvas="tacticalOrthoCanvas"
    :ortho-extent-m="tacticalOrthoExtentM"
    :selected-target-id="selectedId"
    @close="tacticalMapModalOpen = false"
    @select-target="selectedId = $event"
    @focus-target="focusReconTarget"
  />
</template>

<style scoped>
.scene-overlay {
  position: fixed;
  inset: 0;
  z-index: 4000;
  display: grid;
  place-items: center;
  padding: 12px;
}

.scene-scrim {
  position: absolute;
  inset: 0;
  border: 0;
  background: rgba(8, 10, 8, 0.72);
  cursor: pointer;
}

.scene-shell {
  width: 100vw;
  height: 100vh;
  display: grid;
  grid-template-rows: 54px minmax(0, 1fr);
  overflow: hidden;
  background: var(--ink-raised);
}

.scene-shell.modal-panel {
  position: relative;
  width: 100%;
  height: 100%;
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-xl);
  box-shadow: var(--shadow-floating);
}

.scene-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 16px;
  border-bottom: 1px solid var(--line);
  background: var(--ink-raised);
}

.scene-title {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.scene-mark {
  display: grid;
  place-items: center;
  width: 30px;
  height: 30px;
  border-radius: 8px;
  color: var(--signal-ink);
  background: var(--signal);
  flex-shrink: 0;
}

.title-stack span.mono {
  display: block;
  font-size: 9px;
  letter-spacing: 0.14em;
  color: var(--text-muted);
}

.title-stack h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 650;
  line-height: 1.2;
}

.route-pill {
  padding: 3px 9px;
  border-radius: 99px;
  font-size: 11px;
  font-weight: 600;
  background: rgba(201, 255, 87, 0.14);
  color: var(--signal);
  border: 1px solid rgba(201, 255, 87, 0.35);
  white-space: nowrap;
}

.route-pill.exp {
  background: rgba(243, 191, 79, 0.14);
  color: var(--amber);
  border-color: rgba(243, 191, 79, 0.38);
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.hdr-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 12px;
  cursor: pointer;
  white-space: nowrap;
}

.hdr-btn:hover {
  border-color: var(--signal);
  color: var(--text-primary);
}

.hdr-btn.back {
  border-color: rgba(201, 255, 87, 0.4);
  color: var(--signal);
}

.hdr-btn.accent {
  border-color: rgba(201, 255, 87, 0.55);
  background: rgba(201, 255, 87, 0.14);
  color: var(--signal);
  font-weight: 600;
}

.hdr-btn.accent:hover {
  background: var(--signal);
  color: var(--signal-ink);
}

.subview-switch {
  display: inline-flex;
  padding: 2px;
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-sm);
  background: var(--ink);
}

.subview-switch button {
  padding: 4px 10px;
  border: 0;
  border-radius: 4px;
  background: transparent;
  color: var(--text-muted);
  font-size: 12px;
  cursor: pointer;
}

.subview-switch button.active {
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 650;
}

.icon-button {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface-muted);
  cursor: pointer;
}

.ready-badge {
  color: var(--text-muted);
  font-size: 11px;
  white-space: nowrap;
}

.ready-badge::before {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  background: var(--signal);
  border-radius: 50%;
  margin-right: 6px;
}

.scene-body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 340px;
  min-height: 0;
}

.scene-viewport {
  position: relative;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
}

.scene-viewport.placing {
  cursor: crosshair;
}

.scene-viewport.drag-active {
  box-shadow: inset 0 0 0 3px var(--signal);
}

.scene-canvas {
  position: absolute;
  inset: 0;
  min-width: 0;
  min-height: 0;
  background: var(--ink);
}

.scene-canvas :deep(canvas) {
  display: block;
  width: 100%;
  height: 100%;
}

.stage-label {
  position: absolute;
  top: 18px;
  left: 20px;
  display: grid;
  gap: 4px;
  pointer-events: none;
  color: #fff;
  text-shadow: 0 1px 8px #1d2b27;
}

.stage-label span {
  font-size: 10px;
  letter-spacing: 0.2em;
  opacity: 0.85;
}

.stage-label strong {
  font-size: 16px;
  font-weight: 550;
}

.recon-live-hud {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  z-index: 5;
}

.live-recon-pill {
  position: absolute;
  top: 14px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 8;
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid rgba(77, 238, 234, 0.45);
  background: rgba(14, 22, 24, 0.88);
  color: #e6f4f1;
  font-size: 11px;
  white-space: nowrap;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
}

.live-recon-pill .live-tag {
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(77, 238, 234, 0.2);
  color: #4deeea;
  font-size: 10px;
  font-weight: 700;
}

.live-recon-pill button {
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 6px;
  padding: 3px 7px;
  background: rgba(255, 255, 255, 0.06);
  color: #dce7e3;
  font-size: 10.5px;
  cursor: pointer;
}

.live-recon-pill button.active {
  border-color: var(--signal);
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 600;
}

.live-recon-pill button.stop-btn {
  border-color: rgba(255, 118, 87, 0.55);
  color: #ff947d;
}

.viewport-toolbar {
  position: absolute;
  bottom: 50px;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  width: max-content;
  max-width: calc(100% - 24px);
  flex-wrap: wrap;
  justify-content: center;
  padding: 4px;
  gap: 3px;
  background: rgba(21, 29, 28, 0.91);
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-radius: 10px;
  box-shadow: 0 8px 24px #0004;
  white-space: nowrap;
}

.viewport-toolbar button {
  border: 0;
  padding: 7px 11px;
  background: transparent;
  color: #e0e6df;
  cursor: pointer;
  font-size: 12px;
  border-radius: 6px;
}

.viewport-toolbar button:hover,
.viewport-toolbar button.active {
  background: var(--signal);
  color: var(--signal-ink);
}

.viewport-toolbar button:disabled {
  opacity: 0.35;
  cursor: default;
}

.viewport-status {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 16px;
  color: #ccd6d0;
  background: rgba(20, 28, 25, 0.9);
  font-size: 11px;
  pointer-events: none;
}

.viewport-status .mono {
  white-space: nowrap;
  opacity: 0.65;
}

.drop-prompt,
.loading-indicator {
  position: absolute;
  left: 50%;
  top: 44%;
  transform: translate(-50%, -50%);
  padding: 14px 22px;
  background: rgba(20, 28, 25, 0.92);
  border: 1px solid var(--signal);
  border-radius: 12px;
  color: var(--text-primary);
  pointer-events: none;
  white-space: nowrap;
  font-size: 13px;
}

.loading-indicator span {
  display: inline-block;
  width: 12px;
  height: 12px;
  border: 2px solid var(--text-muted);
  border-top-color: var(--signal);
  border-radius: 50%;
  animation: scene-spin 1s linear infinite;
  margin-right: 10px;
}

@keyframes scene-spin {
  to {
    transform: rotate(360deg);
  }
}

.scene-side {
  display: grid;
  grid-template-rows: auto minmax(0, 1fr);
  min-height: 0;
  border-left: 1px solid var(--line);
  background: var(--ink-soft);
}

.inspector-tabs {
  display: flex;
  padding: 4px 12px 0;
  background: var(--ink-raised);
  border-bottom: 1px solid var(--line);
  gap: 2px;
  overflow-x: auto;
}

.inspector-tabs button {
  flex: 1 1 auto;
  white-space: nowrap;
  padding: 10px 6px;
  border: 0;
  border-bottom: 2px solid transparent;
  background: transparent;
  color: var(--text-muted);
  font-size: 12px;
  cursor: pointer;
}

.inspector-tabs button.active {
  color: var(--signal);
  border-bottom-color: var(--signal);
  font-weight: 600;
}

.side-scroll {
  overflow-y: auto;
  padding: 14px 16px 20px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

@media (max-width: 960px) {
  .scene-body {
    grid-template-columns: 1fr;
    grid-template-rows: minmax(260px, 1fr) auto;
  }

  .scene-side {
    border-left: 0;
    border-top: 1px solid var(--line);
    max-height: 44vh;
  }

  .ready-badge {
    display: none;
  }
}
</style>
