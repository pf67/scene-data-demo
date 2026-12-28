/** Shared types, target registry builders, and parameter normalizers for automated UAV reconnaissance. */

export type ReconStrategy = "area_sweep" | "high_approach";
export type ReconExportLayout = "composite_pip" | "pod_fpv" | "global_tpv";
export type ReconVideoVariant =
  | ReconExportLayout
  | "raw_fpv";
export type ReconFlightStage = "STAGE1_CRUISE" | "STAGE2_APPROACH" | "STAGE2_ORBIT" | "STAGE1_RESUME";

export type Vec3Tuple = [number, number, number];
export type QuatTuple = [number, number, number, number];

export type TargetGeoCoord = {
  lat: number;
  lon: number;
  alt_m: number;
};

export type TargetRegistryEntry = {
  id: string;
  callsign: string;
  asset_code: string;
  label: string;
  category: string;
  center_xyz: Vec3Tuple;
  base_xyz: Vec3Tuple;
  bbox_size: Vec3Tuple;
  world_min: Vec3Tuple;
  world_max: Vec3Tuple;
  yaw_deg: number;
  geo: TargetGeoCoord;
};

export type SceneObstacleBox = {
  id: string;
  label?: string;
  min: Vec3Tuple;
  max: Vec3Tuple;
};

export type ReconMissionConfig = {
  strategy: ReconStrategy;
  cruiseAltitude: number;
  flightSpeed: number;
  minApproachAltitude: number;
  fovWide: number;
  fovZoom: number;
  focusTargetId: string | null;
  approachAzimuthDeg: number;
  detectionIntervalFrames: number;
  exportLayout: ReconExportLayout;
  fps: number;
  width: number;
  height: number;
};

export type PodDetection = {
  targetId: string;
  callsign: string;
  assetCode: string;
  label: string;
  category: string;
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
  confidence: number;
  slantRangeM: number;
  occlusionRatio: number;
  visiblePixels: number;
  locked: boolean;
};

export type ReconFramePose = {
  frameIndex: number;
  timeSec: number;
  stage: ReconFlightStage;
  uavPos: Vec3Tuple;
  uavVel: Vec3Tuple;
  uavAttitudeDeg: {
    heading: number;
    pitch: number;
    roll: number;
  };
  uavGeo: {
    lat: number;
    lon: number;
    alt_m: number;
    agl_m: number;
  };
  groundClearanceM: number;
  gimbalLookAt: Vec3Tuple;
  gimbalDir: Vec3Tuple;
  gimbalQuat: QuatTuple;
  gimbalAnglesDeg: {
    yaw: number;
    pitch: number;
  };
  fovDeg: number;
  zoomRatio: number;
  lockedTargetId: string | null;
  lockedCallsign: string | null;
  slantRangeM: number | null;
  finished: boolean;
  usedFallbackPass: boolean;
};

export type ReconTargetDiscoveryRecord = {
  target_id: string;
  callsign: string;
  asset_code: string;
  label: string;
  category: string;
  first_detected_sec: number;
  first_detected_frame: number;
  lock_started_sec: number | null;
  min_slant_range_m: number;
  max_confidence: number;
  center_xyz: Vec3Tuple;
  geo: TargetGeoCoord;
  detected_via: "cruise_perception" | "fallback_orbit";
  snapshot_data_url?: string | null;
};

export type ReconCameraRigFrame = {
  frame: number;
  time_sec: number;
  stage: ReconFlightStage;
  locked_target_id: string | null;
  eye_three: Vec3Tuple;
  target_three: Vec3Tuple;
  eye_blender: Vec3Tuple;
  target_blender: Vec3Tuple;
  roll_deg: number;
  fov_deg: number;
  lens_mm: number;
};

export type ReconCameraRigPayload = {
  schema: string;
  preset: ReconStrategy;
  fps: number;
  width: number;
  height: number;
  sensor_width_mm: number;
  num_frames: number;
  use_motion_blur: boolean;
  frames: ReconCameraRigFrame[];
};

export type ReconMissionReport = {
  mission_id: string;
  scene_code: string;
  scene_label: string;
  strategy: ReconStrategy;
  export_layout: ReconExportLayout;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  discovered_count: number;
  total_targets: number;
  min_clearance_m: number;
  total_distance_m: number;
  used_fallback_pass: boolean;
  has_clean_plate?: boolean;
  rig_url?: string | null;
  config: ReconMissionConfig;
  target_registry: TargetRegistryEntry[];
  discoveries: ReconTargetDiscoveryRecord[];
  video_urls: Partial<Record<ReconVideoVariant, string>> & Record<ReconExportLayout, string>;
  report_url: string;
  created_at: string;
};

export const DEFAULT_RECON_CONFIG: ReconMissionConfig = {
  strategy: "area_sweep",
  cruiseAltitude: 48,
  flightSpeed: 18,
  minApproachAltitude: 16,
  fovWide: 58,
  fovZoom: 15,
  focusTargetId: null,
  approachAzimuthDeg: 215,
  detectionIntervalFrames: 2,
  exportLayout: "composite_pip",
  fps: 24,
  width: 1280,
  height: 720,
};

export const DEFAULT_GEO_DATUM = {
  lat: 31.2304,
  lon: 121.4737,
  baseAltM: 42.0,
} as const;

export function clampNum(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function roundEven(value: number, minEven: number, maxEven: number): number {
  const clamped = clampNum(Math.round(value), minEven, maxEven);
  return clamped % 2 === 0 ? clamped : clamped - 1;
}

export function normalizeReconConfig(raw?: Partial<ReconMissionConfig> | null): ReconMissionConfig {
  const base = DEFAULT_RECON_CONFIG;
  const strategy: ReconStrategy = raw?.strategy === "high_approach" ? "high_approach" : "area_sweep";
  const exportLayout: ReconExportLayout =
    raw?.exportLayout === "pod_fpv" || raw?.exportLayout === "global_tpv" ? raw.exportLayout : "composite_pip";

  const cruiseAltitude = Math.round(clampNum(Number(raw?.cruiseAltitude ?? base.cruiseAltitude), 22, 160));
  const minApproachAltitude = Math.round(
    clampNum(Number(raw?.minApproachAltitude ?? base.minApproachAltitude), 8, Math.max(10, cruiseAltitude - 6)),
  );
  const flightSpeed = Math.round(clampNum(Number(raw?.flightSpeed ?? base.flightSpeed), 6, 38) * 10) / 10;
  const fovWide = Math.round(clampNum(Number(raw?.fovWide ?? base.fovWide), 38, 78));
  const fovZoom = Math.round(clampNum(Number(raw?.fovZoom ?? base.fovZoom), 8, Math.max(10, fovWide - 10)));
  const rawAz = Number(raw?.approachAzimuthDeg ?? base.approachAzimuthDeg);
  const approachAzimuthDeg = Number.isFinite(rawAz) ? ((rawAz % 360) + 360) % 360 : base.approachAzimuthDeg;
  const detectionIntervalFrames = Math.round(
    clampNum(Number(raw?.detectionIntervalFrames ?? base.detectionIntervalFrames), 1, 6),
  );
  const fps = Math.round(clampNum(Number(raw?.fps ?? base.fps), 12, 30));
  const width = roundEven(Number(raw?.width ?? base.width), 640, 1920);
  const height = roundEven(Number(raw?.height ?? base.height), 360, 1080);

  return {
    strategy,
    cruiseAltitude,
    flightSpeed,
    minApproachAltitude,
    fovWide,
    fovZoom,
    focusTargetId: typeof raw?.focusTargetId === "string" && raw.focusTargetId.trim() ? raw.focusTargetId.trim() : null,
    approachAzimuthDeg,
    detectionIntervalFrames,
    exportLayout,
    fps,
    width,
    height,
  };
}

/** Optical magnification relative to the configured wide-angle vertical FOV. */
export function computeOpticalZoomRatio(fovWideDeg: number, fovCurrentDeg: number): number {
  const halfWide = (clampNum(fovWideDeg, 10, 120) * Math.PI) / 360;
  const halfCur = (clampNum(fovCurrentDeg, 3, 120) * Math.PI) / 360;
  const ratio = Math.tan(halfWide) / Math.max(1e-4, Math.tan(halfCur));
  return Math.round(Math.max(1, ratio) * 100) / 100;
}

/** Convert Y-up local meters (+X East, -Z North) to simulated WGS84 latitude/longitude/MSL altitude. */
export function worldToSimulatedGeo(
  x: number,
  y: number,
  z: number,
  datum: { lat: number; lon: number; baseAltM: number } = DEFAULT_GEO_DATUM,
): TargetGeoCoord {
  const metersPerDegLat = 111320;
  const metersPerDegLon = Math.max(1e3, 111320 * Math.cos((datum.lat * Math.PI) / 180));
  const lat = datum.lat + -z / metersPerDegLat;
  const lon = datum.lon + x / metersPerDegLon;
  const alt_m = datum.baseAltM + y;
  return {
    lat: Math.round(lat * 1e6) / 1e6,
    lon: Math.round(lon * 1e6) / 1e6,
    alt_m: Math.round(alt_m * 100) / 100,
  };
}

export type RawTargetSourceItem = {
  id: string;
  asset_code: string;
  label: string;
  category?: string;
  kind?: string;
  world_min: Vec3Tuple;
  world_max: Vec3Tuple;
  yaw_deg?: number;
};

function round3(val: number): number {
  return Math.round(val * 1000) / 1000;
}

/** Build ordered Target Registry ("目标底册") strictly for deployed equipment models. */
export function buildTargetRegistryEntries(items: RawTargetSourceItem[]): TargetRegistryEntry[] {
  const equipment = items.filter((item) => (item.kind ?? "equipment") === "equipment");
  return equipment.map((item, idx) => {
    const minX = Math.min(item.world_min[0], item.world_max[0]);
    const minY = Math.min(item.world_min[1], item.world_max[1]);
    const minZ = Math.min(item.world_min[2], item.world_max[2]);
    const maxX = Math.max(item.world_min[0], item.world_max[0]);
    const maxY = Math.max(item.world_min[1], item.world_max[1]);
    const maxZ = Math.max(item.world_min[2], item.world_max[2]);
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const dx = Math.max(0.1, maxX - minX);
    const dy = Math.max(0.1, maxY - minY);
    const dz = Math.max(0.1, maxZ - minZ);
    const rawYaw = Number(item.yaw_deg ?? 0);
    const yaw_deg = Number.isFinite(rawYaw) ? Math.round((((rawYaw % 360) + 360) % 360) * 10) / 10 : 0;

    return {
      id: item.id,
      callsign: `TGT-${String(idx + 1).padStart(2, "0")}`,
      asset_code: item.asset_code,
      label: item.label || item.asset_code,
      category: item.category?.trim() || "地面装备",
      center_xyz: [round3(cx), round3(cy), round3(cz)],
      base_xyz: [round3(cx), round3(minY), round3(cz)],
      bbox_size: [round3(dx), round3(dy), round3(dz)],
      world_min: [round3(minX), round3(minY), round3(minZ)],
      world_max: [round3(maxX), round3(maxY), round3(maxZ)],
      yaw_deg,
      geo: worldToSimulatedGeo(cx, cy, cz),
    };
  });
}
