/** Pure-TS geospatial transforms (WGS-84 / GCJ-02), threat classification, and 2D SITREP bounds. */

import type { ReconStrategy, TargetGeoCoord } from "./types";

export type TacticalMapStyle = "tactical_dark" | "topo_olive" | "ortho_ground";
export type GeoDatumMode = "wgs84" | "gcj02";

export type TacticalMapRoad = {
  points: Array<[number, number]>;
  widthM: number;
};

export type TacticalMapBuilding = {
  x: number;
  z: number;
  hw: number;
  hd: number;
  rot: number;
};

export type TacticalMapFlightPoint = {
  x: number;
  z: number;
  y: number;
  locked: boolean;
};

export type TacticalMapTarget = {
  id: string;
  callsign: string;
  asset_code: string;
  label: string;
  category: string;
  x: number;
  z: number;
  yaw_deg: number;
  geo: TargetGeoCoord;
  discovered: boolean;
  locked: boolean;
  first_detected_sec: number | null;
  min_slant_range_m: number | null;
  max_confidence: number | null;
  threatRadiusM: number;
  threatKind: "radar" | "sam" | "none";
};

export type TacticalMapSnapshot = {
  title: string;
  sceneLabel: string;
  strategy: ReconStrategy;
  mode: "live" | "completed_live" | "report";
  timestampIso: string;
  durationSec: number;
  totalDistanceM: number;
  minClearanceM: number;
  roads: TacticalMapRoad[];
  buildings: TacticalMapBuilding[];
  plannedPath: Array<[number, number]>;
  flownPath: TacticalMapFlightPoint[];
  uavPose: {
    x: number;
    z: number;
    y: number;
    headingDeg: number;
    frustumPoly: Array<[number, number]>;
  } | null;
  targets: TacticalMapTarget[];
};

const KRASOVSKY_A = 6378245.0;
const KRASOVSKY_EE = 0.00669342162296594323;

export function isOutOfChina(lat: number, lon: number): boolean {
  return lon < 72.004 || lon > 137.8347 || lat < 0.8293 || lat > 55.8271;
}

function transformLat(x: number, y: number): number {
  let ret =
    -100.0 +
    2.0 * x +
    3.0 * y +
    0.2 * y * y +
    0.1 * x * y +
    0.2 * Math.sqrt(Math.abs(x));
  ret += ((20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0) / 3.0;
  ret += ((20.0 * Math.sin(y * Math.PI) + 40.0 * Math.sin((y / 3.0) * Math.PI)) * 2.0) / 3.0;
  ret += ((160.0 * Math.sin((y / 12.0) * Math.PI) + 320.0 * Math.sin((y * Math.PI) / 30.0)) * 2.0) / 3.0;
  return ret;
}

function transformLon(x: number, y: number): number {
  let ret =
    300.0 +
    x +
    2.0 * y +
    0.1 * x * x +
    0.1 * x * y +
    0.1 * Math.sqrt(Math.abs(x));
  ret += ((20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0) / 3.0;
  ret += ((20.0 * Math.sin(x * Math.PI) + 40.0 * Math.sin((x / 3.0) * Math.PI)) * 2.0) / 3.0;
  ret += ((150.0 * Math.sin((x / 12.0) * Math.PI) + 300.0 * Math.sin((x / 30.0) * Math.PI)) * 2.0) / 3.0;
  return ret;
}

/** Convert WGS-84 latitude/longitude into GCJ-02 coordinates. */
export function wgs84ToGcj02(lat: number, lon: number): { lat: number; lon: number } {
  if (isOutOfChina(lat, lon)) return { lat, lon };
  let dLat = transformLat(lon - 105.0, lat - 35.0);
  let dLon = transformLon(lon - 105.0, lat - 35.0);
  const radLat = (lat / 180.0) * Math.PI;
  let magic = Math.sin(radLat);
  magic = 1 - KRASOVSKY_EE * magic * magic;
  const sqrtMagic = Math.sqrt(magic);
  dLat = (dLat * 180.0) / (((KRASOVSKY_A * (1 - KRASOVSKY_EE)) / (magic * sqrtMagic)) * Math.PI);
  dLon = (dLon * 180.0) / ((KRASOVSKY_A / sqrtMagic) * Math.cos(radLat) * Math.PI);
  return {
    lat: Math.round((lat + dLat) * 1e6) / 1e6,
    lon: Math.round((lon + dLon) * 1e6) / 1e6,
  };
}

/** Convert GCJ-02 coordinates back to WGS-84 via single-step analytical offset inversion. */
export function gcj02ToWgs84(lat: number, lon: number): { lat: number; lon: number } {
  if (isOutOfChina(lat, lon)) return { lat, lon };
  const shifted = wgs84ToGcj02(lat, lon);
  return {
    lat: Math.round((lat * 2 - shifted.lat) * 1e6) / 1e6,
    lon: Math.round((lon * 2 - shifted.lon) * 1e6) / 1e6,
  };
}

export function formatCoordPair(lat: number, lon: number, datum: GeoDatumMode): string {
  const coord = datum === "gcj02" ? wgs84ToGcj02(lat, lon) : { lat, lon };
  const ns = coord.lat >= 0 ? "N" : "S";
  const ew = coord.lon >= 0 ? "E" : "W";
  return `${Math.abs(coord.lat).toFixed(5)}°${ns}, ${Math.abs(coord.lon).toFixed(5)}°${ew}`;
}

export function classifyTargetThreat(
  assetCode: string,
  category: string,
  label: string,
): { threatKind: "radar" | "sam" | "none"; threatRadiusM: number } {
  const text = `${assetCode} ${category} ${label}`;
  if (/radar|雷达/i.test(text)) {
    return { threatKind: "radar", threatRadiusM: 24 };
  }
  if (/sam|missile|防空|导弹/i.test(text)) {
    return { threatKind: "sam", threatRadiusM: 20 };
  }
  return { threatKind: "none", threatRadiusM: 0 };
}

export function computeTacticalMapBounds(snapshot: TacticalMapSnapshot): {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  centerX: number;
  centerZ: number;
  spanM: number;
} {
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  const expand = (x: number, z: number, pad = 0) => {
    if (!Number.isFinite(x) || !Number.isFinite(z)) return;
    if (x - pad < minX) minX = x - pad;
    if (x + pad > maxX) maxX = x + pad;
    if (z - pad < minZ) minZ = z - pad;
    if (z + pad > maxZ) maxZ = z + pad;
  };

  for (const t of snapshot.targets) expand(t.x, t.z, Math.max(8, t.threatRadiusM * 0.45));
  for (const b of snapshot.buildings) expand(b.x, b.z, Math.max(b.hw, b.hd));
  for (const r of snapshot.roads) {
    for (const [rx, rz] of r.points) expand(rx, rz, r.widthM * 0.5);
  }
  for (const [px, pz] of snapshot.plannedPath) expand(px, pz, 4);
  for (const fp of snapshot.flownPath) expand(fp.x, fp.z, 4);
  if (snapshot.uavPose) expand(snapshot.uavPose.x, snapshot.uavPose.z, 6);

  if (!Number.isFinite(minX)) {
    return { minX: -60, maxX: 60, minZ: -60, maxZ: 60, centerX: 0, centerZ: 0, spanM: 120 };
  }

  const margin = 18;
  minX -= margin;
  maxX += margin;
  minZ -= margin;
  maxZ += margin;

  const centerX = (minX + maxX) * 0.5;
  const centerZ = (minZ + maxZ) * 0.5;
  const spanM = Math.max(90, maxX - minX, maxZ - minZ);
  return { minX, maxX, minZ, maxZ, centerX, centerZ, spanM };
}
