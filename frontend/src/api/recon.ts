import { getJson, postJson } from "./http";
import type {
  ReconCameraRigPayload,
  ReconMissionConfig,
  ReconMissionReport,
  ReconTargetDiscoveryRecord,
  TargetRegistryEntry,
} from "../recon/types";

type ApiEnvelope<T> = {
  data: T;
  message: string;
  status: number;
};

export async function syncReconTargets(payload: {
  scene_code: string;
  scene_label: string;
  target_registry: TargetRegistryEntry[];
}): Promise<{ scene_code: string; scene_label: string; target_registry: TargetRegistryEntry[]; updated_at: string }> {
  const res = await postJson<
    ApiEnvelope<{ scene_code: string; scene_label: string; target_registry: TargetRegistryEntry[]; updated_at: string }>
  >("/api/recon/targets/sync", payload);
  return res.data;
}

export async function createReconMission(payload: {
  scene_code: string;
  scene_label: string;
  width: number;
  height: number;
  fps: number;
  config: ReconMissionConfig;
  target_registry: TargetRegistryEntry[];
}): Promise<{ mission_id: string }> {
  const res = await postJson<ApiEnvelope<{ mission_id: string }>>("/api/recon/missions", payload);
  return res.data;
}

export async function uploadReconFrameBatch(
  missionId: string,
  frames: Array<{
    index: number;
    fpv_base64?: string;
    fpv_raw_base64?: string;
    fpv_hud_base64?: string;
    tpv_base64: string;
  }>,
): Promise<{ mission_id: string; frame_count: number; has_clean_plate?: boolean }> {
  const res = await postJson<ApiEnvelope<{ mission_id: string; frame_count: number; has_clean_plate?: boolean }>>(
    `/api/recon/missions/${encodeURIComponent(missionId)}/frames`,
    { frames },
  );
  return res.data;
}

export async function synthesizeReconMission(
  missionId: string,
  payload: {
    discoveries: ReconTargetDiscoveryRecord[];
    min_clearance_m: number;
    total_distance_m: number;
    used_fallback_pass: boolean;
    camera_rig?: ReconCameraRigPayload;
  },
): Promise<ReconMissionReport> {
  const res = await postJson<ApiEnvelope<ReconMissionReport>>(
    `/api/recon/missions/${encodeURIComponent(missionId)}/synthesize`,
    payload,
  );
  return res.data;
}

export async function listReconMissions(): Promise<ReconMissionReport[]> {
  const res = await getJson<ApiEnvelope<{ missions: ReconMissionReport[] }>>("/api/recon/missions");
  return res.data?.missions ?? [];
}
