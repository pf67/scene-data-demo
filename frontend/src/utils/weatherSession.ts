import type { SceneLightingState, SceneSessionState } from "../api/scene3d";

type Saved = Pick<SceneSessionState, "id" | "lighting" | "updated_at">;
type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const fields = ["cloud_cover", "snow_cover", "fog_density", "wetness", "bloom_strength", "rain_intensity"] as const;
const key = (id: string) => "scene.weather.v1." + id;

// A running, older API may discard new fields on save. Keep only missing
// weather values for the exact revision it returned. The server always wins.
function missing(saved: Saved, source: Partial<SceneLightingState>) {
  const values: Partial<SceneLightingState> = {};
  for (const name of fields) {
    const value = source[name];
    if (saved.lighting[name] == null && typeof value === "number" && Number.isFinite(value)) {
      values[name] = Math.min(1, Math.max(0, value));
    }
  }
  if (saved.lighting.night_mode == null && typeof source.night_mode === "boolean") values.night_mode = source.night_mode;
  if (saved.lighting.weather == null && (source.weather === "rain" || source.weather === "snow" || source.weather === "clear")) {
    values.weather = source.weather;
  }
  return values;
}

export function rememberWeather(saved: Saved, requested: SceneLightingState, storage?: Store) {
  const values = missing(saved, requested);
  const requiresCache = Object.keys(values).length > 0;
  try {
    const store = storage ?? window.localStorage;
    if (requiresCache && saved.updated_at) {
      store.setItem(key(saved.id), JSON.stringify({ revision: saved.updated_at, values }));
      return "browser";
    }
    store.removeItem(key(saved.id));
  } catch {
    // Browser storage is optional. Do not turn a successful save into an error.
  }
  return requiresCache ? "incomplete" : "server";
}

export function restoreWeather(saved: Saved, storage?: Store): SceneLightingState {
  if (!saved.updated_at) return saved.lighting;
  try {
    const record = JSON.parse((storage ?? window.localStorage).getItem(key(saved.id)) ?? "null");
    if (record?.revision === saved.updated_at && record.values) {
      return { ...saved.lighting, ...missing(saved, record.values) };
    }
  } catch {
    // Ignore disabled storage or invalid local data.
  }
  return saved.lighting;
}
