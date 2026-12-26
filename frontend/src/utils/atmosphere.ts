import * as THREE from "three";
import type { LightingPresetId, SceneLightingState, WeatherKind } from "../api/scene3d";

// The slider values describe the light above the clouds. Derive the light
// reaching the scene, the sky seen in reflections and the haze together.
const dry = {
  weather: "clear" as const, rain_intensity: 0, wetness: 0,
  snow_cover: 0, night_mode: false, bloom_strength: 0,
};
export const LIGHTING_PRESETS: Record<LightingPresetId, SceneLightingState> = {
  day: {
    ...dry, azimuth: 15, elevation: 35, intensity: 4.65, ambient: .15,
    temperature: 5550, cloud_cover: .23, fog_density: .15,
  },
  sunset: {
    ...dry, azimuth: 304, elevation: 11, intensity: 4.05, ambient: .15,
    temperature: 3050, cloud_cover: .34, fog_density: .27, bloom_strength: .11,
  },
  overcast: {
    ...dry, azimuth: 130, elevation: 52, intensity: 2.2, ambient: .46,
    temperature: 6600, cloud_cover: .96, fog_density: .27,
  },
  rain: {
    ...dry, azimuth: 145, elevation: 45, intensity: 1.4, ambient: .35,
    temperature: 7100, cloud_cover: .97, fog_density: .47,
    weather: "rain", rain_intensity: .72, wetness: .86,
  },
  snow: {
    ...dry, azimuth: 125, elevation: 30, intensity: 2.1, ambient: .36,
    temperature: 6650, cloud_cover: .89, fog_density: .44,
    weather: "snow", rain_intensity: .64, snow_cover: .75,
  },
  night: {
    ...dry, azimuth: 215, elevation: 34, intensity: .55, ambient: .16,
    temperature: 8200, cloud_cover: .26, fog_density: .27,
    night_mode: true, bloom_strength: .26,
  },
};

const { clamp, lerp, smoothstep, degToRad } = THREE.MathUtils;
const unit = (n: number) => Number.isFinite(n) ? clamp(n, 0, 1) : 0;

export function withWeatherDefaults(state: SceneLightingState): SceneLightingState {
  // Old sessions used low direct intensity and high ambient for overcast.
  const storm = state.weather === "rain" || state.weather === "snow";
  const covered = !state.night_mode && state.intensity <= 1.3 && state.ambient >= .3;
  const preset = Object.values(LIGHTING_PRESETS).find(p =>
    p.elevation === state.elevation && p.intensity === state.intensity && p.weather === state.weather);
  return {
    ...state,
    cloud_cover: unit(state.cloud_cover ?? preset?.cloud_cover ?? (storm || covered ? .94 : .2)),
    snow_cover: unit(state.snow_cover ?? preset?.snow_cover ?? (state.weather === "snow" ? .65 : 0)),
  };
}

export function precipitationPatch(current: SceneLightingState, weather: WeatherKind): Partial<SceneLightingState> {
  if (weather === "clear") return { weather, rain_intensity: 0 };
  const state = withWeatherDefaults(current);
  const rain = weather === "rain";
  const intensity = unit(state.rain_intensity ?? 0);
  return {
    weather, rain_intensity: intensity > .05 ? intensity : rain ? .65 : .6,
    wetness: rain ? Math.max(.7, state.wetness ?? 0) : 0,
    snow_cover: rain ? 0 : Math.max(.55, state.snow_cover!),
    cloud_cover: Math.max(rain ? .86 : .81, state.cloud_cover!),
  };
}

export function lightingFromLink(name?: string): SceneLightingState | undefined {
  if (name === "rain-night") return { ...LIGHTING_PRESETS.night, ...precipitationPatch(LIGHTING_PRESETS.night, "rain") };
  if (!name || !Object.prototype.hasOwnProperty.call(LIGHTING_PRESETS, name)) return undefined;
  return { ...LIGHTING_PRESETS[name as LightingPresetId] };
}

function sunColour(kelvin: number): THREE.Color {
  const t = clamp(kelvin, 1800, 12000) / 100;
  const r = t <= 66 ? 255 : 329.6987 * Math.pow(t - 60, -.1332);
  const g = t <= 66 ? 99.4708 * Math.log(t) - 161.1196 : 288.1222 * Math.pow(t - 60, -.0755);
  const b = t >= 66 ? 255 : t <= 19 ? 0 : 138.5177 * Math.log(t - 10) - 305.0448;
  return new THREE.Color().setRGB(unit(r / 255), unit(g / 255), unit(b / 255), THREE.SRGBColorSpace);
}

export function resolveAtmosphere(input: SceneLightingState) {
  const state = withWeatherDefaults(input);
  const night = Boolean(state.night_mode);
  const rain = state.weather === "rain" ? unit(state.rain_intensity ?? 0) : 0;
  const snow = state.weather === "snow" ? unit(state.rain_intensity ?? 0) : 0;
  const cover = state.cloud_cover!;
  const opaque = smoothstep(cover, .14, .99);
  const lowSun = 1 - smoothstep(state.elevation, 5, 29);
  const dusk = night ? 0 : lowSun * (1 - .93 * opaque);
  const az = degToRad(state.azimuth);
  const el = degToRad(state.elevation);
  const direction = new THREE.Vector3(Math.cos(az) * Math.cos(el), Math.sin(el), Math.sin(az) * Math.cos(el));
  const sun = sunColour(state.temperature);
  if (night) sun.lerp(new THREE.Color(0x799fdc), .58);
  const direct = night ? .41 * Math.sqrt(Math.max(0, state.intensity)) : state.intensity;
  const ambient = night ? .14 * Math.sqrt(Math.max(0, state.ambient)) : state.ambient;
  const storm = rain * .85 + snow * .33;
  const zenith = night
    ? new THREE.Color(.007, .015, .043)
    : new THREE.Color(.054, .285, .86).lerp(new THREE.Color(.05, .11, .32), dusk)
      .lerp(new THREE.Color(.46, .55, .66), opaque);
  const horizon = night
    ? new THREE.Color(.035, .052, .088)
    : new THREE.Color(1.15, 1.48, 1.86).lerp(new THREE.Color(1.48, .63, .25), dusk)
      .lerp(new THREE.Color(1.05, 1.17, 1.29), opaque);
  const haze = horizon.clone().multiplyScalar(night ? .69 : .43 - storm * .12);
  const ground = night ? new THREE.Color(.009, .012, .018) :
    new THREE.Color(.19, .17, .135).lerp(new THREE.Color(.095, .084, .09), dusk)
      .lerp(new THREE.Color(.49, .56, .64), state.snow_cover! * .83);
  const skyScale = 1 - .49 * storm;
  zenith.multiplyScalar(skyScale);
  horizon.multiplyScalar(skyScale);
  haze.multiplyScalar(skyScale);
  return {
    night, rain, snow, dusk, cover, direction, sun, zenith, horizon, ground, haze,
    wet: unit(state.wetness ?? 0), snowCover: state.snow_cover!,
    density: unit(state.fog_density ?? .25),
    direct: direct * (1 - .91 * opaque),
    ambient: ambient * .5,
    hemi: ambient * (1.25 + .38 * opaque) + (night ? .02 : .1 + dusk * .14),
    skyFill: night ? new THREE.Color(0x93b5de) :
      new THREE.Color(0xaccbf5).lerp(new THREE.Color(0xa2afe3), dusk).lerp(new THREE.Color(0xe5edf6), opaque),
    bounce: night ? new THREE.Color(0x4b4751) :
      new THREE.Color(0x917960).lerp(new THREE.Color(0xbad1dd), state.snow_cover!),
    environment: night ? .44 : (.27 + opaque * .29 - dusk * .055) * (1 - .18 * storm),
    exposure: night ? 1.04 : 1.15 - .21 * opaque + .11 * dusk + state.snow_cover! * .16,
    shadowRadius: 1.05 + 2.8 * opaque + .45 * lowSun,
    shadowStrength: .98 - .38 * opaque,
  };
}

export type Atmosphere = ReturnType<typeof resolveAtmosphere>;

/** Keep haze depth in metres at street level. At survey altitude the camera
 * is above most of the aerosol layer, not inside hundreds of metres of fog. */
export function fogRange(density: number, altitude: number) {
  if (density <= .005) return null;
  const high = Math.max(0, altitude);
  const near = 4 + high * (1.22 - .27 * density);
  const span = (268 / Math.pow(density, .55) - 118 * density) * (1 + Math.max(0, high - 50) * .0018);
  return { near, far: near + span };
}
