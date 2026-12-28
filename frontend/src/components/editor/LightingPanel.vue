<script setup lang="ts">
import { computed } from "vue";
import type { LightingPresetId, SceneLightingState, WeatherKind } from "../../api/scene3d";
import type { LightingMode, WorkspaceRoute } from "../../types/workspace";
import { LIGHTING_PRESETS, precipitationPatch, resolveAtmosphere } from "../../utils/atmosphere";

const props = defineProps<{
  route: WorkspaceRoute;
  projectedPbr?: boolean;
  lighting: SceneLightingState;
  lightingMode: LightingMode;
  detailDressingEnabled: boolean;
  ambientMotionEnabled: boolean;
}>();

const emit = defineEmits<{
  preset: [preset: LightingPresetId];
  updateLighting: [patch: Partial<SceneLightingState>];
  setLightingMode: [mode: LightingMode];
  toggleDetailDressing: [];
  toggleAmbientMotion: [];
}>();

const fogDensity = computed(() => Math.min(1, Math.max(0, props.lighting.fog_density ?? 0.25)));
const fogOff = computed(() => fogDensity.value <= 0.005);
const weather = computed<WeatherKind>(() => props.lighting.weather ?? "clear");
const rainIntensity = computed(() => Math.min(1, Math.max(0, props.lighting.rain_intensity ?? 0)));
const wetness = computed(() => Math.min(1, Math.max(0, props.lighting.wetness ?? 0)));
const nightMode = computed(() => Boolean(props.lighting.night_mode));
const bloomStrength = computed(() => Math.min(1, Math.max(0, props.lighting.bloom_strength ?? 0)));
const sky = computed(() => resolveAtmosphere(props.lighting));
const presets: [LightingPresetId, string][] = [
  ["day", "晴昼"], ["sunset", "日落"], ["overcast", "阴天"],
  ["rain", "雨天湿地"], ["snow", "雪天积雪"], ["night", "夜景灯光"],
];
const selectedPreset = computed(() => presets.find(([id]) =>
  Object.entries(LIGHTING_PRESETS[id]).every(([key, value]) =>
    value === props.lighting[key as keyof SceneLightingState]))?.[0]);

function onRange(key: keyof SceneLightingState, event: Event): void {
  const val = (event.target as HTMLInputElement).valueAsNumber;
  if (Number.isFinite(val)) emit("updateLighting", { [key]: val });
}

function toggleFog(): void {
  emit("updateLighting", { fog_density: fogOff.value ? 0.25 : 0 });
}

function selectWeather(kind: WeatherKind): void {
  emit("updateLighting", precipitationPatch(props.lighting, kind));
}

let daylight: Partial<SceneLightingState> | undefined;
function selectPreset(id: LightingPresetId): void {
  daylight = undefined;
  emit("preset", id);
}

function toggleNightMode(): void {
  const next = !nightMode.value;
  const { azimuth, elevation, intensity, temperature, ambient, bloom_strength } = props.lighting;
  if (next) daylight = { azimuth, elevation, intensity, temperature, ambient, bloom_strength };
  const target = next ? LIGHTING_PRESETS.night : (daylight ?? LIGHTING_PRESETS.day);
  emit("updateLighting", {
    night_mode: next, azimuth: target.azimuth, elevation: target.elevation, intensity: target.intensity,
    temperature: target.temperature, ambient: target.ambient, bloom_strength: target.bloom_strength ?? 0,
  });
  if (!next) daylight = undefined;
}
</script>

<template>
  <section class="light-block">
    <h3 class="mono">光照与天气</h3>
    <p class="hint">
      {{
        projectedPbr && lightingMode === "match_object"
          ? "原图可见区域保留照片光影，侧面和背面使用模型材质。切换光照预设可为全场景重新打光。"
          : route === "calibrated" && lightingMode === "match_object"
          ? "当前保留参考照片原光影，太阳方向仅作用于新放入的装备。"
          : route === "3dgs" && lightingMode === "splat_hybrid"
            ? "3DGS 高斯背景保持原采光，放置装备按太阳方向投射实时阴影。"
            : "云量影响直射光、阴影和天空反射。停雨雪后可保留湿地和积雪。"
      }}
    </p>

    <div class="mode-row" role="group" aria-label="光照与天气预设">
      <button v-for="[id, label] in presets" :key="id" type="button"
        :class="{ active: selectedPreset === id }" :aria-pressed="selectedPreset === id"
        @click="selectPreset(id)">{{ label }}</button>
    </div>

    <div v-if="route === 'calibrated' || projectedPbr" class="mode-row two" role="group" aria-label="照片光照策略">
      <button
        type="button"
        :class="{ active: lightingMode === 'match_object' }"
        @click="emit('setLightingMode', 'match_object')"
      >
        保留原图光影
      </button>
      <button
        type="button"
        :class="{ active: lightingMode === 'relight_all' }"
        @click="emit('setLightingMode', 'relight_all')"
      >
        全场景重光照
      </button>
    </div>

    <div class="sliders">
      <label class="slider-row">
        <span>{{ nightMode ? "月光方位" : "太阳方位" }}</span>
        <input :value="lighting.azimuth" type="range" min="0" max="360" @input="onRange('azimuth', $event)" />
        <em class="mono">{{ lighting.azimuth }}°</em>
      </label>
      <label class="slider-row">
        <span>{{ nightMode ? "月光高度" : "太阳高度" }}</span>
        <input :value="lighting.elevation" type="range" min="5" max="85" @input="onRange('elevation', $event)" />
        <em class="mono">{{ lighting.elevation }}°</em>
      </label>
      <label class="slider-row">
        <span>光照强度</span>
        <input :value="lighting.intensity" type="range" min="0" max="6" step="0.05" @input="onRange('intensity', $event)" />
        <em class="mono">{{ lighting.intensity.toFixed(2) }}</em>
      </label>
      <label class="slider-row">
        <span>环境补光</span>
        <input :value="lighting.ambient" type="range" min="0" max="1.5" step="0.01" @input="onRange('ambient', $event)" />
        <em class="mono">{{ lighting.ambient.toFixed(2) }}</em>
      </label>
      <label class="slider-row">
        <span>{{ nightMode ? "月光色温" : "太阳色温" }}</span>
        <input :value="lighting.temperature" type="range" min="2800" max="9000" step="50" @input="onRange('temperature', $event)" />
        <em class="mono">{{ lighting.temperature }}K</em>
      </label>
      <label class="slider-row">
        <span>云量</span>
        <input :value="sky.cover" type="range" min="0" max="1" step="0.01" @input="onRange('cloud_cover', $event)" />
        <em class="mono">{{ Math.round(sky.cover * 100) }}%</em>
      </label>
      <label class="slider-row">
        <span>雾浓度</span>
        <input :value="fogDensity" type="range" min="0" max="1" step="0.01" @input="onRange('fog_density', $event)" />
        <em class="mono">{{ fogOff ? "关闭" : `${Math.round(fogDensity * 100)}%` }}</em>
      </label>
    </div>

    <div class="mode-row two">
      <button type="button" :class="{ active: fogOff }" @click="toggleFog">
        {{ fogOff ? "已关闭雾效（点击恢复）" : "关闭雾效" }}
      </button>
      <button type="button" :disabled="fogOff" @click="emit('updateLighting', { fog_density: 0.25 })">
        默认自适应
      </button>
    </div>

    <div class="weather-divider" />
    <h3 class="mono">降水与地表</h3>

    <div class="mode-row" role="group" aria-label="降水天气">
      <button type="button" :class="{ active: weather === 'clear' }" @click="selectWeather('clear')">无降水</button>
      <button type="button" :class="{ active: weather === 'rain' }" @click="selectWeather('rain')">降雨</button>
      <button type="button" :class="{ active: weather === 'snow' }" @click="selectWeather('snow')">降雪</button>
    </div>

    <div class="mode-row one">
      <button type="button" :class="{ active: nightMode }" @click="toggleNightMode">
        {{ nightMode ? "切回日间" : "切到夜间" }}
      </button>
    </div>

    <div class="sliders">
      <label class="slider-row">
        <span>雨雪强度</span>
        <input :value="rainIntensity" type="range" min="0" max="1" step="0.01" :disabled="weather === 'clear'" @input="onRange('rain_intensity', $event)" />
        <em class="mono">{{ Math.round(rainIntensity * 100) }}%</em>
      </label>
      <label class="slider-row">
        <span>路面湿润</span>
        <input :value="wetness" type="range" min="0" max="1" step="0.01" @input="onRange('wetness', $event)" />
        <em class="mono">{{ Math.round(wetness * 100) }}%</em>
      </label>
      <label class="slider-row">
        <span>积雪覆盖</span>
        <input :value="sky.snowCover" type="range" min="0" max="1" step="0.01" @input="onRange('snow_cover', $event)" />
        <em class="mono">{{ Math.round(sky.snowCover * 100) }}%</em>
      </label>
      <label class="slider-row">
        <span>高光辉光</span>
        <input :value="bloomStrength" type="range" min="0" max="1" step="0.01" @input="onRange('bloom_strength', $event)" />
        <em class="mono">{{ Math.round(bloomStrength * 100) }}%</em>
      </label>
    </div>

    <div class="weather-divider" />
    <h3 class="mono">场景微细节与环境动效</h3>
    <div class="mode-row two" role="group" aria-label="场景微细节控制">
      <button type="button" :class="{ active: detailDressingEnabled }" @click="emit('toggleDetailDressing')">
        {{ detailDressingEnabled ? "街景微细节：开" : "街景微细节：关" }}
      </button>
      <button
        type="button"
        :class="{ active: detailDressingEnabled && ambientMotionEnabled }"
        :disabled="!detailDressingEnabled"
        @click="emit('toggleAmbientMotion')"
      >
        {{ ambientMotionEnabled ? "车流飞鸟微动：开" : "车流飞鸟微动：关" }}
      </button>
    </div>
  </section>
</template>

<style scoped>
.light-block {
  display: grid;
  gap: 14px;
}

.light-block h3 {
  margin: 0;
  font-size: 10px;
  letter-spacing: 0.14em;
  color: var(--text-muted);
}

.hint {
  margin: 0;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--text-muted);
}

.mode-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
}

.mode-row.two {
  grid-template-columns: repeat(2, 1fr);
}

.mode-row.one {
  grid-template-columns: 1fr;
}

.weather-divider {
  border-top: 1px solid var(--line);
  margin-top: 2px;
}

.mode-row button {
  padding: 7px 6px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 12px;
  cursor: pointer;
}

.mode-row button:hover {
  border-color: var(--amber);
  color: var(--text-primary);
}

.mode-row button.active {
  border-color: var(--signal);
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 600;
}

.sliders {
  display: grid;
  gap: 12px;
  padding-top: 4px;
}

.slider-row {
  display: grid;
  grid-template-columns: 62px minmax(0, 1fr) 48px;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--text-secondary);
}

.slider-row input {
  width: 100%;
  accent-color: var(--signal);
}

.slider-row em {
  font-style: normal;
  font-size: 11px;
  text-align: right;
  color: var(--text-muted);
}
</style>
