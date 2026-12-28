<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { Download, Plus, Sparkles } from "../icons";
import type { LiveReconTelemetry, LiveReconViewMode, ReconProgressUpdate } from "../../recon/reconSceneViz";
import { renderTacticalSituationMap, type TacticalMapHitItem } from "../../recon/tacticalMapCanvas";
import type { GeoDatumMode, TacticalMapSnapshot, TacticalMapStyle } from "../../recon/tacticalMapGeo";
import {
  computeOpticalZoomRatio,
  type ReconExportLayout,
  type ReconMissionConfig,
  type ReconMissionReport,
  type ReconStrategy,
  type ReconVideoVariant,
  type TargetRegistryEntry,
} from "../../recon/types";

const props = defineProps<{
  targets: TargetRegistryEntry[];
  selectedTargetId: string;
  config: ReconMissionConfig;
  running: boolean;
  progress: ReconProgressUpdate | null;
  liveState: LiveReconTelemetry | null;
  tacticalSnapshot: TacticalMapSnapshot | null;
  tacticalOrthoCanvas: HTMLCanvasElement | null;
  tacticalOrthoExtentM: number;
  errorMessage: string;
  report: ReconMissionReport | null;
  missions: ReconMissionReport[];
  deployBusy: boolean;
}>();

const emit = defineEmits<{
  updateConfig: [patch: Partial<ReconMissionConfig>];
  focusTarget: [id: string];
  quickDeploy: [];
  startLiveRecon: [];
  stopLiveRecon: [];
  toggleLivePause: [];
  setLiveSpeed: [speed: 1 | 2 | 4];
  setLiveView: [mode: LiveReconViewMode];
  openTacticalMap: [];
  startMission: [];
  cancelMission: [];
  selectMission: [missionId: string];
}>();

const mapCanvasRef = ref<HTMLCanvasElement | null>(null);
const miniMapStyle = ref<TacticalMapStyle>("tactical_dark");
const miniDatum = ref<GeoDatumMode>("wgs84");
let miniHitItems: TacticalMapHitItem[] = [];

function drawMiniTacticalMap(): void {
  const snap = props.tacticalSnapshot;
  const el = mapCanvasRef.value;
  if (!snap || !el) return;
  const w = Math.max(240, el.clientWidth || 300);
  const h = 210;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (el.width !== Math.round(w * dpr) || el.height !== Math.round(h * dpr)) {
    el.width = Math.round(w * dpr);
    el.height = Math.round(h * dpr);
  }
  const ctx = el.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  miniHitItems = renderTacticalSituationMap(ctx, w, h, snap, {
    style: miniMapStyle.value,
    datum: miniDatum.value,
    selectedTargetId: props.selectedTargetId,
    orthoImage: props.tacticalOrthoCanvas,
    orthoExtentM: props.tacticalOrthoExtentM,
    showLegend: false,
    compact: true,
  });
}

function onMiniMapClick(event: MouseEvent): void {
  const el = mapCanvasRef.value;
  if (!el) return;
  const rect = el.getBoundingClientRect();
  const lx = event.clientX - rect.left;
  const ly = event.clientY - rect.top;
  let best: TacticalMapHitItem | null = null;
  let bestDist = Infinity;
  for (const h of miniHitItems) {
    const d = Math.hypot(lx - h.screenX, ly - h.screenY);
    if (d <= h.radiusPx && d < bestDist) {
      bestDist = d;
      best = h;
    }
  }
  if (best) emit("focusTarget", best.id);
}

function downloadMiniTacticalPng(): void {
  if (!props.tacticalSnapshot) return;
  const out = document.createElement("canvas");
  out.width = 1600;
  out.height = 1000;
  const ctx = out.getContext("2d");
  if (!ctx) return;
  renderTacticalSituationMap(ctx, 1600, 1000, props.tacticalSnapshot, {
    style: miniMapStyle.value,
    datum: miniDatum.value,
    selectedTargetId: props.selectedTargetId,
    orthoImage: props.tacticalOrthoCanvas,
    orthoExtentM: props.tacticalOrthoExtentM,
    showLegend: true,
    compact: false,
  });
  const link = document.createElement("a");
  link.href = out.toDataURL("image/png");
  link.download = `tactical_sitrep_${miniDatum.value}_${Date.now()}.png`;
  link.click();
}

watch(
  () => [props.tacticalSnapshot, miniMapStyle.value, miniDatum.value, props.selectedTargetId, props.tacticalOrthoCanvas] as const,
  () => {
    requestAnimationFrame(drawMiniTacticalMap);
  },
  { flush: "post", immediate: true },
);

const controlsLocked = computed(() => props.running || Boolean(props.liveState?.active));
const liveProgressPercent = computed(() => {
  if (!props.liveState?.totalFrames) return 0;
  return Math.min(100, Math.round((props.liveState.frame / props.liveState.totalFrames) * 100));
});

const previewVariant = ref<ReconVideoVariant>(props.config.exportLayout || "composite_pip");

watch(
  () => props.report?.mission_id,
  () => {
    if (props.report) {
      previewVariant.value = props.report.export_layout || props.config.exportLayout || "composite_pip";
    }
  },
);

const zoomRatio = computed(() => computeOpticalZoomRatio(props.config.fovWide, props.config.fovZoom));

const progressPercent = computed(() => {
  if (!props.progress || !props.progress.totalFrames) return 0;
  return Math.min(100, Math.round((props.progress.frame / props.progress.totalFrames) * 100));
});

const activeVideoUrl = computed(() => {
  if (!props.report) return "";
  return props.report.video_urls[previewVariant.value] || props.report.video_urls.composite_pip;
});

const baseVariants = computed<Array<{ key: ReconVideoVariant; label: string }>>(() => {
  const list: Array<{ key: ReconVideoVariant; label: string }> = [
    { key: "composite_pip", label: "第三视角+画中画" },
    { key: "pod_fpv", label: "吊舱第一视角" },
    { key: "global_tpv", label: "全局第三视角" },
  ];
  if (props.report?.video_urls?.raw_fpv) {
    list.push({ key: "raw_fpv", label: "纯净底片" });
  }
  return list;
});

function setStrategy(strategy: ReconStrategy): void {
  emit("updateConfig", { strategy });
}

function setLayout(exportLayout: ReconExportLayout): void {
  previewVariant.value = exportLayout;
  emit("updateConfig", { exportLayout });
}

function onHistoryChange(event: Event): void {
  const id = (event.target as HTMLSelectElement).value;
  if (id) emit("selectMission", id);
}
</script>

<template>
  <div class="recon-stack">
    <!-- 1. Scene Target Registry ("目标底册") -->
    <section class="card">
      <div class="card-head">
        <h3 class="mono">场景目标底册 ({{ targets.length }})</h3>
        <button
          type="button"
          class="mini-btn"
          :disabled="running || deployBusy"
          title="在当前场景地面自动部署多辆装甲目标用于侦察演练"
          @click="emit('quickDeploy')"
        >
          <Plus :size="12" /> {{ deployBusy ? "部署中…" : "部署多目标阵地" }}
        </button>
      </div>

      <div v-if="targets.length" class="target-table">
        <button
          v-for="t in targets"
          :key="t.id"
          type="button"
          class="target-row"
          :class="{ active: t.id === selectedTargetId || t.id === config.focusTargetId }"
          @click="emit('focusTarget', t.id)"
        >
          <div class="target-top">
            <span class="callsign mono">{{ t.callsign }}</span>
            <strong class="target-name">{{ t.label }}</strong>
            <span class="cat-pill">{{ t.category }}</span>
          </div>
          <div class="target-meta mono">
            <span>坐标 ({{ t.center_xyz[0].toFixed(1) }}, {{ t.base_xyz[1].toFixed(1) }}, {{ t.center_xyz[2].toFixed(1) }})</span>
            <span>尺寸 {{ t.bbox_size[0].toFixed(1) }}×{{ t.bbox_size[1].toFixed(1) }}×{{ t.bbox_size[2].toFixed(1) }}m</span>
          </div>
        </button>
      </div>
      <p v-else class="hint">
        当前场景尚无已登记装备（场景物件与建筑不纳入目标底册）。请从「场景与装备」拖入 .glb 模型，或点击上方「部署多目标阵地」。
      </p>
    </section>

    <!-- 2. Mission Parameter Configuration -->
    <section class="card">
      <h3 class="mono">侦察任务配置</h3>

      <div class="seg-row" role="group" aria-label="侦察模式">
        <button
          type="button"
          :class="{ active: config.strategy === 'area_sweep' }"
          :disabled="controlsLocked"
          @click="setStrategy('area_sweep')"
        >
          区域覆盖搜索（之字扫描）
        </button>
        <button
          type="button"
          :class="{ active: config.strategy === 'high_approach' }"
          :disabled="controlsLocked"
          @click="setStrategy('high_approach')"
        >
          高空抵近侦察
        </button>
      </div>

      <label v-if="config.strategy === 'high_approach' && targets.length" class="field-row">
        <span>优先目标</span>
        <select
          class="select-input"
          :disabled="controlsLocked"
          :value="config.focusTargetId || ''"
          @change="emit('updateConfig', { focusTargetId: ($event.target as HTMLSelectElement).value || null })"
        >
          <option value="">自动选择首个进入视场目标</option>
          <option v-for="t in targets" :key="t.id" :value="t.id">
            {{ t.callsign }} · {{ t.label }}
          </option>
        </select>
      </label>

      <label v-if="config.strategy === 'high_approach'" class="slider-row">
        <span>进场方位</span>
        <input
          :value="config.approachAzimuthDeg"
          type="range"
          min="0"
          max="355"
          step="5"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { approachAzimuthDeg: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.approachAzimuthDeg }}°</em>
      </label>

      <label class="slider-row">
        <span>初始巡航高度</span>
        <input
          :value="config.cruiseAltitude"
          type="range"
          min="24"
          max="140"
          step="2"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { cruiseAltitude: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.cruiseAltitude }}m</em>
      </label>

      <label class="slider-row">
        <span>最小抵近高度</span>
        <input
          :value="config.minApproachAltitude"
          type="range"
          min="8"
          :max="Math.max(12, config.cruiseAltitude - 6)"
          step="1"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { minApproachAltitude: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.minApproachAltitude }}m</em>
      </label>

      <label class="slider-row">
        <span>飞行速度</span>
        <input
          :value="config.flightSpeed"
          type="range"
          min="8"
          max="36"
          step="1"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { flightSpeed: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.flightSpeed }}m/s</em>
      </label>

      <label class="slider-row">
        <span>广角视场角</span>
        <input
          :value="config.fovWide"
          type="range"
          min="40"
          max="76"
          step="1"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { fovWide: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.fovWide }}°</em>
      </label>

      <label class="slider-row">
        <span>变焦特写 FOV</span>
        <input
          :value="config.fovZoom"
          type="range"
          min="8"
          :max="Math.max(10, config.fovWide - 10)"
          step="1"
          :disabled="controlsLocked"
          @input="emit('updateConfig', { fovZoom: ($event.target as HTMLInputElement).valueAsNumber })"
        />
        <em class="mono">{{ config.fovZoom }}° ({{ zoomRatio.toFixed(1) }}×)</em>
      </label>

      <div class="field-row">
        <span>成片模式</span>
        <select
          class="select-input"
          :disabled="controlsLocked"
          :value="config.exportLayout"
          @change="setLayout(($event.target as HTMLSelectElement).value as ReconExportLayout)"
        >
          <option value="composite_pip">第三视角主画面 + 第一视角画中画</option>
          <option value="pod_fpv">吊舱第一视角（独立导出）</option>
          <option value="global_tpv">全局第三视角（独立导出）</option>
        </select>
      </div>

      <!-- 3. Standalone Live Recon Simulation vs MP4 Video Synthesis -->
      <div class="btn-row">
        <button
          v-if="!liveState?.active"
          type="button"
          class="btn live-cta"
          :disabled="running || !targets.length"
          title="不录制导出视频，直接在三维视口实时飞行侦察"
          @click="emit('startLiveRecon')"
        >
          实时模拟侦察
        </button>
        <button
          v-else
          type="button"
          class="btn danger"
          @click="emit('stopLiveRecon')"
        >
          停止实时演练
        </button>

        <button
          type="button"
          class="btn primary"
          :disabled="controlsLocked || !targets.length"
          title="逐帧渲染并合成为标准 MP4 视频文件"
          @click="emit('startMission')"
        >
          <Sparkles :size="14" /> {{ running ? "视频合成中…" : "生成侦察视频" }}
        </button>
      </div>
      <div v-if="running" class="cta-row">
        <button type="button" class="btn danger full" @click="emit('cancelMission')">
          取消当前视频任务
        </button>
      </div>

      <!-- Live Real-Time Simulation Console -->
      <div v-if="liveState?.active" class="live-console">
        <div class="progress-head mono">
          <span>{{ liveState.stageLabel }}</span>
          <span>{{ liveState.timeSec.toFixed(1) }}s · {{ liveProgressPercent }}%</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" :style="{ width: `${liveProgressPercent}%` }" />
        </div>
        <div class="stat-row mono">
          <span>高度 {{ liveState.altitudeM.toFixed(1) }}m</span>
          <span>净空 {{ liveState.clearanceM.toFixed(1) }}m</span>
          <span>变焦 {{ liveState.zoomRatio.toFixed(1) }}×</span>
        </div>

        <div class="seg-row four">
          <button type="button" class="seg-btn" :class="{ active: liveState.paused }" @click="emit('toggleLivePause')">
            {{ liveState.paused ? "继续演练" : "暂停" }}
          </button>
          <button
            v-for="spd in ([1, 2, 4] as const)"
            :key="spd"
            type="button"
            class="seg-btn mono"
            :class="{ active: liveState.speed === spd }"
            @click="emit('setLiveSpeed', spd)"
          >
            {{ spd }}×
          </button>
        </div>

        <div class="seg-row three">
          <button
            type="button"
            class="seg-btn"
            :class="{ active: liveState.viewMode === 'pip_split' }"
            @click="emit('setLiveView', 'pip_split')"
          >
            三视角+画中画
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: liveState.viewMode === 'tpv_free' }"
            @click="emit('setLiveView', 'tpv_free')"
          >
            自由第三视角
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: liveState.viewMode === 'fpv_pod' }"
            @click="emit('setLiveView', 'fpv_pod')"
          >
            吊舱第一视角
          </button>
        </div>

        <div v-if="liveState.discoveries.length" class="disc-list">
          <div v-for="d in liveState.discoveries" :key="d.target_id" class="disc-row">
            <span class="callsign mono">{{ d.callsign }}</span>
            <strong>{{ d.label }}</strong>
            <span class="mono">{{ d.first_detected_sec.toFixed(1) }}s · {{ d.min_slant_range_m.toFixed(0) }}m · {{ Math.round(d.max_confidence * 100) }}%</span>
          </div>
        </div>
      </div>

      <div v-if="running && progress" class="progress-card">
        <div class="progress-head mono">
          <span>{{ progress.stageLabel }}</span>
          <span>{{ progress.frame }}/{{ progress.totalFrames }} ({{ progressPercent }}%)</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" :style="{ width: `${progressPercent}%` }" />
        </div>
        <div v-if="progress.previewFpvDataUrl && progress.previewTpvDataUrl" class="live-thumbs">
          <figure>
            <img :src="progress.previewFpvDataUrl" alt="吊舱第一视角实时帧" />
            <figcaption class="mono">POD FPV</figcaption>
          </figure>
          <figure>
            <img :src="progress.previewTpvDataUrl" alt="全局第三视角实时帧" />
            <figcaption class="mono">GLOBAL TPV</figcaption>
          </figure>
        </div>
      </div>

      <p v-if="errorMessage" class="error-banner">{{ errorMessage }}</p>
    </section>

    <!-- 3b. 2D Tactical Situation Map (Live & Post-Recon SITREP) -->
    <section v-if="tacticalSnapshot" class="card">
      <div class="card-head">
        <h3 class="mono">2D 侦察态势地图</h3>
        <span class="mono disc-badge">
          {{ tacticalSnapshot.targets.filter((t) => t.discovered).length }}/{{ tacticalSnapshot.targets.length }} 已识别
        </span>
      </div>

      <div class="mini-map-wrap">
        <canvas ref="mapCanvasRef" class="mini-map-canvas" title="点击地图目标可在三维视口聚焦" @click="onMiniMapClick" />
      </div>

      <div class="seg-row three">
        <button type="button" :class="{ active: miniMapStyle === 'tactical_dark' }" @click="miniMapStyle = 'tactical_dark'">
          暗夜矢量
        </button>
        <button type="button" :class="{ active: miniMapStyle === 'topo_olive' }" @click="miniMapStyle = 'topo_olive'">
          等高地形
        </button>
        <button
          type="button"
          :class="{ active: miniMapStyle === 'ortho_ground' }"
          :disabled="!tacticalOrthoCanvas"
          @click="miniMapStyle = 'ortho_ground'"
        >
          正射底图
        </button>
      </div>

      <div class="btn-row three-mixed">
        <button type="button" class="seg-btn mono" :class="{ active: miniDatum === 'wgs84' }" @click="miniDatum = 'wgs84'">
          WGS-84
        </button>
        <button type="button" class="seg-btn mono" :class="{ active: miniDatum === 'gcj02' }" @click="miniDatum = 'gcj02'">
          GCJ-02
        </button>
        <button type="button" class="btn live-cta" @click="emit('openTacticalMap')">
          全屏态势图
        </button>
        <button type="button" class="btn" title="导出 1600×1000 高清 2D 态势图 PNG" @click="downloadMiniTacticalPng">
          <Download :size="12" /> PNG
        </button>
      </div>
    </section>

    <!-- 4. Mission Report & MP4 Online Preview / Download -->
    <section v-if="report || missions.length" class="card">
      <div class="card-head">
        <h3 class="mono">侦察成片与任务报告</h3>
        <select
          v-if="missions.length"
          class="select-compact"
          :value="report?.mission_id || ''"
          @change="onHistoryChange"
        >
          <option v-for="m in missions" :key="m.mission_id" :value="m.mission_id">
            {{ m.strategy === 'high_approach' ? '抵近' : '覆盖' }} · {{ m.discovered_count }}/{{ m.total_targets }}目标 · {{ m.duration_sec }}s
          </option>
        </select>
      </div>

      <template v-if="report">
        <div class="variant-group">
          <div class="seg-row wrap" role="group" aria-label="切换预览视角">
            <button
              v-for="item in baseVariants"
              :key="item.key"
              type="button"
              :class="{ active: previewVariant === item.key }"
              @click="previewVariant = item.key"
            >
              {{ item.label }}
            </button>
          </div>
        </div>

        <video
          :key="activeVideoUrl"
          :src="activeVideoUrl"
          controls
          autoplay
          loop
          muted
          playsinline
          class="recon-video"
        />

        <div class="btn-row wrap">
          <a class="btn link-btn" :href="`${activeVideoUrl}?download=1`" download>
            <Download :size="14" /> 下载当前 MP4
          </a>
          <a class="btn link-btn" :href="`${report.report_url}?download=1`" download>
            <Download :size="14" /> 下载报告 JSON
          </a>
          <a v-if="report.rig_url" class="btn link-btn" :href="`${report.rig_url}?download=1`" download>
            <Download :size="14" /> 下载相机 Rig
          </a>
        </div>

        <div class="metrics-grid mono">
          <div>
            <span>发现目标</span>
            <strong>{{ report.discovered_count }} / {{ report.total_targets }}</strong>
          </div>
          <div>
            <span>任务时长</span>
            <strong>{{ report.duration_sec }}s ({{ report.frame_count }}帧)</strong>
          </div>
          <div>
            <span>总航程</span>
            <strong>{{ report.total_distance_m }}m</strong>
          </div>
          <div>
            <span>最小净空</span>
            <strong :class="{ ok: report.min_clearance_m >= 5 }">{{ report.min_clearance_m }}m</strong>
          </div>
        </div>

        <div v-if="report.discoveries.length" class="discovery-list">
          <div v-for="d in report.discoveries" :key="d.target_id" class="discovery-item">
            <img
              v-if="d.snapshot_data_url"
              :src="d.snapshot_data_url"
              :alt="`${d.callsign} 特写`"
              class="disc-thumb"
            />
            <div class="disc-info">
              <div class="disc-title">
                <span class="callsign mono">{{ d.callsign }}</span>
                <strong>{{ d.label }}</strong>
              </div>
              <div class="disc-meta mono">
                <span>发现时刻 T+{{ d.first_detected_sec.toFixed(1) }}s</span>
                <span>最近斜距 {{ d.min_slant_range_m.toFixed(1) }}m</span>
                <span>最高置信度 {{ Math.round(d.max_confidence * 100) }}%</span>
              </div>
            </div>
          </div>
        </div>
        <p v-else class="hint">本次推演未检测到可见装备目标。</p>
      </template>
    </section>
  </div>
</template>

<style scoped>
.recon-stack {
  display: grid;
  gap: 12px;
}

.card {
  display: grid;
  gap: 9px;
  padding: 11px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
}

.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.card h3 {
  margin: 0;
  font-size: 10.5px;
  letter-spacing: 0.12em;
  color: var(--text-muted);
}

.mini-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 8px;
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-sm);
  background: rgba(201, 255, 87, 0.1);
  color: var(--signal);
  font-size: 11px;
  cursor: pointer;
}

.mini-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.target-table {
  display: grid;
  gap: 6px;
  max-height: 165px;
  overflow: auto;
}

.target-row {
  display: grid;
  gap: 4px;
  width: 100%;
  padding: 7px 9px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.45);
  color: var(--text-primary);
  text-align: left;
  cursor: pointer;
}

.target-row.active,
.target-row:hover {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.08);
}

.target-top {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
}

.callsign {
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(201, 255, 87, 0.16);
  color: var(--signal);
  font-size: 10px;
  font-weight: 700;
}

.target-name {
  flex: 1;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.cat-pill {
  font-size: 10px;
  color: var(--text-muted);
}

.target-meta {
  display: flex;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  color: var(--text-muted);
}

.seg-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}

.seg-row.three {
  grid-template-columns: repeat(3, 1fr);
}

.seg-row.four {
  grid-template-columns: 1.4fr 1fr 1fr 1fr;
}

.seg-row.wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.seg-row.wrap button {
  flex: 1 1 calc(33.3% - 5px);
  min-width: 82px;
}

.variant-group {
  display: grid;
  gap: 4px;
}

.btn-row.wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.btn-row.wrap .link-btn {
  flex: 1 1 110px;
}

.seg-row button {
  padding: 7px 6px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.45);
  color: var(--text-secondary);
  font-size: 11px;
  cursor: pointer;
}

.seg-row button.active {
  border-color: var(--signal);
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 700;
}

.field-row {
  display: grid;
  grid-template-columns: 78px 1fr;
  align-items: center;
  gap: 8px;
  font-size: 11.5px;
  color: var(--text-secondary);
}

.slider-row {
  display: grid;
  grid-template-columns: 78px 1fr 68px;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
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
  color: var(--text-primary);
}

.select-input,
.select-compact {
  width: 100%;
  padding: 6px 8px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--ink-raised);
  color: var(--text-primary);
  font-size: 11.5px;
}

.select-compact {
  width: auto;
  max-width: 170px;
  font-size: 10.5px;
  padding: 4px 6px;
}

.cta-row {
  display: flex;
  gap: 6px;
  margin-top: 2px;
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--ink-raised);
  color: var(--text-primary);
  font-size: 12px;
  cursor: pointer;
  text-decoration: none;
}

.btn.full {
  flex: 1;
}

.btn.primary {
  border-color: var(--signal);
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 700;
}

.btn.danger {
  border-color: rgba(255, 118, 87, 0.5);
  color: var(--danger);
}

.btn.live-cta {
  border-color: rgba(77, 238, 234, 0.55);
  background: rgba(77, 238, 234, 0.14);
  color: #7cf2d8;
}

.live-console {
  display: grid;
  gap: 8px;
  padding: 9px;
  border: 1px solid rgba(77, 238, 234, 0.4);
  border-radius: var(--radius-sm);
  background: rgba(8, 16, 18, 0.72);
}

.stat-row {
  display: flex;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  color: var(--text-secondary);
}

.disc-badge {
  font-size: 10.5px;
  color: var(--signal);
}

.mini-map-wrap {
  width: 100%;
  height: 210px;
  border: 1px solid rgba(77, 238, 234, 0.35);
  border-radius: var(--radius-sm);
  overflow: hidden;
  background: #091016;
}

.mini-map-canvas {
  display: block;
  width: 100%;
  height: 210px;
  cursor: pointer;
}

.btn-row.three-mixed {
  display: grid;
  grid-template-columns: 0.9fr 0.9fr 1.25fr 0.85fr;
  gap: 5px;
}

.seg-btn {
  padding: 6px 5px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.45);
  color: var(--text-secondary);
  font-size: 10.5px;
  cursor: pointer;
}

.seg-btn.active {
  border-color: var(--signal);
  color: var(--signal);
  background: rgba(201, 255, 87, 0.12);
}

.btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.btn-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}

.progress-card {
  display: grid;
  gap: 6px;
  padding: 8px;
  border: 1px solid rgba(201, 255, 87, 0.35);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.65);
}

.progress-head {
  display: flex;
  justify-content: space-between;
  font-size: 10.5px;
  color: var(--signal);
}

.progress-track {
  height: 6px;
  border-radius: 3px;
  background: rgba(255, 255, 255, 0.1);
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  background: var(--signal);
  transition: width 120ms linear;
}

.live-thumbs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}

.live-thumbs figure {
  margin: 0;
  display: grid;
  gap: 2px;
}

.live-thumbs img {
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: cover;
  border-radius: 4px;
  border: 1px solid var(--line);
}

.live-thumbs figcaption {
  font-size: 9.5px;
  color: var(--text-muted);
  text-align: center;
}

.recon-video {
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line-strong);
  background: #000;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 6px;
  padding: 7px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.5);
}

.metrics-grid div {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
}

.metrics-grid span {
  color: var(--text-muted);
}

.metrics-grid strong.ok {
  color: var(--signal);
}

.discovery-list {
  display: grid;
  gap: 6px;
  max-height: 220px;
  overflow: auto;
}

.discovery-item {
  display: grid;
  grid-template-columns: 88px 1fr;
  gap: 8px;
  padding: 6px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: rgba(8, 12, 10, 0.45);
  align-items: center;
}

.disc-thumb {
  width: 88px;
  aspect-ratio: 16 / 9;
  object-fit: cover;
  border-radius: 4px;
  border: 1px solid var(--line-strong);
}

.disc-info {
  display: grid;
  gap: 3px;
}

.disc-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
}

.disc-meta {
  display: grid;
  gap: 1px;
  font-size: 10px;
  color: var(--text-muted);
}

.error-banner {
  margin: 0;
  padding: 7px 9px;
  border: 1px solid rgba(255, 118, 87, 0.45);
  border-radius: var(--radius-sm);
  background: rgba(255, 118, 87, 0.14);
  color: var(--danger);
  font-size: 11px;
}

.hint {
  margin: 0;
  font-size: 11px;
  line-height: 1.5;
  color: var(--text-muted);
}
</style>
