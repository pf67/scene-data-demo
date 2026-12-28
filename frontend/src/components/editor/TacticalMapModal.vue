<script setup lang="ts">
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import {
  renderTacticalSituationMap,
  type TacticalMapHitItem,
  type TacticalMapViewTransform,
} from "../../recon/tacticalMapCanvas";
import {
  computeTacticalMapBounds,
  formatCoordPair,
  type GeoDatumMode,
  type TacticalMapSnapshot,
  type TacticalMapStyle,
} from "../../recon/tacticalMapGeo";
import { Download, X } from "../icons";

const props = defineProps<{
  visible: boolean;
  snapshot: TacticalMapSnapshot | null;
  orthoCanvas: HTMLCanvasElement | null;
  orthoExtentM: number;
  selectedTargetId: string;
}>();

const emit = defineEmits<{
  close: [];
  selectTarget: [id: string];
  focusTarget: [id: string];
}>();

const wrapRef = ref<HTMLElement | null>(null);
const canvasRef = ref<HTMLCanvasElement | null>(null);
const mapStyle = ref<TacticalMapStyle>("tactical_dark");
const datumMode = ref<GeoDatumMode>("wgs84");
const transform = reactive<TacticalMapViewTransform>({ panX: 0, panZ: 0, zoom: 1 });
let hitItems: TacticalMapHitItem[] = [];
let dragging = false;
let dragMoved = false;
let dragStart = { x: 0, y: 0, panX: 0, panZ: 0 };
let resizeObserver: ResizeObserver | null = null;
let lastSize = { w: 0, h: 0 };

const selectedTarget = computed(() => {
  if (!props.snapshot) return null;
  return (
    props.snapshot.targets.find((t) => t.id === props.selectedTargetId) ??
    props.snapshot.targets.find((t) => t.discovered) ??
    props.snapshot.targets[0] ??
    null
  );
});

function resetView(): void {
  transform.panX = 0;
  transform.panZ = 0;
  transform.zoom = 1;
}

function redraw(): void {
  if (!props.visible || !props.snapshot || !canvasRef.value || !wrapRef.value) return;
  const w = Math.max(320, wrapRef.value.clientWidth || 720);
  const h = Math.max(300, wrapRef.value.clientHeight || 520);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const c = canvasRef.value;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  hitItems = renderTacticalSituationMap(ctx, w, h, props.snapshot, {
    style: mapStyle.value,
    datum: datumMode.value,
    selectedTargetId: props.selectedTargetId,
    orthoImage: props.orthoCanvas,
    orthoExtentM: props.orthoExtentM,
    transform: { ...transform },
    showLegend: true,
    compact: false,
  });
}

function onWheel(event: WheelEvent): void {
  const factor = event.deltaY > 0 ? 0.88 : 1.14;
  transform.zoom = Math.min(5.0, Math.max(0.65, Number((transform.zoom * factor).toFixed(3))));
  redraw();
}

function onPointerDown(event: PointerEvent): void {
  dragging = true;
  dragMoved = false;
  dragStart = { x: event.clientX, y: event.clientY, panX: transform.panX, panZ: transform.panZ };
}

function onPointerMove(event: PointerEvent): void {
  if (!dragging || !props.snapshot || !wrapRef.value) return;
  const dx = event.clientX - dragStart.x;
  const dy = event.clientY - dragStart.y;
  if (Math.hypot(dx, dy) > 3) dragMoved = true;
  const bounds = computeTacticalMapBounds(props.snapshot);
  const w = Math.max(320, wrapRef.value.clientWidth || 720);
  const h = Math.max(300, wrapRef.value.clientHeight || 520);
  const pxPerM = (Math.min(w - 68, h - 68) / bounds.spanM) * transform.zoom;
  transform.panX = dragStart.panX - dx / Math.max(0.2, pxPerM);
  transform.panZ = dragStart.panZ - dy / Math.max(0.2, pxPerM);
  redraw();
}

function onPointerUp(event: PointerEvent): void {
  if (!dragging) return;
  dragging = false;
  if (dragMoved || !canvasRef.value) return;
  const rect = canvasRef.value.getBoundingClientRect();
  const lx = event.clientX - rect.left;
  const ly = event.clientY - rect.top;
  let best: TacticalMapHitItem | null = null;
  let bestDist = Infinity;
  for (const h of hitItems) {
    const d = Math.hypot(lx - h.screenX, ly - h.screenY);
    if (d <= h.radiusPx && d < bestDist) {
      bestDist = d;
      best = h;
    }
  }
  if (best) emit("selectTarget", best.id);
}

function exportPng(): void {
  if (!props.snapshot) return;
  const out = document.createElement("canvas");
  out.width = 1600;
  out.height = 1000;
  const ctx = out.getContext("2d");
  if (!ctx) return;
  renderTacticalSituationMap(ctx, 1600, 1000, props.snapshot, {
    style: mapStyle.value,
    datum: datumMode.value,
    selectedTargetId: props.selectedTargetId,
    orthoImage: props.orthoCanvas,
    orthoExtentM: props.orthoExtentM,
    transform: { ...transform },
    showLegend: true,
    compact: false,
  });
  const link = document.createElement("a");
  link.href = out.toDataURL("image/png");
  link.download = `tactical_sitrep_${datumMode.value}_${Date.now()}.png`;
  link.click();
}

watch(
  () => [props.visible, props.snapshot, mapStyle.value, datumMode.value, props.selectedTargetId, props.orthoCanvas] as const,
  ([vis]) => {
    if (vis) {
      requestAnimationFrame(() => {
        if (wrapRef.value && !resizeObserver) {
          resizeObserver = new ResizeObserver(() => {
            requestAnimationFrame(() => {
              if (!wrapRef.value) return;
              const nw = wrapRef.value.clientWidth;
              const nh = wrapRef.value.clientHeight;
              if (Math.abs(nw - lastSize.w) > 1 || Math.abs(nh - lastSize.h) > 1) {
                lastSize = { w: nw, h: nh };
                redraw();
              }
            });
          });
          resizeObserver.observe(wrapRef.value);
        }
        redraw();
      });
    } else {
      resizeObserver?.disconnect();
      resizeObserver = null;
    }
  },
  { flush: "post" },
);

onBeforeUnmount(() => {
  resizeObserver?.disconnect();
  resizeObserver = null;
});
</script>

<template>
  <Teleport to="body">
    <div v-if="visible && snapshot" class="map-backdrop" role="dialog" aria-modal="true" aria-label="2D 侦察态势图全屏视图" @click.self="emit('close')">
      <section class="map-card">
        <header class="map-head">
          <div>
            <span class="mono badge">2D 侦察态势图 · SITREP ({{ datumMode.toUpperCase() }})</span>
            <h3>{{ snapshot.sceneLabel }} · 发现 {{ snapshot.targets.filter((t) => t.discovered).length }} / {{ snapshot.targets.length }} 目标</h3>
          </div>
          <div class="head-tools">
            <button type="button" class="tool-btn" @click="resetView">重置缩放</button>
            <button type="button" class="tool-btn accent" @click="exportPng"><Download :size="14" /> 导出高清态势图</button>
            <button type="button" class="close-btn" aria-label="关闭态势图" @click="emit('close')"><X :size="17" /></button>
          </div>
        </header>

        <div class="map-body">
          <div
            ref="wrapRef"
            class="map-canvas-wrap"
            @wheel.prevent="onWheel"
            @pointerdown="onPointerDown"
            @pointermove="onPointerMove"
            @pointerup="onPointerUp"
            @pointerleave="dragging = false"
          >
            <canvas ref="canvasRef" class="map-canvas" />
          </div>

          <aside class="map-side">
            <div class="ctrl-group">
              <span class="ctrl-label">底图风格</span>
              <div class="pill-row">
                <button type="button" :class="{ active: mapStyle === 'tactical_dark' }" @click="mapStyle = 'tactical_dark'">暗夜矢量</button>
                <button type="button" :class="{ active: mapStyle === 'topo_olive' }" @click="mapStyle = 'topo_olive'">等高地形</button>
                <button type="button" :class="{ active: mapStyle === 'ortho_ground' }" :disabled="!orthoCanvas" @click="mapStyle = 'ortho_ground'">正射底图</button>
              </div>
            </div>

            <div class="ctrl-group">
              <span class="ctrl-label">坐标系基准（含纠偏）</span>
              <div class="pill-row two">
                <button type="button" :class="{ active: datumMode === 'wgs84' }" @click="datumMode = 'wgs84'">WGS-84 基准</button>
                <button type="button" :class="{ active: datumMode === 'gcj02' }" @click="datumMode = 'gcj02'">GCJ-02 纠偏</button>
              </div>
            </div>

            <div v-if="selectedTarget" class="target-detail">
              <div class="detail-head">
                <span class="callsign mono">{{ selectedTarget.callsign }}</span>
                <strong>{{ selectedTarget.label }}</strong>
                <em class="mono">{{ selectedTarget.discovered ? "已识别" : "未发现" }}</em>
              </div>
              <div class="detail-grid mono">
                <div><span>类别</span><strong>{{ selectedTarget.category }}</strong></div>
                <div><span>航向</span><strong>{{ selectedTarget.yaw_deg.toFixed(0) }}°</strong></div>
                <div><span>WGS-84</span><strong>{{ formatCoordPair(selectedTarget.geo.lat, selectedTarget.geo.lon, 'wgs84') }}</strong></div>
                <div><span>GCJ-02</span><strong>{{ formatCoordPair(selectedTarget.geo.lat, selectedTarget.geo.lon, 'gcj02') }}</strong></div>
                <div v-if="selectedTarget.discovered">
                  <span>首现 / 最小斜距</span>
                  <strong>{{ selectedTarget.first_detected_sec?.toFixed(1) ?? '-' }}s / {{ selectedTarget.min_slant_range_m?.toFixed(1) ?? '-' }}m</strong>
                </div>
                <div v-if="selectedTarget.discovered">
                  <span>最高置信度</span>
                  <strong>{{ selectedTarget.max_confidence !== null ? `${Math.round(selectedTarget.max_confidence * 100)}%` : '-' }}</strong>
                </div>
                <div v-if="selectedTarget.threatRadiusM > 0">
                  <span>威胁半径</span>
                  <strong>{{ selectedTarget.threatKind === 'radar' ? '雷达探测' : '防空火力' }} {{ selectedTarget.threatRadiusM }}m</strong>
                </div>
              </div>
              <button type="button" class="tool-btn focus-btn" @click="emit('focusTarget', selectedTarget.id); emit('close')">
                在三维视口聚焦该目标
              </button>
            </div>

            <div class="target-chips">
              <button
                v-for="t in snapshot.targets"
                :key="t.id"
                type="button"
                class="chip"
                :class="{ active: selectedTarget?.id === t.id, disc: t.discovered }"
                @click="emit('selectTarget', t.id)"
              >
                <span class="mono">{{ t.callsign }}</span> {{ t.label }}
              </button>
            </div>
          </aside>
        </div>
      </section>
    </div>
  </Teleport>
</template>

<style scoped>
.map-backdrop {
  position: fixed;
  inset: 0;
  z-index: 2250;
  display: grid;
  place-items: center;
  padding: 20px;
  background: rgba(6, 10, 14, 0.78);
  backdrop-filter: blur(6px);
}

.map-card {
  width: min(1060px, 100%);
  max-height: 92vh;
  border: 1px solid var(--line-strong, rgba(255, 255, 255, 0.16));
  border-radius: 12px;
  background: var(--panel, #13181d);
  color: var(--text-primary, #edf2f4);
  overflow-x: hidden;
  overflow-y: auto;
  box-shadow: 0 24px 70px rgba(0, 0, 0, 0.65);
}

.map-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--line);
}

.badge {
  font-size: 10px;
  color: var(--signal, #c9ff57);
  letter-spacing: 0.08em;
}

.map-head h3 {
  margin: 3px 0 0;
  font-size: 15px;
}

.head-tools {
  display: flex;
  align-items: center;
  gap: 8px;
}

.tool-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 6px 10px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface, #1b2127);
  color: var(--text-primary);
  font-size: 11.5px;
  cursor: pointer;
}

.tool-btn.accent {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.16);
  color: var(--signal);
}

.close-btn {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text-secondary);
  cursor: pointer;
}

.map-body {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(270px, 0.9fr);
}

.map-canvas-wrap {
  height: min(540px, 64vh);
  overflow: hidden;
  background: #091016;
  cursor: grab;
}

.map-canvas-wrap:active {
  cursor: grabbing;
}

.map-canvas {
  display: block;
  width: 100%;
  height: 100%;
}

.map-side {
  display: grid;
  gap: 12px;
  align-content: start;
  padding: 14px 16px;
  border-left: 1px solid var(--line);
}

.ctrl-group {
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
  grid-template-columns: 1fr 1fr;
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

.pill-row button:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.target-detail {
  display: grid;
  gap: 8px;
  padding: 10px;
  border: 1px solid rgba(77, 238, 234, 0.35);
  border-radius: 8px;
  background: rgba(8, 16, 20, 0.72);
}

.detail-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
}

.detail-head em {
  margin-left: auto;
  font-style: normal;
  font-size: 10px;
  color: #4deeea;
}

.callsign {
  padding: 1px 6px;
  border-radius: 4px;
  background: rgba(201, 255, 87, 0.16);
  color: var(--signal);
  font-size: 10px;
  font-weight: 700;
}

.detail-grid {
  display: grid;
  gap: 5px;
  font-size: 10.5px;
}

.detail-grid div {
  display: flex;
  justify-content: space-between;
  gap: 8px;
}

.detail-grid span {
  color: var(--text-muted);
}

.focus-btn {
  width: 100%;
  justify-content: center;
  border-color: var(--signal);
  color: var(--signal);
}

.target-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.chip {
  padding: 4px 8px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 11px;
  cursor: pointer;
}

.chip.disc {
  border-color: rgba(77, 238, 234, 0.4);
}

.chip.active {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.14);
  color: var(--signal);
}
</style>
