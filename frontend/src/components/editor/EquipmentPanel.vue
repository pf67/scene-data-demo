<script setup lang="ts">
import { Download } from "../icons";
import type { Asset3D } from "../../api/scene3d";
import { EQUIPMENT_LIVERIES, type EquipmentLiveryId } from "../../procedural/equipmentModels";

defineProps<{
  assets: Asset3D[];
  loading: boolean;
  error: string;
  clickPlaceMode: boolean;
  pendingPlaceCode: string;
  equipmentLivery: EquipmentLiveryId;
  exportingGlbCode: string;
  thumbnails: Record<string, string>;
}>();

const emit = defineEmits<{
  dragAsset: [event: DragEvent, asset: Asset3D];
  dragEnd: [];
  toggleClickPlace: [asset: Asset3D];
  cancelClickPlace: [];
  updateLivery: [livery: EquipmentLiveryId];
  exportEquipmentGlb: [asset: Asset3D];
  inspectAsset: [asset: Asset3D];
}>();
</script>

<template>
  <section class="equip-block">
    <div class="equip-head">
      <h3 class="mono">装备库 ({{ assets.length }})</h3>
      <button
        v-if="clickPlaceMode"
        type="button"
        class="cancel-place"
        @click="emit('cancelClickPlace')"
      >
        退出点放
      </button>
    </div>

    <div class="livery-row" role="group" aria-label="参数化装备涂装">
      <span class="livery-label">参数化涂装</span>
      <div class="livery-pills">
        <button
          v-for="item in EQUIPMENT_LIVERIES"
          :key="item.id"
          type="button"
          :class="{ active: equipmentLivery === item.id }"
          @click="emit('updateLivery', item.id)"
        >
          {{ item.label }}
        </button>
      </div>
    </div>

    <p v-if="clickPlaceMode" class="place-banner">
      点击左侧路面、院落或屋顶表面放置已选装备（点击上方退出点放）
    </p>
    <p v-else class="hint">拖入场景表面，或点击右侧「点放」按钮放置；支持参数化装备一键导出 .GLB。</p>

    <p v-if="loading" class="hint">加载中…</p>
    <p v-else-if="error" class="hint warn">{{ error }}</p>
    <ul v-else class="asset-list">
      <li v-for="asset in assets" :key="asset.code">
        <button
          type="button"
          class="asset-row"
          :class="{ pending: clickPlaceMode && pendingPlaceCode === asset.code }"
          draggable="true"
          :disabled="!asset.has_model && asset.category === 'missing'"
          @dragstart="emit('dragAsset', $event, asset)"
          @dragend="emit('dragEnd')"
          @click="emit('toggleClickPlace', asset)"
        >
          <div class="asset-thumb">
            <img v-if="thumbnails[asset.code]" :src="thumbnails[asset.code]" :alt="asset.label" />
            <span v-else class="mono">3D</span>
          </div>
          <div class="asset-info">
            <span class="asset-name">{{ asset.label }}</span>
            <span class="mono asset-meta">
              {{ asset.dimensions.length }}×{{ asset.dimensions.width }}×{{ asset.dimensions.height }}m
              <em v-if="asset.is_procedural" class="proc-tag"> · 参数化 PBR</em>
              <em v-else-if="!asset.has_model"> · 占位</em>
            </span>
          </div>
        </button>
        <button
          type="button"
          class="inspect-btn"
          title="打开三维装备图鉴转台"
          @click="emit('inspectAsset', asset)"
        >
          检视
        </button>
        <button
          v-if="asset.is_procedural"
          type="button"
          class="glb-btn"
          :disabled="exportingGlbCode === asset.code"
          title="导出轻量化硬表面 PBR .GLB 模型"
          @click="emit('exportEquipmentGlb', asset)"
        >
          <Download :size="11" />
          {{ exportingGlbCode === asset.code ? "…" : "GLB" }}
        </button>
        <button
          type="button"
          class="place-btn"
          :class="{ active: clickPlaceMode && pendingPlaceCode === asset.code }"
          title="点击场景表面放置"
          @click="emit('toggleClickPlace', asset)"
        >
          点放
        </button>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.equip-block {
  display: grid;
  gap: 8px;
  padding-top: 12px;
  border-top: 1px solid var(--line);
}

.equip-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.equip-head h3 {
  margin: 0;
  font-size: 10px;
  letter-spacing: 0.14em;
  color: var(--text-muted);
}

.livery-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.livery-label {
  font-size: 11px;
  color: var(--text-muted);
  white-space: nowrap;
}

.livery-pills {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
  flex: 1;
}

.livery-pills button {
  padding: 4px 5px;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 10.5px;
  cursor: pointer;
}

.livery-pills button.active {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.16);
  color: var(--signal);
  font-weight: 600;
}

.cancel-place {
  padding: 3px 8px;
  border: 1px solid var(--amber);
  border-radius: 4px;
  background: rgba(243, 191, 79, 0.14);
  color: var(--amber);
  font-size: 11px;
  cursor: pointer;
}

.place-banner {
  margin: 0;
  padding: 7px 9px;
  border-radius: 6px;
  border-left: 3px solid var(--signal);
  background: rgba(201, 255, 87, 0.1);
  color: var(--signal);
  font-size: 11.5px;
  line-height: 1.5;
}

.hint {
  margin: 0;
  font-size: 11.5px;
  line-height: 1.5;
  color: var(--text-muted);
}

.hint.warn {
  color: var(--warning);
}

.asset-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
  max-height: 310px;
  overflow-y: auto;
}

.asset-list li {
  display: flex;
  align-items: stretch;
  gap: 4px;
  flex-shrink: 0;
}

.asset-row {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 5px 7px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-primary);
  font-size: 12px;
  cursor: grab;
  text-align: left;
}

.asset-thumb {
  width: 52px;
  height: 36px;
  border-radius: 4px;
  overflow: hidden;
  flex-shrink: 0;
  display: grid;
  place-items: center;
  background: #161b20;
  border: 1px solid var(--line);
  color: var(--text-muted);
  font-size: 10px;
}

.asset-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.asset-info {
  flex: 1;
  min-width: 0;
  display: grid;
  gap: 2px;
}

.asset-row:hover,
.asset-row.pending {
  border-color: var(--signal);
  background: rgba(201, 255, 87, 0.08);
}

.asset-row:active {
  cursor: grabbing;
}

.asset-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.asset-meta {
  font-size: 9.5px;
  color: var(--text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.inspect-btn {
  flex-shrink: 0;
  padding: 6px 7px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 10.5px;
  cursor: pointer;
}

.inspect-btn:hover {
  border-color: var(--amber);
  color: var(--amber);
}

.asset-meta em {
  font-style: normal;
  color: var(--warning);
}

.asset-meta em.proc-tag {
  color: var(--signal);
}

.glb-btn {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  flex-shrink: 0;
  padding: 6px 7px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 10px;
  cursor: pointer;
}

.glb-btn:hover {
  border-color: var(--signal);
  color: var(--signal);
}

.place-btn {
  flex-shrink: 0;
  padding: 6px 9px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 11px;
  cursor: pointer;
}

.place-btn:hover,
.place-btn.active {
  border-color: var(--signal);
  background: var(--signal);
  color: var(--signal-ink);
  font-weight: 600;
}
</style>
