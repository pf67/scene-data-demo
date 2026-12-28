/** Offline Canvas2D 2D Tactical Situation Map ("2D 态势地图") renderer with vector/ortho layers & hit testing. */

import { DEFAULT_GEO_DATUM, worldToSimulatedGeo } from "./types";
import {
  computeTacticalMapBounds,
  formatCoordPair,
  wgs84ToGcj02,
  type GeoDatumMode,
  type TacticalMapSnapshot,
  type TacticalMapStyle,
  type TacticalMapTarget,
} from "./tacticalMapGeo";

export type TacticalMapViewTransform = {
  panX: number;
  panZ: number;
  zoom: number;
};

export type TacticalMapHitItem = {
  id: string;
  screenX: number;
  screenY: number;
  radiusPx: number;
};

export type RenderTacticalMapOptions = {
  style: TacticalMapStyle;
  datum: GeoDatumMode;
  selectedTargetId?: string | null;
  orthoImage?: HTMLCanvasElement | null;
  orthoExtentM?: number;
  transform?: TacticalMapViewTransform;
  showLegend?: boolean;
  compact?: boolean;
};

function drawTargetSymbol(
  ctx: CanvasRenderingContext2D,
  t: TacticalMapTarget,
  sx: number,
  sy: number,
  radius: number,
  color: string,
  dashed: boolean,
): void {
  const codeText = `${t.asset_code} ${t.category} ${t.label}`;
  ctx.save();
  ctx.translate(sx, sy);
  ctx.rotate((t.yaw_deg * Math.PI) / 180);
  ctx.strokeStyle = color;
  ctx.fillStyle = dashed ? "rgba(255, 190, 66, 0.12)" : color;
  ctx.lineWidth = 1.6;
  if (dashed) ctx.setLineDash([3, 2]);

  if (/heli|直升/i.test(codeText)) {
    // Rotor cross inside diamond
    ctx.beginPath();
    ctx.moveTo(-radius, -radius * 0.45);
    ctx.lineTo(radius, radius * 0.45);
    ctx.moveTo(radius, -radius * 0.45);
    ctx.lineTo(-radius, radius * 0.45);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(0, 0, radius * 0.42, 0, Math.PI * 2);
    if (!dashed) ctx.fill();
    ctx.stroke();
  } else if (/uav|翼龙|无人机/i.test(codeText)) {
    // Swept aircraft silhouette
    ctx.beginPath();
    ctx.moveTo(0, -radius * 1.15);
    ctx.lineTo(radius * 1.1, radius * 0.35);
    ctx.lineTo(radius * 0.25, radius * 0.2);
    ctx.lineTo(0, radius * 0.95);
    ctx.lineTo(-radius * 0.25, radius * 0.2);
    ctx.lineTo(-radius * 1.1, radius * 0.35);
    ctx.closePath();
    if (!dashed) ctx.fill();
    ctx.stroke();
  } else if (/radar|雷达/i.test(codeText)) {
    // Dish/sector circle + chevron
    ctx.beginPath();
    ctx.arc(0, 0, radius * 0.85, 0, Math.PI * 2);
    if (!dashed) ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-radius * 0.55, 0);
    ctx.lineTo(0, -radius * 0.72);
    ctx.lineTo(radius * 0.55, 0);
    ctx.strokeStyle = "#081217";
    ctx.stroke();
  } else if (/sam|missile|防空|导弹/i.test(codeText)) {
    // Upward missile triangle
    ctx.beginPath();
    ctx.moveTo(0, -radius * 1.15);
    ctx.lineTo(radius * 0.82, radius * 0.85);
    ctx.lineTo(-radius * 0.82, radius * 0.85);
    ctx.closePath();
    if (!dashed) ctx.fill();
    ctx.stroke();
  } else {
    // Armored vehicle / tank hull rect + forward gun barrel tick
    const hw = radius * 0.72;
    const hh = radius * 0.95;
    ctx.beginPath();
    ctx.rect(-hw, -hh * 0.75, hw * 2, hh * 1.5);
    if (!dashed) ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, -hh * 0.75);
    ctx.lineTo(0, -hh * 1.25);
    ctx.stroke();
  }
  ctx.restore();
}

function drawBrackets(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  r: number,
  color: string,
): void {
  const arm = Math.max(5, r * 0.55);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(sx - r, sy - r + arm);
  ctx.lineTo(sx - r, sy - r);
  ctx.lineTo(sx - r + arm, sy - r);

  ctx.moveTo(sx + r - arm, sy - r);
  ctx.lineTo(sx + r, sy - r);
  ctx.lineTo(sx + r, sy - r + arm);

  ctx.moveTo(sx + r, sy + r - arm);
  ctx.lineTo(sx + r, sy + r);
  ctx.lineTo(sx + r - arm, sy + r);

  ctx.moveTo(sx - r + arm, sy + r);
  ctx.lineTo(sx - r, sy + r);
  ctx.lineTo(sx - r, sy + r - arm);
  ctx.stroke();
  ctx.restore();
}

/**
 * Render an interactive 2D tactical situation map (SITREP) onto Canvas2D.
 * Returns clickable screen-space target hit circles.
 */
export function renderTacticalSituationMap(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  snapshot: TacticalMapSnapshot,
  opts: RenderTacticalMapOptions,
): TacticalMapHitItem[] {
  const bounds = computeTacticalMapBounds(snapshot);
  const tf = opts.transform ?? { panX: 0, panZ: 0, zoom: 1 };
  const zoom = Math.min(6, Math.max(0.5, tf.zoom || 1));
  const padPx = opts.compact ? 22 : 34;
  const usableW = Math.max(40, width - padPx * 2);
  const usableH = Math.max(40, height - padPx * 2);
  const pxPerMeter = (Math.min(usableW, usableH) / bounds.spanM) * zoom;

  const viewCenterX = bounds.centerX + tf.panX;
  const viewCenterZ = bounds.centerZ + tf.panZ;
  const toScreen = (wx: number, wz: number): [number, number] => [
    width * 0.5 + (wx - viewCenterX) * pxPerMeter,
    height * 0.5 + (wz - viewCenterZ) * pxPerMeter,
  ];

  // 1. Backdrop + optional Ortho ground image
  const isOlive = opts.style === "topo_olive";
  ctx.save();
  ctx.fillStyle = isOlive ? "#101914" : "#091016";
  ctx.fillRect(0, 0, width, height);

  if (opts.style === "ortho_ground" && opts.orthoImage) {
    const ext = Math.max(40, opts.orthoExtentM || 160);
    const [ox0, oz0] = toScreen(-ext * 0.5, -ext * 0.5);
    const [ox1, oz1] = toScreen(ext * 0.5, ext * 0.5);
    ctx.drawImage(opts.orthoImage, ox0, oz0, ox1 - ox0, oz1 - oz0);
    ctx.fillStyle = "rgba(8, 14, 18, 0.36)";
    ctx.fillRect(0, 0, width, height);
  }

  // 2. Adaptive Metric Grid & Geographic Coordinate Ticks
  const gridStepM = pxPerMeter * 25 >= 36 ? 25 : 50;
  const visHalfW = width / (2 * pxPerMeter);
  const visHalfH = height / (2 * pxPerMeter);
  const gxStart = Math.floor((viewCenterX - visHalfW) / gridStepM) * gridStepM;
  const gxEnd = Math.ceil((viewCenterX + visHalfW) / gridStepM) * gridStepM;
  const gzStart = Math.floor((viewCenterZ - visHalfH) / gridStepM) * gridStepM;
  const gzEnd = Math.ceil((viewCenterZ + visHalfH) / gridStepM) * gridStepM;

  ctx.lineWidth = 1;
  ctx.strokeStyle = isOlive ? "rgba(155, 195, 160, 0.12)" : "rgba(124, 242, 216, 0.1)";
  ctx.fillStyle = "rgba(182, 212, 210, 0.52)";
  ctx.font = `${opts.compact ? 9 : 10}px ui-monospace, monospace`;

  for (let gx = gxStart; gx <= gxEnd; gx += gridStepM) {
    const [sx] = toScreen(gx, 0);
    ctx.beginPath();
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, height);
    ctx.stroke();
    if (!opts.compact || gx === gxStart + gridStepM || gx === gxEnd - gridStepM) {
      const wgs = worldToSimulatedGeo(gx, 0, 0, DEFAULT_GEO_DATUM);
      const geo = opts.datum === "gcj02" ? wgs84ToGcj02(wgs.lat, wgs.lon) : wgs;
      ctx.fillText(`${geo.lon.toFixed(4)}°E`, sx + 3, height - 6);
    }
  }
  for (let gz = gzStart; gz <= gzEnd; gz += gridStepM) {
    const [, sy] = toScreen(0, gz);
    ctx.beginPath();
    ctx.moveTo(0, sy);
    ctx.lineTo(width, sy);
    ctx.stroke();
    if (!opts.compact && sy > 26 && sy < height - 22) {
      const wgs = worldToSimulatedGeo(0, 0, gz, DEFAULT_GEO_DATUM);
      const geo = opts.datum === "gcj02" ? wgs84ToGcj02(wgs.lat, wgs.lon) : wgs;
      ctx.fillText(`${geo.lat.toFixed(4)}°N`, 6, sy - 3);
    }
  }

  // 3. Roads & Building Footprints
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const road of snapshot.roads) {
    if (road.points.length < 2) continue;
    ctx.beginPath();
    road.points.forEach(([rx, rz], idx) => {
      const [sx, sy] = toScreen(rx, rz);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.strokeStyle = opts.style === "ortho_ground" ? "rgba(255, 255, 255, 0.22)" : "rgba(74, 92, 104, 0.68)";
    ctx.lineWidth = Math.max(2.5, road.widthM * pxPerMeter);
    ctx.stroke();

    ctx.strokeStyle = "rgba(220, 232, 234, 0.28)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const b of snapshot.buildings) {
    const [bx, by] = toScreen(b.x, b.z);
    const bw = Math.max(2, b.hw * 2 * pxPerMeter);
    const bh = Math.max(2, b.hd * 2 * pxPerMeter);
    ctx.save();
    ctx.translate(bx, by);
    ctx.rotate(-b.rot);
    ctx.fillStyle = opts.style === "ortho_ground" ? "rgba(24, 34, 42, 0.45)" : isOlive ? "#26362d" : "#1c2a36";
    ctx.strokeStyle = isOlive ? "rgba(162, 198, 168, 0.38)" : "rgba(130, 175, 196, 0.42)";
    ctx.lineWidth = 1;
    ctx.fillRect(-bw * 0.5, -bh * 0.5, bw, bh);
    ctx.strokeRect(-bw * 0.5, -bh * 0.5, bw, bh);
    ctx.restore();
  }

  // 4. Threat & Sensor Envelopes (drawn underneath trajectories & units)
  for (const t of snapshot.targets) {
    if (t.threatKind === "none" || t.threatRadiusM <= 0) continue;
    const [tx, ty] = toScreen(t.x, t.z);
    const rPx = t.threatRadiusM * pxPerMeter;
    const isRadar = t.threatKind === "radar";
    ctx.save();
    ctx.beginPath();
    ctx.arc(tx, ty, rPx, 0, Math.PI * 2);
    ctx.fillStyle = isRadar ? "rgba(56, 216, 255, 0.08)" : "rgba(255, 91, 77, 0.08)";
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = isRadar ? "rgba(56, 216, 255, 0.6)" : "rgba(255, 91, 77, 0.62)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.restore();
  }

  // 5. UAV Planned Path, Flown Trajectory & Live Sensor Footprint
  if (snapshot.plannedPath.length >= 2) {
    ctx.save();
    ctx.beginPath();
    snapshot.plannedPath.forEach(([px, pz], idx) => {
      const [sx, sy] = toScreen(px, pz);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "rgba(154, 184, 194, 0.48)";
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();
  }

  if (snapshot.flownPath.length >= 2) {
    ctx.save();
    ctx.lineWidth = opts.compact ? 2.1 : 2.6;
    for (let i = 1; i < snapshot.flownPath.length; i += 1) {
      const a = snapshot.flownPath[i - 1];
      const b = snapshot.flownPath[i];
      const [ax, ay] = toScreen(a.x, a.z);
      const [bx, by] = toScreen(b.x, b.z);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.strokeStyle = b.locked ? "#c9ff57" : "#4deeea";
      ctx.stroke();
    }
    const [sx0, sy0] = toScreen(snapshot.flownPath[0].x, snapshot.flownPath[0].z);
    ctx.fillStyle = "#4deeea";
    ctx.beginPath();
    ctx.arc(sx0, sy0, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText("START", sx0 + 5, sy0 + 3);
    ctx.restore();
  }

  if (snapshot.uavPose) {
    if (snapshot.uavPose.frustumPoly.length >= 3) {
      ctx.save();
      ctx.beginPath();
      snapshot.uavPose.frustumPoly.forEach(([fx, fz], idx) => {
        const [sx, sy] = toScreen(fx, fz);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      const hasLock = snapshot.targets.some((t) => t.locked);
      ctx.fillStyle = hasLock ? "rgba(201, 255, 87, 0.14)" : "rgba(77, 238, 234, 0.13)";
      ctx.strokeStyle = hasLock ? "#c9ff57" : "#4deeea";
      ctx.lineWidth = 1.25;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    const [ux, uy] = toScreen(snapshot.uavPose.x, snapshot.uavPose.z);
    ctx.save();
    ctx.translate(ux, uy);
    ctx.rotate((snapshot.uavPose.headingDeg * Math.PI) / 180);
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#081216";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(0, -9);
    ctx.lineTo(9, 4);
    ctx.lineTo(2, 2.5);
    ctx.lineTo(0, 8);
    ctx.lineTo(-2, 2.5);
    ctx.lineTo(-9, 4);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // 6. Plotted Targets + Labels + Selection Brackets
  const hits: TacticalMapHitItem[] = [];
  const baseRadius = opts.compact ? 5.5 : 7.5;
  for (const t of snapshot.targets) {
    const [sx, sy] = toScreen(t.x, t.z);
    const isSel = opts.selectedTargetId === t.id;
    const color = t.locked ? "#c9ff57" : t.discovered ? "#4deeea" : "#ffbe42";

    drawTargetSymbol(ctx, t, sx, sy, baseRadius, color, !t.discovered);
    if (isSel || t.locked) {
      drawBrackets(ctx, sx, sy, baseRadius + 5, isSel ? "#ffffff" : "#c9ff57");
    }

    const tagText = t.discovered
      ? `${t.callsign}${!opts.compact && t.max_confidence !== null ? ` ${Math.round(t.max_confidence * 100)}%` : ""}`
      : `? ${t.callsign}`;
    ctx.font = `${opts.compact ? 9.5 : 10.5}px ui-monospace, monospace`;
    const tw = ctx.measureText(tagText).width;
    const tx = sx + baseRadius + 5;
    const ty = sy - 6;
    ctx.fillStyle = "rgba(8, 13, 18, 0.82)";
    ctx.fillRect(tx - 2, ty - 8, tw + 6, 13);
    ctx.fillStyle = color;
    ctx.fillText(tagText, tx + 1, ty + 2);

    if (!opts.compact) {
      const subText = formatCoordPair(t.geo.lat, t.geo.lon, opts.datum);
      ctx.font = "9px ui-monospace, monospace";
      ctx.fillStyle = "rgba(216, 230, 228, 0.72)";
      ctx.fillText(subText, tx + 1, ty + 13);
    }

    hits.push({ id: t.id, screenX: sx, screenY: sy, radiusPx: baseRadius + 10 });
  }

  // 7. Header SITREP badge, North arrow, Scale bar, Legend
  const discCount = snapshot.targets.filter((t) => t.discovered).length;
  ctx.fillStyle = "rgba(8, 14, 18, 0.82)";
  ctx.fillRect(8, 8, opts.compact ? 178 : 265, opts.compact ? 22 : 36);
  ctx.fillStyle = "#c9ff57";
  ctx.font = `bold ${opts.compact ? 10 : 11}px ui-monospace, monospace`;
  ctx.fillText(
    `2D 态势图 · ${discCount}/${snapshot.targets.length} 已识别 · ${opts.datum.toUpperCase()}`,
    14,
    opts.compact ? 22 : 24,
  );
  if (!opts.compact) {
    ctx.fillStyle = "#a9bab8";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(
      `${snapshot.sceneLabel} · 航程 ${snapshot.totalDistanceM.toFixed(0)}m · 时长 ${snapshot.durationSec.toFixed(1)}s`,
      14,
      38,
    );
  }

  // North arrow top-right
  const nx = width - 22;
  const ny = 24;
  ctx.strokeStyle = "#d4e3e0";
  ctx.fillStyle = "#c9ff57";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(nx, ny - 10);
  ctx.lineTo(nx + 4, ny + 2);
  ctx.lineTo(nx - 4, ny + 2);
  ctx.closePath();
  ctx.fill();
  ctx.font = "bold 9px ui-monospace, monospace";
  ctx.fillText("N", nx - 3, ny + 12);

  // Metric scale bar bottom-right
  const scaleM = pxPerMeter * 20 >= 32 ? 20 : 50;
  const scalePx = scaleM * pxPerMeter;
  const sbX = width - scalePx - 14;
  const sbY = height - 14;
  ctx.strokeStyle = "#e2ecea";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(sbX, sbY - 4);
  ctx.lineTo(sbX, sbY);
  ctx.lineTo(sbX + scalePx, sbY);
  ctx.lineTo(sbX + scalePx, sbY - 4);
  ctx.stroke();
  ctx.fillStyle = "#e2ecea";
  ctx.font = "9.5px ui-monospace, monospace";
  ctx.fillText(`${scaleM}m`, sbX + scalePx * 0.5 - 10, sbY - 5);

  if (opts.showLegend !== false && !opts.compact) {
    const items: Array<[string, string]> = [
      ["#4deeea", "已发现 / 巡航航迹"],
      ["#c9ff57", "锁定目标 / 抵近航迹"],
      ["#ffbe42", "未发现目标 (?)"],
      ["#38d8ff", "雷达探测包络 (24m)"],
      ["#ff5b4d", "防空威胁包络 (20m)"],
    ];
    const boxW = 166;
    const boxH = items.length * 16 + 12;
    const lx = 10;
    const ly = height - boxH - 22;
    ctx.fillStyle = "rgba(8, 14, 18, 0.82)";
    ctx.fillRect(lx, ly, boxW, boxH);
    ctx.font = "10px ui-monospace, monospace";
    items.forEach(([col, label], i) => {
      const yy = ly + 15 + i * 16;
      ctx.fillStyle = col;
      ctx.fillRect(lx + 8, yy - 7, 8, 8);
      ctx.fillStyle = "#d9e6e4";
      ctx.fillText(label, lx + 22, yy);
    });
  }

  ctx.restore();
  return hits;
}
