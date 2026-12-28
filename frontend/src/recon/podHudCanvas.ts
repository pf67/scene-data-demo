/** Tactical EO/IR targeting-pod HUD & Global Overview HUD Canvas2D renderers. */

import type { PodDetection, ReconFramePose, ReconStrategy } from "./types";
import { clampNum } from "./types";

export type PodHudRenderState = {
  pose: ReconFramePose;
  strategy: ReconStrategy;
  detections: PodDetection[];
  discoveredCount: number;
  totalTargets: number;
  lockedTargetGeo?: { lat: number; lon: number; alt_m: number } | null;
};

export type TpvHudRenderState = {
  pose: ReconFramePose;
  strategy: ReconStrategy;
  discoveredCount: number;
  totalTargets: number;
};

const COLOR_CYAN = "#7cf2d8";
const COLOR_LOCK = "#c9ff57";
const COLOR_DETECT = "#ffbe42";
const COLOR_WHITE = "#f1faf6";
const COLOR_PLATE = "rgba(6, 12, 10, 0.78)";
const COLOR_HALO = "rgba(3, 6, 5, 0.92)";

function formatClock(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const hundredths = Math.min(99, Math.round((rem - whole) * 100));
  return `T+${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(hundredths).padStart(2, "0")}`;
}

function formatGeo(lat: number, lon: number): string {
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(5)}°${ns} ${Math.abs(lon).toFixed(5)}°${ew}`;
}

function drawOutlinedText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  color: string,
  haloWidth = 3,
): void {
  ctx.lineJoin = "round";
  ctx.strokeStyle = COLOR_HALO;
  ctx.lineWidth = haloWidth;
  ctx.strokeText(text, x, y);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

function drawPlate(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  borderColor = "rgba(124, 242, 216, 0.35)",
): void {
  ctx.fillStyle = COLOR_PLATE;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1.25;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}

function drawCompassTape(
  ctx: CanvasRenderingContext2D,
  cx: number,
  topY: number,
  headingDeg: number,
  scale: number,
): void {
  const tapeW = 340 * scale;
  const tapeH = 38 * scale;
  const left = cx - tapeW * 0.5;
  drawPlate(ctx, left, topY, tapeW, tapeH, "rgba(124, 242, 216, 0.4)");

  ctx.save();
  ctx.beginPath();
  ctx.rect(left + 2, topY + 1, tapeW - 4, tapeH - 2);
  ctx.clip();

  const pxPerDeg = 4.2 * scale;
  const startDeg = Math.floor((headingDeg - 44) / 5) * 5;
  const endDeg = Math.ceil((headingDeg + 44) / 5) * 5;
  const cardinal = new Map<number, string>([
    [0, "N"],
    [45, "NE"],
    [90, "E"],
    [135, "SE"],
    [180, "S"],
    [225, "SW"],
    [270, "W"],
    [315, "NW"],
  ]);

  ctx.font = `700 ${Math.round(11 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";

  for (let d = startDeg; d <= endDeg; d += 5) {
    const norm = ((d % 360) + 360) % 360;
    const dx = d - headingDeg;
    const x = cx + dx * pxPerDeg;
    const isMajor = norm % 15 === 0;
    const tickTop = topY + tapeH - (isMajor ? 11 * scale : 6 * scale);
    ctx.strokeStyle = COLOR_CYAN;
    ctx.lineWidth = isMajor ? 1.8 * scale : 1.1 * scale;
    ctx.beginPath();
    ctx.moveTo(x, tickTop);
    ctx.lineTo(x, topY + tapeH - 2 * scale);
    ctx.stroke();

    if (isMajor) {
      const label = cardinal.get(norm) ?? String(norm).padStart(3, "0");
      drawOutlinedText(ctx, label, x, topY + 5 * scale, cardinal.has(norm) ? COLOR_WHITE : COLOR_CYAN, 2.5 * scale);
    }
  }
  ctx.restore();

  // Fixed heading lubber triangle & numeric box
  ctx.fillStyle = COLOR_LOCK;
  ctx.beginPath();
  ctx.moveTo(cx, topY + tapeH + 1 * scale);
  ctx.lineTo(cx - 5 * scale, topY + tapeH + 8 * scale);
  ctx.lineTo(cx + 5 * scale, topY + tapeH + 8 * scale);
  ctx.closePath();
  ctx.fill();

  const hdgText = `HDG ${String(Math.round(headingDeg) % 360).padStart(3, "0")}°`;
  const boxW = 74 * scale;
  const boxH = 20 * scale;
  drawPlate(ctx, cx - boxW * 0.5, topY + tapeH + 9 * scale, boxW, boxH, COLOR_LOCK);
  ctx.font = `700 ${Math.round(12 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  drawOutlinedText(ctx, hdgText, cx, topY + tapeH + 19.5 * scale, COLOR_LOCK, 2.4 * scale);
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  xmin: number,
  ymin: number,
  xmax: number,
  ymax: number,
  color: string,
  scale: number,
): void {
  const bw = xmax - xmin;
  const bh = ymax - ymin;
  const armX = clampNum(bw * 0.24, 7 * scale, 26 * scale);
  const armY = clampNum(bh * 0.24, 7 * scale, 26 * scale);

  const traceCorners = () => {
    ctx.beginPath();
    // Top-left
    ctx.moveTo(xmin, ymin + armY);
    ctx.lineTo(xmin, ymin);
    ctx.lineTo(xmin + armX, ymin);
    // Top-right
    ctx.moveTo(xmax - armX, ymin);
    ctx.lineTo(xmax, ymin);
    ctx.lineTo(xmax, ymin + armY);
    // Bottom-right
    ctx.moveTo(xmax, ymax - armY);
    ctx.lineTo(xmax, ymax);
    ctx.lineTo(xmax - armX, ymax);
    // Bottom-left
    ctx.moveTo(xmin + armX, ymax);
    ctx.lineTo(xmin, ymax);
    ctx.lineTo(xmin, ymax - armY);
  };

  ctx.lineCap = "square";
  ctx.strokeStyle = COLOR_HALO;
  ctx.lineWidth = 4.6 * scale;
  traceCorners();
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2 * scale;
  traceCorners();
  ctx.stroke();
}

/** Draw full military EO/IR targeting-pod HUD onto a 16:9 Canvas2D already holding the FPV render. */
export function drawMilitaryPodHud(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: PodHudRenderState,
): void {
  const { pose } = state;
  const scale = clampNum(width / 1280, 0.5, 1.6);
  const pad = Math.round(24 * scale);
  const cx = width * 0.5;
  const cy = height * 0.5;
  const isLocked = Boolean(pose.lockedTargetId) || pose.stage === "STAGE2_APPROACH" || pose.stage === "STAGE2_ORBIT";
  const stageColor = isLocked ? COLOR_LOCK : COLOR_CYAN;

  ctx.save();

  // 1. Target Detection Bounding Boxes & Labels
  for (const det of state.detections) {
    const minSpan = 24 * scale;
    const rawW = det.xmax - det.xmin;
    const rawH = det.ymax - det.ymin;
    const cxBox = (det.xmin + det.xmax) * 0.5;
    const cyBox = (det.ymin + det.ymax) * 0.5;
    const bw = Math.max(minSpan, rawW);
    const bh = Math.max(minSpan, rawH);
    const x0 = clampNum(cxBox - bw * 0.5, 4, width - 4);
    const y0 = clampNum(cyBox - bh * 0.5, 4, height - 4);
    const x1 = clampNum(cxBox + bw * 0.5, 4, width - 4);
    const y1 = clampNum(cyBox + bh * 0.5, 4, height - 4);

    const boxColor = det.locked ? COLOR_LOCK : COLOR_DETECT;
    drawCornerBrackets(ctx, x0, y0, x1, y1, boxColor, scale);

    ctx.font = `700 ${Math.round(12 * scale)}px "JetBrains Mono", "Consolas", monospace`;
    const topLabel = `[${det.callsign}] ${det.label} · ${Math.round(det.confidence * 100)}%`;
    const botLabel = `斜距 ${det.slantRangeM.toFixed(1)}m · 遮挡 ${Math.round(det.occlusionRatio * 100)}%`;
    const topTextW = Math.max(ctx.measureText(topLabel).width, ctx.measureText(botLabel).width) + 14 * scale;
    const tagH = 20 * scale;

    const placeAbove = y0 > pad + 62 * scale;
    const tagY = placeAbove ? y0 - tagH - 4 * scale : y1 + 4 * scale;
    const tagX = clampNum(x0, pad, width - pad - topTextW);
    drawPlate(ctx, tagX, tagY, topTextW, tagH, boxColor);
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    drawOutlinedText(ctx, topLabel, tagX + 7 * scale, tagY + tagH * 0.5, boxColor, 2.2 * scale);

    const rangeTagY = placeAbove ? y1 + 4 * scale : tagY + tagH + 3 * scale;
    if (rangeTagY + tagH < height - pad - 34 * scale) {
      const rw = ctx.measureText(botLabel).width + 12 * scale;
      drawPlate(ctx, tagX, rangeTagY, rw, tagH - 2 * scale, "rgba(255,255,255,0.22)");
      drawOutlinedText(ctx, botLabel, tagX + 6 * scale, rangeTagY + (tagH - 2 * scale) * 0.5, COLOR_WHITE, 2.0 * scale);
    }
  }

  // 2. Center Optical Reticle & Dynamic Lock Gate (keeps central >= 52% clear)
  const gateHalf = (isLocked ? 22 : 34) * scale;
  const crossGap = 8 * scale;
  const crossOuter = 17 * scale;

  ctx.strokeStyle = COLOR_HALO;
  ctx.lineWidth = 3.6 * scale;
  ctx.beginPath();
  ctx.moveTo(cx - crossOuter, cy);
  ctx.lineTo(cx - crossGap, cy);
  ctx.moveTo(cx + crossGap, cy);
  ctx.lineTo(cx + crossOuter, cy);
  ctx.moveTo(cx, cy - crossOuter);
  ctx.lineTo(cx, cy - crossGap);
  ctx.moveTo(cx, cy + crossGap);
  ctx.lineTo(cx, cy + crossOuter);
  ctx.stroke();

  ctx.strokeStyle = stageColor;
  ctx.lineWidth = 1.6 * scale;
  ctx.beginPath();
  ctx.moveTo(cx - crossOuter, cy);
  ctx.lineTo(cx - crossGap, cy);
  ctx.moveTo(cx + crossGap, cy);
  ctx.lineTo(cx + crossOuter, cy);
  ctx.moveTo(cx, cy - crossOuter);
  ctx.lineTo(cx, cy - crossGap);
  ctx.moveTo(cx, cy + crossGap);
  ctx.lineTo(cx, cy + crossOuter);
  ctx.stroke();

  drawCornerBrackets(ctx, cx - gateHalf, cy - gateHalf, cx + gateHalf, cy + gateHalf, stageColor, scale * 0.72);

  const lrfLabel =
    isLocked && pose.slantRangeM !== null
      ? `LRF LOCK · 斜距 ${pose.slantRangeM.toFixed(1)}m`
      : "LRF · SCAN";
  ctx.font = `700 ${Math.round(11.5 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  const lrfW = ctx.measureText(lrfLabel).width + 14 * scale;
  drawPlate(ctx, cx - lrfW * 0.5, cy + gateHalf + 10 * scale, lrfW, 20 * scale, stageColor);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  drawOutlinedText(ctx, lrfLabel, cx, cy + gateHalf + 20 * scale, stageColor, 2.2 * scale);

  // 3. Top Header: Mode / Stage Pill (Left), Compass Tape (Center), Clock & Count (Right)
  const strategyText = state.strategy === "high_approach" ? "高空抵近侦察" : "区域覆盖搜索";
  const stageText =
    pose.stage === "STAGE2_ORBIT"
      ? `STAGE 2 · 锁定特写 (${pose.lockedCallsign ?? "TGT"})`
      : pose.stage === "STAGE2_APPROACH"
        ? `STAGE 2 · 抵近锁定 (${pose.lockedCallsign ?? "TGT"})`
        : "STAGE 1 · 高空广域搜索";

  const leftHeaderW = 285 * scale;
  drawPlate(ctx, pad, pad, leftHeaderW, 48 * scale, stageColor);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.font = `700 ${Math.round(12 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  drawOutlinedText(ctx, `EO/IR POD · ${strategyText}`, pad + 10 * scale, pad + 6 * scale, COLOR_WHITE, 2.2 * scale);
  ctx.font = `700 ${Math.round(11.5 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  drawOutlinedText(ctx, stageText, pad + 10 * scale, pad + 26 * scale, stageColor, 2.2 * scale);

  drawCompassTape(ctx, cx, pad, pose.uavAttitudeDeg.heading, scale);

  const rightHeaderW = 248 * scale;
  const rx = width - pad - rightHeaderW;
  drawPlate(ctx, rx, pad, rightHeaderW, 48 * scale, "rgba(124, 242, 216, 0.38)");
  // REC dot
  ctx.fillStyle = pose.frameIndex % 24 < 16 ? "#ff5c5c" : "rgba(255, 92, 92, 0.35)";
  ctx.beginPath();
  ctx.arc(rx + 14 * scale, pad + 14 * scale, 4.5 * scale, 0, Math.PI * 2);
  ctx.fill();

  ctx.textAlign = "left";
  ctx.font = `700 ${Math.round(13 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  drawOutlinedText(ctx, `REC  ${formatClock(pose.timeSec)}`, rx + 25 * scale, pad + 7 * scale, COLOR_WHITE, 2.2 * scale);
  ctx.font = `600 ${Math.round(11.5 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  const countColor = state.discoveredCount > 0 ? COLOR_LOCK : COLOR_CYAN;
  drawOutlinedText(
    ctx,
    `发现目标: ${state.discoveredCount} / ${state.totalTargets}`,
    rx + 10 * scale,
    pad + 27 * scale,
    countColor,
    2.2 * scale,
  );

  // 4. Left Flight Telemetry Column
  const colW = 148 * scale;
  const colH = 128 * scale;
  const colY = cy - colH * 0.5;
  drawPlate(ctx, pad, colY, colW, colH, "rgba(124, 242, 216, 0.32)");
  ctx.font = `600 ${Math.round(11.5 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  const speed = Math.hypot(pose.uavVel[0], pose.uavVel[1], pose.uavVel[2]);
  const leftLines: Array<[string, string, string]> = [
    ["AGL 高度", `${pose.uavGeo.agl_m.toFixed(1)} m`, COLOR_WHITE],
    ["MSL 海拔", `${pose.uavGeo.alt_m.toFixed(1)} m`, COLOR_CYAN],
    ["净空裕度", `${pose.groundClearanceM.toFixed(1)} m`, pose.groundClearanceM >= 5 ? COLOR_LOCK : "#ff7657"],
    ["飞行地速", `${speed.toFixed(1)} m/s`, COLOR_WHITE],
    ["俯仰/滚转", `${pose.uavAttitudeDeg.pitch.toFixed(0)}° / ${pose.uavAttitudeDeg.roll.toFixed(0)}°`, COLOR_CYAN],
  ];
  leftLines.forEach(([k, v, c], idx) => {
    const yy = colY + (10 + idx * 23) * scale;
    ctx.textAlign = "left";
    drawOutlinedText(ctx, k, pad + 8 * scale, yy, "rgba(210, 232, 224, 0.85)", 2.0 * scale);
    ctx.textAlign = "right";
    drawOutlinedText(ctx, v, pad + colW - 8 * scale, yy, c, 2.0 * scale);
  });

  // 5. Right Optical Zoom & Gimbal Column
  const rColW = 156 * scale;
  const rColH = 128 * scale;
  const rColX = width - pad - rColW;
  drawPlate(ctx, rColX, colY, rColW, rColH, "rgba(124, 242, 216, 0.32)");
  const rightLines: Array<[string, string, string]> = [
    ["光学变焦", `${pose.zoomRatio.toFixed(2)}×`, isLocked ? COLOR_LOCK : COLOR_WHITE],
    ["垂直 FOV", `${pose.fovDeg.toFixed(1)}°`, COLOR_CYAN],
    ["吊舱方位", `${pose.gimbalAnglesDeg.yaw.toFixed(1)}°`, COLOR_WHITE],
    ["吊舱俯仰", `${pose.gimbalAnglesDeg.pitch.toFixed(1)}°`, COLOR_WHITE],
  ];
  rightLines.forEach(([k, v, c], idx) => {
    const yy = colY + (10 + idx * 23) * scale;
    ctx.textAlign = "left";
    drawOutlinedText(ctx, k, rColX + 8 * scale, yy, "rgba(210, 232, 224, 0.85)", 2.0 * scale);
    ctx.textAlign = "right";
    drawOutlinedText(ctx, v, rColX + rColW - 8 * scale, yy, c, 2.0 * scale);
  });
  // Zoom progress bar
  const barX = rColX + 10 * scale;
  const barY = colY + 104 * scale;
  const barW = rColW - 20 * scale;
  const barH = 10 * scale;
  ctx.fillStyle = "rgba(255, 255, 255, 0.14)";
  ctx.fillRect(barX, barY, barW, barH);
  const zoomFrac = clampNum((pose.zoomRatio - 1) / 3.5, 0.08, 1);
  ctx.fillStyle = stageColor;
  ctx.fillRect(barX, barY, barW * zoomFrac, barH);

  // 6. Bottom WGS84 Geodetic Telemetry Bar
  const botH = 34 * scale;
  const botY = height - pad - botH;
  const botW = width - pad * 2;
  drawPlate(ctx, pad, botY, botW, botH, "rgba(124, 242, 216, 0.35)");
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.font = `600 ${Math.round(12 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  drawOutlinedText(
    ctx,
    `UAV WGS84: ${formatGeo(pose.uavGeo.lat, pose.uavGeo.lon)} · ALT ${pose.uavGeo.alt_m.toFixed(1)}m`,
    pad + 12 * scale,
    botY + botH * 0.5,
    COLOR_WHITE,
    2.1 * scale,
  );
  ctx.textAlign = "right";
  const tgtText =
    state.lockedTargetGeo && pose.lockedCallsign
      ? `${pose.lockedCallsign} 锁定位置: ${formatGeo(state.lockedTargetGeo.lat, state.lockedTargetGeo.lon)} · 斜距 ${pose.slantRangeM?.toFixed(1) ?? "--"}m`
      : "视场模式: 光电可见光 · 固定步长感知联动";
  drawOutlinedText(
    ctx,
    tgtText,
    width - pad - 12 * scale,
    botY + botH * 0.5,
    state.lockedTargetGeo ? COLOR_LOCK : COLOR_CYAN,
    2.1 * scale,
  );

  ctx.restore();
}

/** Draw clean mission-overview telemetry bar and legend onto the Global TPV frame. */
export function drawTpvHudOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: TpvHudRenderState,
): void {
  const { pose } = state;
  const scale = clampNum(width / 1280, 0.5, 1.6);
  const pad = Math.round(22 * scale);
  const isLocked = Boolean(pose.lockedTargetId) || pose.stage === "STAGE2_APPROACH" || pose.stage === "STAGE2_ORBIT";
  const accent = isLocked ? COLOR_LOCK : COLOR_CYAN;

  ctx.save();

  // Top Header Banner (leaves center/right 3D viewport and lower-right PiP corner clear)
  const barH = 36 * scale;
  const barW = Math.min(width - pad * 2, 740 * scale);
  drawPlate(ctx, pad, pad, barW, barH, accent);
  ctx.font = `700 ${Math.round(12 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const strat = state.strategy === "high_approach" ? "高空抵近侦察" : "区域覆盖搜索";
  const statusStr = isLocked ? `发现并抵近 [${pose.lockedCallsign}]` : "阶段一 · 航线搜索";
  drawOutlinedText(
    ctx,
    `全局第三视角 · ${strat}  |  ${statusStr}  |  AGL ${pose.uavGeo.agl_m.toFixed(0)}m  |  发现 ${state.discoveredCount}/${state.totalTargets}  |  ${formatClock(pose.timeSec)}`,
    pad + 12 * scale,
    pad + barH * 0.5,
    COLOR_WHITE,
    2.2 * scale,
  );

  // Bottom-Left Legend (safe away from bottom-right PiP rectangle)
  const legW = 470 * scale;
  const legH = 28 * scale;
  const legY = height - pad - legH;
  drawPlate(ctx, pad, legY, legW, legH, "rgba(124, 242, 216, 0.3)");
  ctx.font = `600 ${Math.round(11 * scale)}px "JetBrains Mono", "Consolas", monospace`;
  drawOutlinedText(ctx, "━━ 阶段一搜索", pad + 10 * scale, legY + legH * 0.5, "#4deeea", 2.0 * scale);
  drawOutlinedText(ctx, "━━ 阶段二锁定", pad + 122 * scale, legY + legH * 0.5, COLOR_LOCK, 2.0 * scale);
  drawOutlinedText(ctx, "△ 光电视锥", pad + 236 * scale, legY + legH * 0.5, COLOR_WHITE, 2.0 * scale);
  drawOutlinedText(ctx, "◆ 目标标定", pad + 342 * scale, legY + legH * 0.5, COLOR_DETECT, 2.0 * scale);

  ctx.restore();
}
