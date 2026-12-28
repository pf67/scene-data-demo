import test from 'node:test';
import assert from 'node:assert/strict';
import module from 'node:module';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { spawn, spawnSync } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));

// Resolve extensionless relative TS imports inside frontend/src/recon & utils for Node 24 native TS stripping.
module.registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      specifier.startsWith('.') &&
      !path.extname(specifier) &&
      (context.parentURL?.includes('/frontend/src/recon/') || context.parentURL?.includes('/frontend/src/utils/'))
    ) {
      const parentPath = fileURLToPath(context.parentURL);
      const tsCandidate = path.resolve(path.dirname(parentPath), `${specifier}.ts`);
      if (existsSync(tsCandidate)) {
        return { url: pathToFileURL(tsCandidate).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
});

const {
  classifyTargetThreat,
  computeTacticalMapBounds,
  formatCoordPair,
  gcj02ToWgs84,
  wgs84ToGcj02,
} = await import('../frontend/src/recon/tacticalMapGeo.ts');
const {
  buildTargetRegistryEntries,
  computeOpticalZoomRatio,
  normalizeReconConfig,
  worldToSimulatedGeo,
} = await import('../frontend/src/recon/types.ts');
const {
  createObstacleGrid,
  evaluateLineOfSight,
  findBestStandoffArc,
  sampleSafeAltitude,
  sampleSurfaceHeight,
} = await import('../frontend/src/recon/obstacleField.ts');
const { createReconController, planStage1CruisePath } = await import('../frontend/src/recon/flightPlanner.ts');
const { detectTargetsFromInstanceBuffer, encodeInstanceIdRgb } = await import(
  '../frontend/src/recon/perceptionEngine.ts'
);
const { resolveFfprobePath } = await import('../server/recon-service.mjs');

function makeSolidPngBase64(width, height, r, g, b, a = 255, markerBox = null) {
  const rowLen = width * 4 + 1;
  const raw = Buffer.alloc(rowLen * height);
  for (let y = 0; y < height; y += 1) {
    const base = y * rowLen;
    raw[base] = 0; // filter None
    for (let x = 0; x < width; x += 1) {
      const p = base + 1 + x * 4;
      const inBox =
        markerBox &&
        x >= markerBox.x0 &&
        x < markerBox.x1 &&
        y >= markerBox.y0 &&
        y < markerBox.y1;
      raw[p] = inBox ? markerBox.r : r;
      raw[p + 1] = inBox ? markerBox.g : g;
      raw[p + 2] = inBox ? markerBox.b : b;
      raw[p + 3] = inBox ? markerBox.a : a;
    }
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k += 1) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
    return n >>> 0;
  });
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (const byte of buf) c = crcTable[(c ^ byte) & 255] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const t = Buffer.from(type, 'ascii');
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([len, t, data, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const idat = zlib.deflateSync(raw);
  const png = Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
  return `data:image/png;base64,${png.toString('base64')}`;
}

test('target registry excludes scene_prop, assigns callsigns, computes bbox & geo, and clamps config', () => {
  const entries = buildTargetRegistryEntries([
    {
      id: 'prop_1',
      asset_code: 'PROP_WATCHTOWER',
      label: '石砌碉楼',
      kind: 'scene_prop',
      world_min: [10, 0, 10],
      world_max: [14, 9, 14],
    },
    {
      id: 'eq_1',
      asset_code: 'Tank_model1',
      label: '坦克model1',
      category: '装甲车辆',
      kind: 'equipment',
      world_min: [-12, 1.5, 4],
      world_max: [-5, 4.1, 8],
      yaw_deg: -45,
    },
    {
      id: 'eq_2',
      asset_code: 'DEMO_LIGHT',
      label: '轻型车辆',
      kind: 'equipment',
      world_min: [18, 2.0, -14],
      world_max: [23, 3.8, -11.5],
      yaw_deg: 90,
    },
  ]);

  assert.equal(entries.length, 2);
  assert.equal(entries[0].callsign, 'TGT-01');
  assert.equal(entries[1].callsign, 'TGT-02');
  assert.deepEqual(entries[0].center_xyz, [-8.5, 2.8, 6]);
  assert.deepEqual(entries[0].base_xyz, [-8.5, 1.5, 6]);
  assert.deepEqual(entries[0].bbox_size, [7, 2.6, 4]);
  assert.equal(entries[0].yaw_deg, 315);

  const geoDelta = worldToSimulatedGeo(100, 10, -100);
  assert.ok(geoDelta.lat > 31.2304 && geoDelta.lon > 121.4737);
  assert.equal(geoDelta.alt_m, 52);

  const clamped = normalizeReconConfig({
    cruiseAltitude: 30,
    minApproachAltitude: 50,
    fovWide: 42,
    fovZoom: 40,
    width: 1281,
    height: 721,
  });
  assert.ok(clamped.minApproachAltitude <= clamped.cruiseAltitude - 6);
  assert.ok(clamped.fovZoom <= clamped.fovWide - 10);
  assert.equal(clamped.width % 2, 0);
  assert.equal(clamped.height % 2, 0);
  assert.ok(computeOpticalZoomRatio(58, 15) > 3.5);
});

test('obstacle heightfield enforces >=5m vertical clearance and finds clear LOS standoff orbit', () => {
  const targets = buildTargetRegistryEntries([
    {
      id: 't1',
      asset_code: 'Tank_model1',
      label: '坦克1号',
      kind: 'equipment',
      world_min: [-3, 0, -2],
      world_max: [3, 2.6, 2],
    },
  ]);

  const grid = createObstacleGrid({
    bounds: { minX: -90, maxX: 90, minZ: -90, maxZ: 90 },
    groundSampler: (x, z) => (x > 25 ? 18 * Math.exp(-((x - 45) ** 2 + z ** 2) / 450) : 0),
    obstacleBoxes: [
      { id: 'tall_house', min: [8, 0, -8], max: [20, 16, 8] }, // blocks eastern LOS from target
    ],
    cellSize: 2.0,
  });

  // Roof top at (14, 0) is 16m; safe altitude must be >= 21m
  const roofAlt = sampleSafeAltitude(grid, 14, 0, 5.5, 5.5);
  assert.ok(roofAlt >= sampleSurfaceHeight(grid, 14, 0) + 5.0);
  assert.ok(roofAlt >= 21.0);

  // Eastern view behind the 16m house is blocked; western view is open
  const blockedLos = evaluateLineOfSight(grid, [30, 11, 0], targets[0].center_xyz);
  assert.equal(blockedLos.clear, false);
  const openLos = evaluateLineOfSight(grid, [-32, 16, 0], targets[0].center_xyz);
  assert.equal(openLos.clear, true);

  const arc = findBestStandoffArc(grid, targets[0], [-55, 45, 0], 15);
  assert.equal(arc.losClear, true);
  assert.ok(arc.midPos[1] >= sampleSurfaceHeight(grid, arc.midPos[0], arc.midPos[2]) + 5.0);
});

test('area_sweep and high_approach planners + closed-loop controller maintain smoothness and >=5m clearance', () => {
  const targets = buildTargetRegistryEntries([
    { id: 't1', asset_code: 'Tank_model1', label: 'A1', kind: 'equipment', world_min: [-28, 0, -10], world_max: [-22, 2.5, -6] },
    { id: 't2', asset_code: 'Tank_model1', label: 'A2', kind: 'equipment', world_min: [20, 0, 12], world_max: [26, 2.5, 16] },
  ]);
  const grid = createObstacleGrid({
    bounds: { minX: -120, maxX: 120, minZ: -120, maxZ: 120 },
    groundSampler: (x, z) => 12 * Math.exp(-((x * x + z * z) / 2800)),
    obstacleBoxes: [
      { id: 'b1', min: [-12, 0, -6], max: [-4, 15, 6] },
      { id: 'b2', min: [4, 0, 4], max: [14, 14, 14] },
    ],
    cellSize: 2.0,
  });

  const sweepPlan = planStage1CruisePath({ strategy: 'area_sweep', cruiseAltitude: 44, fovWide: 56 }, targets, grid);
  assert.ok(sweepPlan.samples.length > 30);
  const distinctXLanes = new Set(sweepPlan.waypoints.map((w) => Math.round(w[0])));
  assert.ok(distinctXLanes.size >= 3, 'area_sweep must generate multi-lane zig-zag passes');

  const approachPlan = planStage1CruisePath(
    { strategy: 'high_approach', cruiseAltitude: 55, focusTargetId: 't2', approachAzimuthDeg: 210 },
    targets,
    grid,
  );
  assert.ok(approachPlan.samples.length > 20);
  // Starts high far away, slopes gradually toward priority area
  assert.ok(approachPlan.samples[0].pos[1] >= approachPlan.samples[approachPlan.samples.length - 1].pos[1] - 2);

  // Closed-loop controller simulation with detection trigger at t = 1.6s
  const ctrl = createReconController(
    { strategy: 'area_sweep', cruiseAltitude: 45, minApproachAltitude: 14, flightSpeed: 18, fovWide: 58, fovZoom: 15, fps: 24 },
    targets,
    grid,
  );
  const dt = 1 / 24;
  let prevPose = null;
  let maxStepDist = 0;
  let maxGimbalStepDeg = 0;
  let enteredStage2 = false;
  let minFov = 999;

  for (let i = 0; i < ctrl.maxFrames; i += 1) {
    const detections =
      i >= 40 && i <= 140
        ? [
            {
              targetId: 't1',
              callsign: 'TGT-01',
              assetCode: 'Tank_model1',
              label: 'A1',
              category: '地面装备',
              xmin: 560,
              ymin: 320,
              xmax: 620,
              ymax: 370,
              confidence: 0.89,
              slantRangeM: 48,
              occlusionRatio: 0.08,
              visiblePixels: 180,
              locked: i > 40,
            },
          ]
        : [];
    const pose = ctrl.step(detections);
    assert.ok(
      pose.groundClearanceM >= 4.95,
      `Frame ${i} clearance violated (${pose.groundClearanceM}m at pos ${pose.uavPos.join(',')})`,
    );

    if (pose.stage === 'STAGE2_APPROACH' || pose.stage === 'STAGE2_ORBIT') {
      enteredStage2 = true;
    }
    if (pose.fovDeg < minFov) minFov = pose.fovDeg;

    if (prevPose) {
      const dist = Math.hypot(
        pose.uavPos[0] - prevPose.uavPos[0],
        pose.uavPos[1] - prevPose.uavPos[1],
        pose.uavPos[2] - prevPose.uavPos[2],
      );
      maxStepDist = Math.max(maxStepDist, dist);

      const dotG = Math.max(
        -1,
        Math.min(
          1,
          pose.gimbalDir[0] * prevPose.gimbalDir[0] +
            pose.gimbalDir[1] * prevPose.gimbalDir[1] +
            pose.gimbalDir[2] * prevPose.gimbalDir[2],
        ),
      );
      const angDeg = (Math.acos(dotG) * 180) / Math.PI;
      maxGimbalStepDeg = Math.max(maxGimbalStepDeg, angDeg);
    }
    prevPose = pose;
    if (pose.finished && i > 72) break;
  }

  assert.equal(enteredStage2, true, 'Closed-loop detection must trigger Stage 2 approach/orbit');
  assert.ok(minFov < 28, `Zoom close-up must narrow FOV smoothly (saw minFov=${minFov})`);
  assert.ok(maxStepDist <= 1.8, `No position teleportation allowed (maxStepDist=${maxStepDist})`);
  assert.ok(maxGimbalStepDeg <= 2.3, `Gimbal slew rate must remain continuous (max=${maxGimbalStepDeg} deg/frame)`);
});

test('16:9 Instance-ID perception engine outputs tight HUD bboxes and filters heavy occlusion', () => {
  const bufW = 480;
  const bufH = 270;
  const rgba = new Uint8Array(bufW * bufH * 4);
  const targets = buildTargetRegistryEntries([
    { id: 't1', asset_code: 'Tank_model1', label: 'T1', kind: 'equipment', world_min: [-2, 0, -2], world_max: [2, 2, 2] },
    { id: 't2', asset_code: 'Tank_model1', label: 'T2', kind: 'equipment', world_min: [18, 0, 12], world_max: [22, 2, 16] },
  ]);

  const paintRect = (x0, y0, x1, y1, rgb) => {
    for (let imgY = y0; imgY < y1; imgY += 1) {
      // Flip Y into WebGL bottom-up row storage
      const glRow = bufH - 1 - imgY;
      for (let x = x0; x < x1; x += 1) {
        const idx = (glRow * bufW + x) * 4;
        rgba[idx] = rgb[0];
        rgba[idx + 1] = rgb[1];
        rgba[idx + 2] = rgb[2];
        rgba[idx + 3] = 255;
      }
    }
  };

  paintRect(120, 80, 180, 125, encodeInstanceIdRgb(1));
  paintRect(300, 140, 320, 145, encodeInstanceIdRgb(2)); // 100 px visible, but 1000 px unoccluded => 90% occluded

  const { detections, filteredOccludedCount } = detectTargetsFromInstanceBuffer({
    occludedRgba: rgba,
    unoccludedStats: [
      { pixels: 60 * 45, xmin: 120, ymin: 80, xmax: 180, ymax: 125, touchesBorder: false },
      { pixels: 1000, xmin: 300, ymin: 140, xmax: 340, ymax: 165, touchesBorder: false },
    ],
    bufWidth: bufW,
    bufHeight: bufH,
    outWidth: 1280,
    outHeight: 720,
    targets,
    uavPos: [0, 35, 35],
    lockedTargetId: 't1',
    maxOcclusionRatio: 0.8,
  });

  assert.equal(filteredOccludedCount, 1);
  assert.equal(detections.length, 1);
  assert.equal(detections[0].targetId, 't1');
  assert.equal(detections[0].locked, true);
  // Scaled strictly 480->1280 (8/3) and 270->720 (8/3)
  assert.equal(detections[0].xmin, Math.round((120 * 1280) / 480));
  assert.equal(detections[0].ymin, Math.round((80 * 720) / 270));
  assert.equal(detections[0].xmax, Math.round((180 * 1280) / 480));
  assert.equal(detections[0].ymax, Math.round((125 * 720) / 270));
  assert.ok(detections[0].confidence >= 0.56 && detections[0].confidence <= 0.99);
});

test('backend /api/recon/* synthesizes valid H.264 MP4s (PiP + standalone), serves 206 ranges & persists session targets', async () => {
  const ffprobeBin = resolveFfprobePath();
  assert.ok(ffprobeBin, 'ffprobe must be resolvable for MP4 stream verification');

  const tmpData = await mkdtemp(path.join(os.tmpdir(), 'scene-recon-test-'));
  const proc = spawn(process.execPath, ['server.mjs'], {
    cwd: root,
    env: { ...process.env, PORT: '0', SCENE_DATA_DIR: tmpData },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const baseUrl = await new Promise((resolve, reject) => {
    let out = '';
    const timer = setTimeout(() => reject(new Error('Server boot timeout')), 15000);
    proc.stdout.on('data', (chunk) => {
      out += chunk.toString();
      const m = out.match(/http:\/\/127\.0\.0\.1:\d+/);
      if (m) {
        clearTimeout(timer);
        resolve(m[0]);
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Server exited early ${code}: ${out}`));
    });
  });

  try {
    const targets = buildTargetRegistryEntries([
      { id: 't1', asset_code: 'Tank_model1', label: '坦克1', kind: 'equipment', world_min: [-3, 0, -2], world_max: [3, 2.5, 2] },
    ]);

    const syncRes = await fetch(`${baseUrl}/api/recon/targets/sync`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene_code: 'VILLAGE_BLENDER', scene_label: '测试村落', target_registry: targets }),
    });
    assert.equal(syncRes.status, 200);

    // Session persistence includes target_registry and recon_config
    const sessCreate = await fetch(`${baseUrl}/api/scene/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: '侦察编队会话',
        target_registry: targets,
        recon_config: { strategy: 'high_approach', cruiseAltitude: 60 },
      }),
    });
    assert.equal(sessCreate.status, 200);
    const sessJson = await sessCreate.json();
    assert.equal(sessJson.data.target_registry.length, 1);
    assert.equal(sessJson.data.recon_config.strategy, 'high_approach');

    const createRes = await fetch(`${baseUrl}/api/recon/missions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scene_code: 'VILLAGE_BLENDER',
        scene_label: '测试村落',
        width: 1280,
        height: 720,
        fps: 24,
        config: { strategy: 'area_sweep', exportLayout: 'composite_pip' },
        target_registry: targets,
      }),
    });
    assert.equal(createRes.status, 201);
    const { data: created } = await createRes.json();

    const fpvPng = makeSolidPngBase64(1280, 720, 32, 68, 52);
    const tpvPng = makeSolidPngBase64(1280, 720, 50, 58, 66);
    const batch = Array.from({ length: 24 }, (_, idx) => ({
      index: idx,
      fpv_base64: fpvPng,
      tpv_base64: tpvPng,
    }));
    const upRes = await fetch(`${baseUrl}/api/recon/missions/${created.mission_id}/frames`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames: batch }),
    });
    assert.equal(upRes.status, 200);

    const synthRes = await fetch(`${baseUrl}/api/recon/missions/${created.mission_id}/synthesize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        discoveries: [
          {
            target_id: 't1',
            callsign: 'TGT-01',
            asset_code: 'Tank_model1',
            label: '坦克1',
            category: '地面装备',
            first_detected_sec: 1.5,
            first_detected_frame: 36,
            lock_started_sec: 1.5,
            min_slant_range_m: 19.4,
            max_confidence: 0.94,
            center_xyz: [0, 1.25, 0],
            geo: targets[0].geo,
            detected_via: 'cruise_perception',
          },
        ],
        min_clearance_m: 8.6,
        total_distance_m: 145.2,
        used_fallback_pass: false,
      }),
    });
    assert.equal(synthRes.status, 200);
    const { data: report } = await synthRes.json();
    assert.equal(report.discovered_count, 1);
    assert.equal(report.frame_count, 24);
    assert.equal(report.duration_sec, 1);

    // Check CSP media-src + byte-range streaming across all 3 MP4 variants
    for (const variant of ['composite_pip', 'pod_fpv', 'global_tpv']) {
      const fullRes = await fetch(`${baseUrl}${report.video_urls[variant]}`);
      assert.equal(fullRes.status, 200);
      assert.match(fullRes.headers.get('content-security-policy') || '', /media-src 'self' blob: data:/);
      assert.equal(fullRes.headers.get('content-type'), 'video/mp4');
      const fullBuf = Buffer.from(await fullRes.arrayBuffer());
      assert.ok(fullBuf.length > 2000);
      // Standard MP4 ftyp + faststart moov before mdat
      const ftypIdx = fullBuf.indexOf('ftyp');
      const moovIdx = fullBuf.indexOf('moov');
      const mdatIdx = fullBuf.indexOf('mdat');
      assert.ok(ftypIdx >= 4 && moovIdx > ftypIdx && moovIdx < mdatIdx, `${variant} must have +faststart moov before mdat`);

      // Verify H.264 stream metadata with ffprobe
      const mp4Tmp = path.join(tmpData, `probe_${variant}.mp4`);
      await (await import('node:fs/promises')).writeFile(mp4Tmp, fullBuf);
      const probe = spawnSync(
        ffprobeBin,
        ['-v', 'error', '-count_frames', '-show_streams', '-of', 'json', mp4Tmp],
        { encoding: 'utf8', windowsHide: true },
      );
      assert.equal(probe.status, 0);
      const parsed = JSON.parse(probe.stdout);
      const vStream = parsed.streams[0];
      assert.equal(vStream.codec_name, 'h264');
      assert.equal(vStream.pix_fmt, 'yuv420p');
      assert.equal(vStream.width, 1280);
      assert.equal(vStream.height, 720);
      assert.equal(Number(vStream.nb_read_frames), 24);

      const rangeRes = await fetch(`${baseUrl}${report.video_urls[variant]}`, {
        headers: { Range: 'bytes=0-255' },
      });
      assert.equal(rangeRes.status, 206);
      assert.equal(rangeRes.headers.get('content-range'), `bytes 0-255/${fullBuf.length}`);
      const partBuf = Buffer.from(await rangeRes.arrayBuffer());
      assert.equal(partBuf.length, 256);
      assert.ok(partBuf.equals(fullBuf.subarray(0, 256)));
    }

    const badRange = await fetch(`${baseUrl}${report.video_urls.composite_pip}`, {
      headers: { Range: 'bytes=99999999-' },
    });
    assert.equal(badRange.status, 416);

    const reportDl = await fetch(`${baseUrl}${report.report_url}?download=1`);
    assert.equal(reportDl.status, 200);
    assert.match(reportDl.headers.get('content-disposition') || '', /attachment;/);
  } finally {
    proc.kill();
    await rm(tmpData, { recursive: true, force: true }).catch(() => {});
  }
});

test('clean-plate + RGBA HUD upload saves camera_rig.json, synthesizes raw/hud/pod/pip', async () => {
  const tmpData = await mkdtemp(path.join(os.tmpdir(), 'scene-recon-hud-test-'));
  const proc = spawn(process.execPath, ['server.mjs'], {
    cwd: root,
    env: {
      ...process.env,
      PORT: '0',
      SCENE_DATA_DIR: tmpData,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const baseUrl = await new Promise((resolve, reject) => {
    let out = '';
    const timer = setTimeout(() => reject(new Error('Server boot timeout')), 15000);
    proc.stdout.on('data', (chunk) => {
      out += chunk.toString();
      const m = out.match(/http:\/\/127\.0\.0\.1:\d+/);
      if (m) {
        clearTimeout(timer);
        resolve(m[0]);
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Server exited early ${code}: ${out}`));
    });
  });

  try {
    const targets = buildTargetRegistryEntries([
      { id: 't1', asset_code: 'Tank_model1', label: '坦克model1', kind: 'equipment', world_min: [-3, 0, -2], world_max: [3, 2.5, 2] },
    ]);

    const createRes = await fetch(`${baseUrl}/api/recon/missions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scene_code: 'VILLAGE_BLENDER',
        scene_label: '测试村落',
        width: 640,
        height: 360,
        fps: 24,
        config: { strategy: 'high_approach', exportLayout: 'composite_pip' },
        target_registry: targets,
      }),
    });
    assert.equal(createRes.status, 201);
    const { data: created } = await createRes.json();

    const rawPng = makeSolidPngBase64(640, 360, 26, 38, 54, 255);
    const hudPng = makeSolidPngBase64(640, 360, 0, 0, 0, 0, { x0: 24, y0: 24, x1: 64, y1: 64, r: 201, g: 255, b: 87, a: 255 });
    const tpvPng = makeSolidPngBase64(640, 360, 48, 56, 64, 255);
    const batch = Array.from({ length: 24 }, (_, idx) => ({
      index: idx,
      fpv_raw_base64: rawPng,
      fpv_hud_base64: hudPng,
      tpv_base64: tpvPng,
    }));

    const upRes = await fetch(`${baseUrl}/api/recon/missions/${created.mission_id}/frames`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames: batch }),
    });
    assert.equal(upRes.status, 200);
    const upJson = await upRes.json();
    assert.equal(upJson.data.has_clean_plate, true);

    const synthRes = await fetch(`${baseUrl}/api/recon/missions/${created.mission_id}/synthesize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        discoveries: [],
        min_clearance_m: 12.0,
        total_distance_m: 180.0,
        used_fallback_pass: false,
        camera_rig: {
          schema: 'recon_camera_rig_v1',
          preset: 'high_approach',
          fps: 24,
          width: 640,
          height: 360,
          sensor_width_mm: 36.0,
          num_frames: 1,
          use_motion_blur: false,
          frames: [{ frame: 1, eye_blender: [1, 2, 3], target_blender: [0, 0, 0], fov_deg: 58, lens_mm: 24.0 }],
        },
      }),
    });
    assert.equal(synthRes.status, 200);
    const { data: report } = await synthRes.json();
    assert.equal(report.has_clean_plate, true);
    assert.equal(report.rig_url, `/api/recon/missions/${created.mission_id}/rig`);
    assert.ok(report.video_urls.raw_fpv);

    const rigRes = await fetch(`${baseUrl}${report.rig_url}?download=1`);
    assert.equal(rigRes.status, 200);
    const rigJson = await rigRes.json();
    assert.deepEqual(rigJson.frames[0].eye_blender, [1, 2, 3]);
    assert.equal(rigJson.frames[0].lens_mm, 24.0);
  } finally {
    proc.kill();
    await rm(tmpData, { recursive: true, force: true }).catch(() => {});
  }
});

test('tacticalMapGeo converts WGS-84/GCJ-02 accurately, classifies threats, and computes map bounds', () => {
  const wgs = { lat: 31.2304, lon: 121.4737 };
  const gcj = wgs84ToGcj02(wgs.lat, wgs.lon);
  assert.ok(gcj.lat !== wgs.lat && gcj.lon !== wgs.lon, 'Expected non-zero China offset');
  const back = gcj02ToWgs84(gcj.lat, gcj.lon);
  assert.ok(Math.abs(back.lat - wgs.lat) < 1e-4 && Math.abs(back.lon - wgs.lon) < 1e-4);

  const formattedWgs = formatCoordPair(wgs.lat, wgs.lon, 'wgs84');
  const formattedGcj = formatCoordPair(wgs.lat, wgs.lon, 'gcj02');
  assert.ok(formattedWgs.includes('°N') && formattedWgs.includes('°E'));
  assert.notEqual(formattedWgs, formattedGcj);

  assert.deepEqual(classifyTargetThreat('PROC_RADAR_TRUCK', '雷达通信车', '机动相控阵雷达车'), {
    threatKind: 'radar',
    threatRadiusM: 24,
  });
  assert.deepEqual(classifyTargetThreat('PROC_SAM_LAUNCHER', '防空装备', '防空导弹发射车'), {
    threatKind: 'sam',
    threatRadiusM: 20,
  });
  assert.deepEqual(classifyTargetThreat('Tank_model1', '坦克', '坦克model1'), {
    threatKind: 'none',
    threatRadiusM: 0,
  });

  const bounds = computeTacticalMapBounds({
    title: '测试态势',
    sceneLabel: '乡村院落',
    strategy: 'area_sweep',
    mode: 'live',
    timestampIso: '2026-12-09T10:00:00.000Z',
    durationSec: 12,
    totalDistanceM: 180,
    minClearanceM: 15,
    roads: [{ points: [[-50, -10], [50, 10]], widthM: 6 }],
    buildings: [{ x: 10, z: -20, hw: 5, hd: 4, rot: 0 }],
    plannedPath: [[-40, -20], [40, 20]],
    flownPath: [{ x: -40, z: -20, y: 45, locked: false }],
    uavPose: null,
    targets: [
      {
        id: 't1',
        callsign: 'TGT-01',
        asset_code: 'PROC_RADAR_TRUCK',
        label: '雷达车',
        category: '雷达通信车',
        x: 20,
        z: 15,
        yaw_deg: 45,
        geo: { lat: 31.23026, lon: 121.4739, alt_m: 43 },
        discovered: true,
        locked: true,
        first_detected_sec: 1.5,
        min_slant_range_m: 28,
        max_confidence: 0.94,
        threatKind: 'radar',
        threatRadiusM: 24,
      },
    ],
  });
  assert.ok(bounds.spanM >= 90);
  assert.ok(bounds.minX <= -50 && bounds.maxX >= 50);
});
