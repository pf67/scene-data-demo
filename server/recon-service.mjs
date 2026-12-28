// Backend HTTP service for UAV Target Registry sync, clean-plate + HUD frame ingestion and FFmpeg H.264 synthesis.
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readdir, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';

const VARIANT_FILES = {
  composite_pip: 'composite_pip.mp4',
  pod_fpv: 'pod_fpv.mp4',
  global_tpv: 'global_tpv.mp4',
  raw_fpv: 'raw_fpv.mp4',
};

function canRunBinary(binPath, args = ['-version']) {
  try {
    const r = spawnSync(binPath, args, { windowsHide: true, encoding: 'utf8', timeout: 5000 });
    return r.status === 0;
  } catch {
    return false;
  }
}

export function resolveFfmpegPath() {
  const candidates = [process.env.FFMPEG_BIN, 'ffmpeg'].filter(Boolean);
  for (const cand of candidates) {
    if (cand.includes(path.sep) && !existsSync(cand)) continue;
    if (canRunBinary(cand, ['-version'])) return cand;
  }
  return null;
}

export function resolveFfprobePath() {
  const candidates = [process.env.FFPROBE_BIN, 'ffprobe'].filter(Boolean);
  for (const cand of candidates) {
    if (cand.includes(path.sep) && !existsSync(cand)) continue;
    if (canRunBinary(cand, ['-version'])) return cand;
  }
  return null;
}

function decodeImageDataUrl(raw, fail) {
  if (typeof raw !== 'string' || !raw.trim()) fail('缺少帧图像数据');
  const trimmed = raw.trim();
  let b64 = trimmed;
  let ext = null;
  if (trimmed.startsWith('data:image/jpeg;base64,')) {
    b64 = trimmed.slice('data:image/jpeg;base64,'.length);
    ext = 'jpg';
  } else if (trimmed.startsWith('data:image/jpg;base64,')) {
    b64 = trimmed.slice('data:image/jpg;base64,'.length);
    ext = 'jpg';
  } else if (trimmed.startsWith('data:image/png;base64,')) {
    b64 = trimmed.slice('data:image/png;base64,'.length);
    ext = 'png';
  }
  const buf = Buffer.from(b64, 'base64');
  if (buf.length < 16) fail('帧图像数据损坏');
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return { ext: 'jpg', buffer: buf };
  }
  if (buf.subarray(0, 8).toString('hex') === '89504e470d0a1a0a') {
    return { ext: 'png', buffer: buf };
  }
  if (ext) fail('帧图像签名校验失败');
  fail('仅支持 PNG 或 JPEG 格式序列帧');
}

function runFfmpeg(ffmpegBin, args, cwd) {
  return new Promise((resolve, reject) => {
    const proc = spawn(ffmpegBin, args, {
      cwd,
      windowsHide: true,
      shell: false,
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let stderr = '';
    let expired = false;
    const timer = setTimeout(() => {
      expired = true;
      proc.kill();
    }, 180_000);
    proc.stderr.setEncoding('utf8').on('data', (chunk) => {
      stderr = (stderr + chunk).slice(-4000);
    });
    proc.on('error', (err) => {
      clearTimeout(timer);
      reject(Object.assign(new Error(`FFmpeg 启动失败：${err.message}`), { status: 500 }));
    });
    proc.on('close', (code) => {
      clearTimeout(timer);
      if (expired) return reject(Object.assign(new Error('FFmpeg 编码超时'), { status: 504 }));
      if (code !== 0) {
        return reject(Object.assign(new Error(`FFmpeg 编码失败 (exit ${code}): ${stderr.trim().slice(-600)}`), { status: 500 }));
      }
      resolve();
    });
  });
}

function evenDim(value, fallback) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n) || n < 320 || n > 3840) return fallback;
  return n % 2 === 0 ? n : n - 1;
}

export async function createReconService({
  data,
  file,
  json,
  fail,
  body,
  readJson,
  atomicJson,
  safeName,
}) {
  const reconRoot = path.join(data, 'recon');
  const missionsDir = path.join(reconRoot, 'missions');
  const targetsFile = path.join(reconRoot, 'targets.json');
  await mkdir(missionsDir, { recursive: true });

  async function syncTargets(input) {
    const list = Array.isArray(input?.target_registry) ? input.target_registry : [];
    const payload = {
      scene_code: typeof input?.scene_code === 'string' ? input.scene_code.slice(0, 120) : '',
      scene_label: typeof input?.scene_label === 'string' ? input.scene_label.slice(0, 150) : '',
      target_registry: list.slice(0, 200),
      updated_at: new Date().toISOString(),
    };
    await atomicJson(targetsFile, payload);
    return payload;
  }

  async function createMission(input) {
    const missionId = safeName(`recon_${Date.now()}_${randomUUID().slice(0, 8)}`);
    const mDir = path.join(missionsDir, missionId);
    await mkdir(path.join(mDir, 'fpv'), { recursive: true });
    await mkdir(path.join(mDir, 'fpv_raw'), { recursive: true });
    await mkdir(path.join(mDir, 'fpv_hud'), { recursive: true });
    await mkdir(path.join(mDir, 'tpv'), { recursive: true });

    const width = evenDim(input?.width, 1280);
    const height = evenDim(input?.height, 720);
    const fps = Math.max(12, Math.min(30, Math.round(Number(input?.fps) || 24)));
    const meta = {
      mission_id: missionId,
      status: 'recording',
      scene_code: typeof input?.scene_code === 'string' ? input.scene_code.slice(0, 120) : '',
      scene_label: typeof input?.scene_label === 'string' ? input.scene_label.slice(0, 150) : '',
      strategy: input?.config?.strategy === 'high_approach' ? 'high_approach' : 'area_sweep',
      export_layout: VARIANT_FILES[input?.config?.exportLayout] ? input.config.exportLayout : 'composite_pip',
      width,
      height,
      fps,
      frame_count: 0,
      frame_ext: null,
      tpv_ext: null,
      has_clean_plate: false,
      raw_ext: null,
      hud_ext: null,
      config: input?.config && typeof input.config === 'object' ? input.config : {},
      target_registry: Array.isArray(input?.target_registry) ? input.target_registry : [],
      created_at: new Date().toISOString(),
    };
    await atomicJson(path.join(mDir, 'meta.json'), meta);
    return meta;
  }

  async function ingestFrames(missionId, input) {
    const id = safeName(missionId);
    const mDir = path.join(missionsDir, id);
    const meta = await readJson(path.join(mDir, 'meta.json'), null);
    if (!meta) fail('侦察任务不存在', 404);
    const batch = input?.frames;
    if (!Array.isArray(batch) || !batch.length || batch.length > 60) {
      fail('每次仅可上传 1–60 帧图像', 400);
    }

    let ext = meta.frame_ext;
    let tpvExt = meta.tpv_ext || meta.frame_ext;
    let rawExt = meta.raw_ext;
    let maxIdx = meta.frame_count - 1;

    for (const item of batch) {
      const idx = Number(item?.index);
      if (!Number.isInteger(idx) || idx < 0 || idx > 3600) fail('无效帧序号', 400);
      const tpv = decodeImageDataUrl(item.tpv_base64 ?? item.tpv, fail);
      const rawField = item.fpv_raw_base64 ?? item.fpv_raw;
      const hudField = item.fpv_hud_base64 ?? item.fpv_hud;
      const fpvField = item.fpv_base64 ?? item.fpv;

      const hasCleanPair = Boolean(rawField || hudField);
      if (!fpvField && !hasCleanPair) fail('缺少帧图像数据', 400);

      if (!tpvExt) tpvExt = tpv.ext;
      if (tpvExt !== tpv.ext) fail('第三视角帧序列编码格式前后不一致', 400);

      const nameTpv = `frame_${String(idx).padStart(6, '0')}.${tpv.ext}`;
      await writeFile(path.join(mDir, 'tpv', nameTpv), tpv.buffer);

      if (hasCleanPair) {
        if (!rawField || !hudField) fail('纯净底片模式下需同时上传 fpv_raw 与 fpv_hud', 400);
        const raw = decodeImageDataUrl(rawField, fail);
        const hud = decodeImageDataUrl(hudField, fail);
        if (hud.ext !== 'png') fail('HUD 叠层必须为透明 PNG 格式', 400);
        if (!rawExt) rawExt = raw.ext;
        if (rawExt !== raw.ext) fail('纯净底片编码格式前后不一致', 400);
        await writeFile(path.join(mDir, 'fpv_raw', `frame_${String(idx).padStart(6, '0')}.${raw.ext}`), raw.buffer);
        await writeFile(path.join(mDir, 'fpv_hud', `frame_${String(idx).padStart(6, '0')}.png`), hud.buffer);
        meta.has_clean_plate = true;
        meta.raw_ext = rawExt;
        meta.hud_ext = 'png';
      }

      if (fpvField) {
        const fpv = decodeImageDataUrl(fpvField, fail);
        if (fpv.ext !== tpv.ext) fail('第一视角与第三视角编码格式不一致', 400);
        if (!ext) ext = fpv.ext;
        if (ext !== fpv.ext) fail('帧序列编码格式前后不一致', 400);
        await writeFile(path.join(mDir, 'fpv', `frame_${String(idx).padStart(6, '0')}.${ext}`), fpv.buffer);
      }

      if (idx > maxIdx) maxIdx = idx;
    }

    meta.frame_ext = ext;
    meta.tpv_ext = tpvExt;
    meta.frame_count = Math.max(meta.frame_count, maxIdx + 1);
    await atomicJson(path.join(mDir, 'meta.json'), meta);
    return { mission_id: id, frame_count: meta.frame_count, has_clean_plate: Boolean(meta.has_clean_plate) };
  }

  async function synthesizeMission(missionId, input) {
    const id = safeName(missionId);
    const mDir = path.join(missionsDir, id);
    const meta = await readJson(path.join(mDir, 'meta.json'), null);
    if (!meta) fail('侦察任务不存在', 404);
    const tpvExt = meta.tpv_ext || meta.frame_ext;
    if (!meta.frame_count || (!meta.frame_ext && !meta.has_clean_plate) || !tpvExt) {
      fail('未收到任何渲染帧，无法合成视频', 400);
    }

    const ffmpegBin = resolveFfmpegPath();
    if (!ffmpegBin) fail('未找到 FFmpeg，无法合成 MP4 视频', 503);

    const fps = String(meta.fps);

    for (let i = 0; i < meta.frame_count; i += 1) {
      const idxPad = `frame_${String(i).padStart(6, '0')}`;
      try {
        await stat(path.join(mDir, 'tpv', `${idxPad}.${tpvExt}`));
        if (meta.frame_ext) {
          await stat(path.join(mDir, 'fpv', `${idxPad}.${meta.frame_ext}`));
        }
        if (meta.has_clean_plate) {
          await stat(path.join(mDir, 'fpv_raw', `${idxPad}.${meta.raw_ext}`));
          await stat(path.join(mDir, 'fpv_hud', `${idxPad}.png`));
        }
      } catch {
        fail(`帧序列不连续，缺少第 ${i} 帧`, 400);
      }
    }

    let rigUrl = null;
    if (input?.camera_rig && typeof input.camera_rig === 'object') {
      await atomicJson(path.join(mDir, 'camera_rig.json'), input.camera_rig);
      rigUrl = `/api/recon/missions/${id}/rig`;
    }

    meta.status = 'encoding';
    await atomicJson(path.join(mDir, 'meta.json'), meta);

    const podOut = path.join(mDir, VARIANT_FILES.pod_fpv);
    const tpvOut = path.join(mDir, VARIANT_FILES.global_tpv);
    const pipOut = path.join(mDir, VARIANT_FILES.composite_pip);
    const rawOut = path.join(mDir, VARIANT_FILES.raw_fpv);
    const hudMovOut = path.join(mDir, 'hud_fpv.mov');
    const tpvPattern = path.join(mDir, 'tpv', `frame_%06d.${tpvExt}`);

    const commonX264 = [
      '-an',
      '-c:v', 'libx264',
      '-preset', 'veryfast',
      '-crf', '20',
      '-pix_fmt', 'yuv420p',
      '-movflags', '+faststart',
    ];

    try {
      const pipW = evenDim(meta.width * 0.325, 416);
      const pipH = evenDim(pipW * (meta.height / meta.width), 234);

      if (meta.has_clean_plate) {
        const rawPattern = path.join(mDir, 'fpv_raw', `frame_%06d.${meta.raw_ext}`);
        const hudPattern = path.join(mDir, 'fpv_hud', 'frame_%06d.png');
        await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', rawPattern, ...commonX264, rawOut], mDir);
        await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', hudPattern, '-an', '-c:v', 'png', '-pix_fmt', 'rgba', hudMovOut], mDir);

        if (meta.frame_ext) {
          const fpvPattern = path.join(mDir, 'fpv', `frame_%06d.${meta.frame_ext}`);
          await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', fpvPattern, ...commonX264, podOut], mDir);
        } else {
          await runFfmpeg(
            ffmpegBin,
            [
              '-y',
              '-i', rawOut,
              '-i', hudMovOut,
              '-filter_complex', '[0:v][1:v]overlay=0:0:shortest=1,format=yuv420p[v]',
              '-map', '[v]',
              ...commonX264,
              podOut,
            ],
            mDir,
          );
        }

        await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', tpvPattern, ...commonX264, tpvOut], mDir);
        const pipFilter = `[1:v]scale=${pipW}:${pipH},pad=${pipW + 4}:${pipH + 4}:2:2:color=0xc9ff57[pip];[0:v][pip]overlay=W-w-24:H-h-24:shortest=1,format=yuv420p[v]`;
        await runFfmpeg(
          ffmpegBin,
          [
            '-y',
            '-i', tpvOut,
            '-i', podOut,
            '-filter_complex', pipFilter,
            '-map', '[v]',
            ...commonX264,
            pipOut,
          ],
          mDir,
        );
      } else {
        const fpvPattern = path.join(mDir, 'fpv', `frame_%06d.${meta.frame_ext}`);
        await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', fpvPattern, ...commonX264, podOut], mDir);
        await runFfmpeg(ffmpegBin, ['-y', '-framerate', fps, '-start_number', '0', '-i', tpvPattern, ...commonX264, tpvOut], mDir);

        const filter = `[1:v]scale=${pipW}:${pipH},pad=${pipW + 4}:${pipH + 4}:2:2:color=0xc9ff57[pip];[0:v][pip]overlay=W-w-24:H-h-24:shortest=1,format=yuv420p[v]`;
        await runFfmpeg(
          ffmpegBin,
          [
            '-y',
            '-framerate', fps, '-start_number', '0', '-i', tpvPattern,
            '-framerate', fps, '-start_number', '0', '-i', fpvPattern,
            '-filter_complex', filter,
            '-map', '[v]',
            ...commonX264,
            pipOut,
          ],
          mDir,
        );
      }
    } catch (error) {
      meta.status = 'failed';
      meta.error_message = error.message;
      await atomicJson(path.join(mDir, 'meta.json'), meta);
      throw error;
    }

    const discoveries = Array.isArray(input?.discoveries) ? input.discoveries : [];
    const targetRegistry = meta.target_registry || [];
    const durationSec = Math.round((meta.frame_count / meta.fps) * 100) / 100;

    const report = {
      mission_id: id,
      scene_code: meta.scene_code,
      scene_label: meta.scene_label,
      strategy: meta.strategy,
      export_layout: meta.export_layout,
      width: meta.width,
      height: meta.height,
      fps: meta.fps,
      frame_count: meta.frame_count,
      duration_sec: durationSec,
      discovered_count: discoveries.length,
      total_targets: targetRegistry.length,
      min_clearance_m: Number.isFinite(Number(input?.min_clearance_m)) ? Number(input?.min_clearance_m) : 0,
      total_distance_m: Number.isFinite(Number(input?.total_distance_m)) ? Number(input?.total_distance_m) : 0,
      used_fallback_pass: Boolean(input?.used_fallback_pass),
      has_clean_plate: Boolean(meta.has_clean_plate),
      rig_url: rigUrl,
      config: meta.config,
      target_registry: targetRegistry,
      discoveries,
      video_urls: {
        composite_pip: `/api/recon/missions/${id}/video/composite_pip`,
        pod_fpv: `/api/recon/missions/${id}/video/pod_fpv`,
        global_tpv: `/api/recon/missions/${id}/video/global_tpv`,
        ...(meta.has_clean_plate ? { raw_fpv: `/api/recon/missions/${id}/video/raw_fpv` } : {}),
      },
      report_url: `/api/recon/missions/${id}/report`,
      created_at: new Date().toISOString(),
    };

    await atomicJson(path.join(mDir, 'report.json'), report);
    meta.status = 'completed';
    await atomicJson(path.join(mDir, 'meta.json'), meta);

    // Clean up temporary frame image directories now that standard MP4 & lossless HUD streams are generated
    await rm(path.join(mDir, 'fpv'), { recursive: true, force: true }).catch(() => {});
    await rm(path.join(mDir, 'fpv_raw'), { recursive: true, force: true }).catch(() => {});
    await rm(path.join(mDir, 'fpv_hud'), { recursive: true, force: true }).catch(() => {});
    await rm(path.join(mDir, 'tpv'), { recursive: true, force: true }).catch(() => {});

    return report;
  }

  async function listMissions() {
    const dirs = await readdir(missionsDir).catch(() => []);
    const items = [];
    for (const dir of dirs) {
      if (!/^recon_[a-zA-Z0-9_-]+$/.test(dir)) continue;
      const report = await readJson(path.join(missionsDir, dir, 'report.json'), null);
      if (report && report.mission_id) items.push(report);
    }
    return items.sort((a, b) => String(b.created_at || '').localeCompare(String(a.created_at || ''))).slice(0, 20);
  }

  async function handle(req, res, route, url) {
    if (route === '/api/recon/targets/sync' && req.method === 'POST') {
      return json(res, await syncTargets(await body(req)));
    }
    if (route === '/api/recon/targets' && req.method === 'GET') {
      const saved = await readJson(targetsFile, { scene_code: '', scene_label: '', target_registry: [], updated_at: null });
      return json(res, saved);
    }
    if (route === '/api/recon/missions' && req.method === 'GET') {
      return json(res, { missions: await listMissions() });
    }
    if (route === '/api/recon/missions' && req.method === 'POST') {
      return json(res, await createMission(await body(req)), 201);
    }

    const framesMatch = route.match(/^\/api\/recon\/missions\/([^/]+)\/frames$/);
    if (framesMatch && req.method === 'POST') {
      return json(res, await ingestFrames(framesMatch[1], await body(req, 160 * 1024 * 1024)));
    }

    const synthMatch = route.match(/^\/api\/recon\/missions\/([^/]+)\/synthesize$/);
    if (synthMatch && req.method === 'POST') {
      return json(res, await synthesizeMission(synthMatch[1], await body(req)));
    }

    const rigMatch = route.match(/^\/api\/recon\/missions\/([^/]+)\/rig$/);
    if (rigMatch && (req.method === 'GET' || req.method === 'HEAD')) {
      const id = safeName(rigMatch[1]);
      const rigFile = path.join(missionsDir, id, 'camera_rig.json');
      if (url.searchParams.get('download') === '1') {
        res.setHeader('Content-Disposition', `attachment; filename="${id}-camera-rig.json"`);
      }
      return await file(req, res, rigFile);
    }

    const videoMatch = route.match(/^\/api\/recon\/missions\/([^/]+)\/video\/([a-z0-9_]+)$/);
    if (videoMatch && VARIANT_FILES[videoMatch[2]] && (req.method === 'GET' || req.method === 'HEAD')) {
      const id = safeName(videoMatch[1]);
      const variant = videoMatch[2];
      const videoFile = path.join(missionsDir, id, VARIANT_FILES[variant]);
      if (url.searchParams.get('download') === '1') {
        res.setHeader('Content-Disposition', `attachment; filename="${id}-${variant}.mp4"`);
      }
      return await file(req, res, videoFile);
    }

    const reportMatch = route.match(/^\/api\/recon\/missions\/([^/]+)\/report$/);
    if (reportMatch && req.method === 'GET') {
      const id = safeName(reportMatch[1]);
      const report = await readJson(path.join(missionsDir, id, 'report.json'), null);
      if (!report) fail('侦察任务报告不存在', 404);
      if (url.searchParams.get('download') === '1') {
        res.setHeader('Content-Disposition', `attachment; filename="${id}-report.json"`);
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
        return res.end(JSON.stringify(report, null, 2));
      }
      return json(res, report);
    }

    fail('未知的侦察接口', 404);
  }

  return { handle };
}
