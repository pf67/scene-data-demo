import test from 'node:test';
import assert from 'node:assert/strict';
import module from 'node:module';
import { existsSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));

// Resolve the same extensionless TypeScript imports used by the sandbox and its street dressing.
module.registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      specifier.startsWith('.') &&
      !path.extname(specifier) &&
      (context.parentURL?.includes('/frontend/src/procedural/') || context.parentURL?.includes('/frontend/src/utils/'))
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
  DEFAULT_PROCEDURAL_SPEC,
  decodeProceduralTag,
  encodeProceduralTag,
  normalizeProceduralSpec,
} = await import('../frontend/src/procedural/terrainField.ts');
const { generateProceduralScene } = await import('../frontend/src/procedural/sceneGenerator.ts');
const {
  buildParkedCivilianCar,
  buildRoadsideShrub,
  buildStandalonePropBuffers,
  buildStreetUtilityCluster,
} = await import('../frontend/src/procedural/buildings.ts');
const { GeoBuilder, MaterialBuckets } = await import('../frontend/src/procedural/geoBuilder.ts');
const {
  EQUIPMENT_LIVERIES,
  PROCEDURAL_EQUIPMENT_DEFS,
  buildProceduralEquipmentBuffers,
  getProceduralEquipmentAssetList,
} = await import('../frontend/src/procedural/equipmentModels.ts');

test('encodeProceduralTag / decodeProceduralTag roundtrips and clamps out-of-range parameters', () => {
  const normalized = normalizeProceduralSpec({
    preset: 'town_canyon',
    seed: -42.8,
    sizeM: 999,
    density: 2.5,
    relief: -0.4,
    roadWidthM: 1.2,
    vegetation: 1.8,
  });
  assert.deepEqual(normalized, {
    preset: 'town_canyon',
    seed: 42,
    sizeM: 260,
    density: 1,
    relief: 0,
    roadWidthM: 4.5,
    vegetation: 1,
  });

  const tag = encodeProceduralTag(DEFAULT_PROCEDURAL_SPEC);
  assert.ok(tag.startsWith('proc:'));
  assert.deepEqual(decodeProceduralTag(tag), DEFAULT_PROCEDURAL_SPEC);
  assert.equal(decodeProceduralTag('scene:VILLAGE_BLENDER'), null);
  assert.equal(decodeProceduralTag(null), null);
});

test('generateProceduralScene is bit-exact deterministic for same seed and varies across seeds', () => {
  const a = generateProceduralScene({ preset: 'village_courtyard', seed: 2026 });
  const b = generateProceduralScene({ preset: 'village_courtyard', seed: 2026 });
  const c = generateProceduralScene({ preset: 'village_courtyard', seed: 3037 });

  assert.equal(a.tag, b.tag);
  assert.deepEqual(a.stats, b.stats);
  assert.deepEqual(a.terrain.positions, b.terrain.positions);
  assert.deepEqual(a.groundSplatRgba, b.groundSplatRgba);
  assert.equal(a.batches.length, b.batches.length);
  for (let i = 0; i < a.batches.length; i += 1) {
    assert.equal(a.batches[i].family, b.batches[i].family);
    assert.deepEqual(a.batches[i].buffers.positions, b.batches[i].buffers.positions);
  }

  assert.notDeepEqual(a.footprints, c.footprints);
  assert.notDeepEqual(a.groundSplatRgba, c.groundSplatRgba);
});

test('the sandbox can initialize street dressing from the same roads as the map', async () => {
  const { buildProceduralThreeScene } = await import('../frontend/src/procedural/proceduralSceneThree.ts');
  const { createSceneDetailDressing } = await import('../frontend/src/utils/sceneDetailDressing.ts');
  const data = generateProceduralScene(DEFAULT_PROCEDURAL_SPEC);
  const scene = buildProceduralThreeScene(data);
  const samples = [];
  const dressing = createSceneDetailDressing(scene, {
    sampleHeight(x, z) {
      samples.push([x, z]);
      return 0;
    },
  });
  try {
    assert.ok(data.roads.length > 0);
    assert.equal(dressing.stats.roadCount, data.roads.length);
    assert.deepEqual(samples, data.roads.flatMap(road => road.points));
  } finally {
    dressing.dispose();
    scene.traverse(obj => {
      obj.geometry?.dispose();
      obj.material?.dispose();
    });
  }
});

test('all 3 presets pass layout audit, finite buffers, unit normals, +Y terrain winding, and valid spawns', () => {
  const configs = [
    { preset: 'village_courtyard', seed: 2026, sizeM: 160, density: 0.72 },
    { preset: 'village_courtyard', seed: 7711, sizeM: 120, density: 1.0 },
    { preset: 'town_canyon', seed: 2026, sizeM: 160, density: 0.8 },
    { preset: 'town_canyon', seed: 5512, sizeM: 120, density: 1.0 },
    { preset: 'mountain_pass', seed: 2026, sizeM: 160, density: 0.75 },
    { preset: 'mountain_pass', seed: 8899, sizeM: 220, density: 0.85 },
  ];

  for (const cfg of configs) {
    const data = generateProceduralScene(cfg);
    assert.ok(
      data.stats.buildingCount >= 8,
      `Expected >= 8 buildings for ${cfg.preset} (${cfg.sizeM}m), got ${data.stats.buildingCount}`,
    );
    assert.equal(data.stats.audit.roadIntrusions, 0, `${cfg.preset} had road intrusions`);
    assert.equal(data.stats.audit.buildingOverlaps, 0, `${cfg.preset} had building overlaps`);
    assert.equal(data.stats.audit.valid, true);
    assert.ok(data.spawnPoints.length >= 6);
    for (const sp of data.spawnPoints) {
      assert.ok(Number.isFinite(sp.x) && Number.isFinite(sp.y) && Number.isFinite(sp.z) && Number.isFinite(sp.yaw));
    }

    // Check terrain vertex attributes and +Y CCW winding on all triangles.
    const { positions, normals, indices } = data.terrain;
    for (let i = 0; i < positions.length; i += 1) {
      assert.ok(Number.isFinite(positions[i]), 'Terrain position must be finite');
      assert.ok(Number.isFinite(normals[i]), 'Terrain normal must be finite');
    }
    for (let i = 0; i < normals.length; i += 3) {
      const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
      assert.ok(len > 0.98 && len < 1.02, `Expected unit terrain normal, got ${len}`);
    }
    for (let t = 0; t < indices.length; t += 3) {
      const ia = indices[t] * 3;
      const ib = indices[t + 1] * 3;
      const ic = indices[t + 2] * 3;
      const abx = positions[ib] - positions[ia];
      const aby = positions[ib + 1] - positions[ia + 1];
      const abz = positions[ib + 2] - positions[ia + 2];
      const acx = positions[ic] - positions[ia];
      const acy = positions[ic + 1] - positions[ia + 1];
      const acz = positions[ic + 2] - positions[ia + 2];
      const ny = abz * acx - abx * acz;
      const nx = aby * acz - abz * acy;
      const nz = abx * acy - aby * acx;
      const nLen = Math.hypot(nx, ny, nz);
      assert.ok(nLen > 0 && ny / nLen > 0.25, `Expected upward +Y terrain winding, got ny/len=${ny / nLen}`);
    }

    // Check merged building/dressing batches.
    assert.ok(data.batches.length >= 4);
    for (const batch of data.batches) {
      const { positions: bp, normals: bn, uvs: bu, colors: bc, vertexCount } = batch.buffers;
      assert.ok(vertexCount > 0 && vertexCount % 3 === 0);
      assert.equal(bp.length, vertexCount * 3);
      assert.equal(bn.length, vertexCount * 3);
      assert.equal(bu.length, vertexCount * 2);
      assert.equal(bc.length, vertexCount * 3);
      for (let i = 0; i < bp.length; i += 1) {
        assert.ok(Number.isFinite(bp[i]) && Number.isFinite(bn[i]) && Number.isFinite(bc[i]));
      }
      for (let i = 0; i < bn.length; i += 3) {
        const len = Math.hypot(bn[i], bn[i + 1], bn[i + 2]);
        assert.ok(len > 0.97 && len < 1.03, `Expected unit batch normal in ${batch.family}, got ${len}`);
      }
    }
  }
});

test('all 8 SCENE_PROPS generate finite standalone procedural buffers grounded near y=0', () => {
  const propCodes = [
    'PROP_BLOCK',
    'PROP_WALL',
    'PROP_CRATE',
    'PROP_WATCHTOWER',
    'PROP_BARRICADE',
    'PROP_FUEL_DEPOT',
    'PROP_ROCK_OUTCROP',
    'PROP_TREE_CLUSTER',
  ];

  for (const code of propCodes) {
    const batches = buildStandalonePropBuffers(code, 42);
    assert.ok(batches.length >= 1, `Expected batches for ${code}`);
    let minY = Infinity;
    let maxY = -Infinity;
    let tris = 0;
    for (const batch of batches) {
      const { positions, triangleCount } = batch.buffers;
      tris += triangleCount;
      for (let i = 0; i < positions.length; i += 3) {
        assert.ok(Number.isFinite(positions[i]) && Number.isFinite(positions[i + 1]) && Number.isFinite(positions[i + 2]));
        minY = Math.min(minY, positions[i + 1]);
        maxY = Math.max(maxY, positions[i + 1]);
      }
    }
    assert.ok(tris > 0, `Expected >0 triangles for ${code}`);
    assert.ok(minY <= 0.05 && minY >= -1.5, `Expected ${code} base near ground, got minY=${minY}`);
    assert.ok(maxY > 0.5, `Expected ${code} height > 0.5m, got maxY=${maxY}`);
  }
});

test('server session API persists and restores proc: ground_texture tags with equipment and props', async (t) => {
  const dataDir = await mkdtemp(path.join(os.tmpdir(), 'scene-proc-session-'));
  const child = spawn(process.execPath, ['server.mjs'], {
    cwd: root,
    env: { ...process.env, PORT: '0', HOST: '127.0.0.1', SCENE_DATA_DIR: dataDir, COMFYUI_URL: '' },
    windowsHide: true,
  });
  t.after(async () => {
    const closed = new Promise((resolve) => child.once('close', resolve));
    child.kill();
    await closed;
    await rm(dataDir, { recursive: true, force: true });
  });

  const base = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Server startup timeout')), 10000);
    child.once('error', reject);
    child.stdout.on('data', (chunk) => {
      const match = chunk.toString().match(/http:\/\/127\.0\.0\.1:\d+/);
      if (match) {
        clearTimeout(timeout);
        resolve(match[0]);
      }
    });
  });

  const tag = encodeProceduralTag({
    preset: 'mountain_pass',
    seed: 4242,
    sizeM: 160,
    density: 0.75,
    relief: 0.8,
    roadWidthM: 7.5,
    vegetation: 0.65,
  });

  const createRes = await fetch(`${base}/api/scene/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title: '山地隘口测试会话',
      ground_texture: tag,
      lighting: { azimuth: 60, elevation: 32, intensity: 4.1, ambient: 0.12, temperature: 5400, fog_density: 0.2 },
      objects: [
        { asset_code: 'Tank_model1', label: '坦克', kind: 'equipment', position: [0, 0.5, 0], rotation: [0, 0.5, 0], scale: [1, 1, 1] },
        { asset_code: 'PROP_WATCHTOWER', label: '石砌碉楼', kind: 'scene_prop', position: [10, 0.5, -8], rotation: [0, 0, 0], scale: [1, 1, 1] },
      ],
    }),
  });
  assert.equal(createRes.status, 200);
  const created = (await createRes.json()).data;
  assert.equal(created.ground_texture, tag);

  const getRes = await fetch(`${base}/api/scene/sessions/${created.id}`);
  assert.equal(getRes.status, 200);
  const restored = (await getRes.json()).data;
  assert.equal(restored.ground_texture, tag);
  assert.deepEqual(decodeProceduralTag(restored.ground_texture), {
    preset: 'mountain_pass',
    seed: 4242,
    sizeM: 160,
    density: 0.75,
    relief: 0.8,
    roadWidthM: 7.5,
    vegetation: 0.65,
  });
  assert.equal(restored.objects.length, 2);
  assert.equal(restored.objects[1].asset_code, 'PROP_WATCHTOWER');
  assert.equal(restored.lighting.weather, 'clear');
  assert.equal(restored.lighting.rain_intensity, 0);
  assert.equal(restored.lighting.wetness, 0);
  assert.equal(restored.lighting.night_mode, false);
  assert.equal(restored.lighting.bloom_strength, 0);

  // P2 all-weather & night lighting persistence.
  const weatherRes = await fetch(`${base}/api/scene/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title: '雨夜全天候会话',
      ground_texture: tag,
      lighting: {
        azimuth: 145,
        elevation: 48,
        intensity: 1.15,
        ambient: 0.34,
        temperature: 7400,
        fog_density: 0.55,
        weather: 'rain',
        rain_intensity: 0.72,
        wetness: 0.85,
        night_mode: true,
        bloom_strength: 0.38,
      },
      objects: [],
    }),
  });
  assert.equal(weatherRes.status, 200);
  const weatherCreated = (await weatherRes.json()).data;
  const weatherGet = await fetch(`${base}/api/scene/sessions/${weatherCreated.id}`);
  assert.equal(weatherGet.status, 200);
  const weatherRestored = (await weatherGet.json()).data;
  assert.equal(weatherRestored.lighting.weather, 'rain');
  assert.equal(weatherRestored.lighting.rain_intensity, 0.72);
  assert.equal(weatherRestored.lighting.wetness, 0.85);
  assert.equal(weatherRestored.lighting.night_mode, true);
  assert.equal(weatherRestored.lighting.bloom_strength, 0.38);
});

test('GeoBuilder.loft sweeps closed cross-section rings with finite positions and unit normals', () => {
  const ringAt = (z, r) => [
    [r, 0, z],
    [0, r, z],
    [-r, 0, z],
    [0, -r, z],
    [r * 0.7, r * 0.7, z],
  ];
  for (const [caps, hard] of [
    [3, true],
    [0, false],
    [2, false],
  ]) {
    const g = new GeoBuilder();
    g.loft([ringAt(-2, 0.05), ringAt(0, 0.8), ringAt(2, 0.4), ringAt(3, 0.01)], caps, hard);
    const buf = g.toBuffers();
    assert.ok(buf.triangleCount >= 20, `Expected >=20 loft triangles, got ${buf.triangleCount}`);
    for (let i = 0; i < buf.positions.length; i += 3) {
      assert.ok(Number.isFinite(buf.positions[i]) && Number.isFinite(buf.positions[i + 1]) && Number.isFinite(buf.positions[i + 2]));
      const nLen = Math.hypot(buf.normals[i], buf.normals[i + 1], buf.normals[i + 2]);
      assert.ok(Math.abs(nLen - 1) < 1e-3, `Expected unit normal from loft, got ${nLen}`);
    }
  }
});

test('all 9 parametric equipment classes generate grounded hard-surface buffers across all 3 liveries', () => {
  const assetList = getProceduralEquipmentAssetList();
  assert.equal(assetList.length, 9);
  assert.ok(assetList.every((a) => a.is_procedural === true && a.has_model === true));

  for (const def of PROCEDURAL_EQUIPMENT_DEFS) {
    const liveryFirstColors = new Set();
    for (const livery of EQUIPMENT_LIVERIES) {
      const built = buildProceduralEquipmentBuffers(def.code, livery.id);
      assert.equal(built.def.code, def.code);
      assert.ok(built.stats.drawCalls >= 2 && built.stats.drawCalls <= 7, `${def.code} drawCalls=${built.stats.drawCalls}`);
      assert.ok(built.stats.triangles >= 400, `${def.code} expected >=400 tris, got ${built.stats.triangles}`);
      assert.ok(Math.abs(built.stats.bounds.min[1]) < 0.02, `${def.code} minY=${built.stats.bounds.min[1]}`);
      assert.ok(built.batches.some((b) => b.slot === 'emissive_light'), `${def.code} missing emissive_light slot`);

      const sizeX = built.stats.bounds.max[0] - built.stats.bounds.min[0];
      const sizeY = built.stats.bounds.max[1] - built.stats.bounds.min[1];
      const sizeZ = built.stats.bounds.max[2] - built.stats.bounds.min[2];
      assert.ok(sizeX >= def.dimensions.width * 0.7 && sizeX <= def.dimensions.width * 1.35, `${def.code} width=${sizeX}`);
      assert.ok(sizeY >= def.dimensions.height * 0.7 && sizeY <= def.dimensions.height * 1.35, `${def.code} height=${sizeY}`);
      assert.ok(sizeZ >= def.dimensions.length * 0.7 && sizeZ <= def.dimensions.length * 1.35, `${def.code} length=${sizeZ}`);

      for (const batch of built.batches) {
        const { positions, normals, uvs, colors } = batch.buffers;
        for (let i = 0; i < positions.length; i += 3) {
          assert.ok(Number.isFinite(positions[i]) && Number.isFinite(positions[i + 1]) && Number.isFinite(positions[i + 2]));
          assert.ok(Number.isFinite(colors[i]) && Number.isFinite(colors[i + 1]) && Number.isFinite(colors[i + 2]));
          const nLen = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
          assert.ok(Math.abs(nLen - 1) < 1e-3, `${def.code}/${batch.slot} non-unit normal ${nLen}`);
        }
        for (let i = 0; i < uvs.length; i += 1) {
          assert.ok(Number.isFinite(uvs[i]));
        }
        if (batch.slot === 'armor_paint') {
          liveryFirstColors.add(`${colors[0].toFixed(3)},${colors[1].toFixed(3)},${colors[2].toFixed(3)}`);
        }
      }
    }
    assert.equal(liveryFirstColors.size, 3, `Expected 3 distinct livery color signatures for ${def.code}`);
  }
});

test('P1 architectural micro-details and street-corner prop clusters keep low draw calls and valid geometry', () => {
  for (const preset of ['village_courtyard', 'town_canyon']) {
    const scene = generateProceduralScene({ preset, seed: 2026 });
    assert.ok(scene.stats.propCount >= 12, `${preset} expected propCount >= 12, got ${scene.stats.propCount}`);
    assert.ok(scene.stats.drawCalls <= 13, `${preset} drawCalls=${scene.stats.drawCalls}`);
    assert.equal(scene.stats.audit.valid, true, `${preset} layout audit failed`);
    assert.ok(scene.stats.triangleCount >= 20000, `${preset} tris=${scene.stats.triangleCount}`);
  }

  const checkBuilderGrounded = (label, fn) => {
    const buckets = new MaterialBuckets();
    fn(buckets);
    const batches = buckets.toBatchList();
    assert.ok(batches.length >= 1, `${label} produced no batches`);
    let minY = Infinity;
    let maxY = -Infinity;
    let tris = 0;
    for (const batch of batches) {
      const { positions, normals, triangleCount } = batch.buffers;
      tris += triangleCount;
      for (let i = 0; i < positions.length; i += 3) {
        assert.ok(
          Number.isFinite(positions[i]) && Number.isFinite(positions[i + 1]) && Number.isFinite(positions[i + 2]),
          `${label} non-finite position`,
        );
        minY = Math.min(minY, positions[i + 1]);
        maxY = Math.max(maxY, positions[i + 1]);
        const nLen = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
        assert.ok(Math.abs(nLen - 1) < 0.03, `${label}/${batch.family} non-unit normal ${nLen}`);
      }
    }
    assert.ok(tris > 0, `${label} expected triangles > 0`);
    assert.ok(minY >= -0.35 && minY <= 0.1, `${label} expected minY near ground, got ${minY}`);
    assert.ok(maxY > 0.5, `${label} expected maxY > 0.5, got ${maxY}`);
  };

  for (const seed of [0, 1, 2]) {
    checkBuilderGrounded(`car-${seed}`, (b) => buildParkedCivilianCar(b, 0, 0, 0, 0.3, seed));
    checkBuilderGrounded(`cluster-${seed}`, (b) => buildStreetUtilityCluster(b, 0, 0, 0, -0.4, seed));
  }
  checkBuilderGrounded('shrub', (b) => buildRoadsideShrub(b, 0, 0, 0, 1.0, 17));
});
