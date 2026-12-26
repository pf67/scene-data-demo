import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../frontend/node_modules/three/build/three.module.js';
import { mergeGeometries } from '../frontend/node_modules/three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  LIGHTING_PRESETS as presets, fogRange, lightingFromLink, precipitationPatch, resolveAtmosphere, withWeatherDefaults,
} from '../frontend/src/utils/atmosphere.ts';
import { createWeatherSky, createWeatherNoise } from '../frontend/src/utils/weatherSky.ts';
import { createWeatherField, assignRooms, isRoomGlass, selectStreetView, findLampMounts } from '../frontend/src/utils/weatherField.ts';
import { createWeatherParticleSystem, applyEquipmentPreviewLighting } from '../frontend/src/utils/weatherEffects.ts';
import { createWetReflection } from '../frontend/src/utils/wetReflection.ts';
import { createWeatherSurfaces, Surface, surfaceType } from '../frontend/src/utils/weatherSurfaces.ts';
import { createStreetLighting } from '../frontend/src/utils/streetLighting.ts';
import { rememberWeather, restoreWeather } from '../frontend/src/utils/weatherSession.ts';

test('clouds dim the key light and soften shadows without changing the sun position', () => {
  const clear = resolveAtmosphere({ ...presets.day, cloud_cover: 0 });
  const dark = resolveAtmosphere({ ...presets.day, cloud_cover: 1 });
  assert.ok(dark.direct < .1 * clear.direct);
  assert.ok(dark.shadowRadius > clear.shadowRadius);
  assert.ok(dark.shadowStrength < clear.shadowStrength);
  assert.deepEqual(dark.direction.toArray(), clear.direction.toArray());
  let previous = Infinity;
  for (let i = 0; i <= 100; i++) {
    const light = resolveAtmosphere({ ...presets.sunset, cloud_cover: i / 100 });
    assert.ok(light.direct <= previous);
    assert.ok(Math.abs(light.direction.length() - 1) < 1e-6);
    previous = light.direct;
  }
  assert.ok(resolveAtmosphere(presets.night).direct < .15 * clear.direct);
  assert.ok(resolveAtmosphere(presets.rain).zenith.r < resolveAtmosphere(presets.overcast).zenith.r);
  assert.equal(fogRange(0, 70), null);
  assert.ok(fogRange(.5, 240).near > fogRange(.5, 35).near);
  assert.ok(fogRange(.45, 35).far < fogRange(.15, 35).far);
});

test('old sessions derive absent weather fields while explicit zero and stopped snowfall survive', () => {
  const legacy = { ...presets.overcast, intensity: 1, cloud_cover: undefined, snow_cover: undefined };
  assert.ok(withWeatherDefaults(legacy).cloud_cover > .8);
  assert.equal(withWeatherDefaults({ ...legacy, cloud_cover: 0 }).cloud_cover, 0);
  const night = lightingFromLink('rain-night');
  assert.ok(night.night_mode && night.rain_intensity > 0 && night.wetness > 0);
  const snow = { ...night, ...precipitationPatch(night, 'snow') };
  assert.equal(snow.wetness, 0);
  assert.ok(snow.snow_cover > 0);
  const stopped = resolveAtmosphere({ ...snow, ...precipitationPatch(snow, 'clear') });
  assert.equal(stopped.snow, 0);
  assert.equal(stopped.snowCover, snow.snow_cover);
  assert.equal(resolveAtmosphere({ ...snow, snow_cover: 0 }).snowCover, 0);
  assert.equal(lightingFromLink('constructor'), undefined);
  assert.equal(lightingFromLink('unknown'), undefined);
  assert.equal(presets.night.weather, 'clear');
  assert.equal(lightingFromLink('day').cloud_cover, presets.day.cloud_cover);
});

test('older services only require a local fallback for unsupported fields of the exact saved revision', () => {
  const db = new Map();
  const storage = { setItem: (k, v) => db.set(k, v), getItem: k => db.get(k), removeItem: k => db.delete(k) };
  const intended = { ...presets.snow, weather: 'clear', rain_intensity: 0, cloud_cover: .79, snow_cover: .65 };
  const old = { id: 'weather-test', updated_at: '2026-12-26T11:04:00Z', lighting: { ...intended } };
  delete old.lighting.cloud_cover;
  delete old.lighting.snow_cover;
  assert.equal(rememberWeather(old, intended, storage), 'browser');
  assert.deepEqual(restoreWeather(old, storage), intended);
  assert.equal(restoreWeather({ ...old, updated_at: 'later' }, storage).snow_cover, undefined);
  assert.equal(restoreWeather({ ...old, id: 'other' }, storage).cloud_cover, undefined);
  const current = { ...old, lighting: { ...intended, snow_cover: 0 } };
  assert.equal(restoreWeather(current, storage).snow_cover, 0);
  assert.equal(rememberWeather(current, current.lighting, storage), 'server');
  assert.equal(db.size, 0);
  assert.equal(rememberWeather(old, intended, { setItem() { throw Error('unavailable'); } }), 'incomplete');
});

test('each connected pane has stable occupancy across seams and reloads, excluding cars and frames', () => {
  assert.ok(isRoomGlass('Detail_WindowGlass', 'Detail_Window_Glass'));
  assert.ok(isRoomGlass('proc_glass', 'house_proc_glass'));
  assert.equal(isRoomGlass('Detail_WindowFrame', 'Detail_Window_Frame'), false);
  assert.equal(isRoomGlass('Car_Glass', 'Parked_Cars_Glass'), false);
  assert.equal(isRoomGlass('eq_glass', 'vehicle_window_glass'), false);
  const pieces = Array.from({ length: 96 }, (_, i) =>
    new THREE.BoxGeometry(1.25, 1.46, .07).translate(i * 2, 1.6, 4));
  const glass = new THREE.Mesh(mergeGeometries(pieces));
  const lights = assignRooms(glass);
  assert.ok(lights.length > 20 && lights.length < 78);
  const attr = glass.geometry.getAttribute('roomLight');
  for (let i = 0; i < attr.count; i++) {
    const first = i - (i % 24);
    assert.equal(attr.getX(i), attr.getX(first));
    assert.equal(attr.getY(i), attr.getY(first));
    assert.ok(attr.getZ(i) >= 0 && attr.getZ(i) <= 1);
    assert.ok(attr.getW(i) >= 0 && attr.getW(i) <= 1);
  }
  assert.deepEqual(assignRooms(glass), lights);
  assert.deepEqual(glass.geometry.getAttribute('roomLight').array, attr.array);
});

test('roof field excludes open ground and resets when another scene loads', () => {
  const field = createWeatherField(128);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(12, 5, 9), new THREE.MeshStandardMaterial());
  roof.position.y = 2.5;
  roof.name = 'house_18';
  field.rebuild(roof);
  const pixels = field.texture.image.data;
  assert.ok(Math.abs(pixels[(64 * 128 + 64) * 4] / 255 * field.bounds.w - 5) < .08);
  assert.equal(pixels[(64 * 128 + 80) * 4], 0);
  const version = field.texture.version;
  field.rebuild(roof);
  assert.equal(field.texture.version, version);
  field.rebuild(null);
  assert.equal(pixels.some(n => n), false);
  field.dispose();
});

test('street camera and lamp heads are derived from road geometry and existing pole bases', () => {
  const n = 128;
  const mask = new Float32Array(n * n);
  const heights = new Float32Array(n * n);
  const bounds = new THREE.Vector4(-64, -64, 1 / 128, 32);
  for (let i = 0; i < mask.length; i++) {
    const x = i % n - 64;
    mask[i] = Math.abs(x) < 5 ? 1 : 0;
    heights[i] = Math.abs(x) > 6 ? 6 : 0;
  }
  const street = selectStreetView(heights, mask, bounds, n, [0, 0, 0]);
  assert.ok(Math.abs(street.eye.x) <= 2 && Math.abs(street.target.x) < 5);
  assert.ok(street.eye.y > 1 && street.eye.y < 3);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(.08, .16, 8, 8));
  pole.position.set(6, 4, 0);
  pole.updateMatrixWorld();
  const mounts = findLampMounts([pole], mask, bounds, n);
  assert.equal(mounts.length, 1);
  assert.ok(mounts[0].toward.x < -.95);
  assert.ok(Math.abs(mounts[0].base.x - 6) < .01);
  const lamps = createStreetLighting();
  lamps.set(mounts, true, true, 0);
  const light = lamps.group.children.find(o => o.isSpotLight);
  assert.ok(light.castShadow && light.visible && light.target.position.x < 6);
  lamps.set(mounts, true, false, 0);
  assert.equal(light.visible, false);
  lamps.set([], true, true, 0);
  assert.equal(lamps.group.children.length, 0);
  lamps.dispose();
});

test('one sky lights reflections without an extra solar disc and caches static probes', () => {
  const noise = createWeatherNoise();
  const sky = createWeatherSky(noise, { value: 0 });
  let calls = 0;
  const generator = { fromScene(scene) {
    assert.equal(scene.children[0].material.uniforms.uDisc.value, 0);
    calls++;
    return new THREE.WebGLRenderTarget(16, 16);
  } };
  const map = sky.update(resolveAtmosphere(presets.day), generator);
  assert.equal(sky.dome.material.uniforms.uDisc.value, 1);
  assert.equal(sky.update(resolveAtmosphere({ ...presets.day, wetness: .8 }), generator), map);
  assert.equal(calls, 1);
  sky.update(resolveAtmosphere(presets.rain), generator);
  assert.equal(calls, 2);
  sky.dispose();
  noise.dispose();
});

test('reflection pass caches stationary views, skips dry surfaces and restores helpers and target on failure', () => {
  const mirror = createWetReflection();
  const cam = new THREE.PerspectiveCamera(55, 1.4, .1, 1000);
  cam.position.set(2, 3, 6);
  cam.lookAt(0, 1, -10);
  const scene = new THREE.Scene();
  const helper = new THREE.Group();
  let calls = 0, target = null;
  const renderer = {
    getRenderTarget: () => target, setRenderTarget: value => { target = value; },
    render: (_, reflected) => {
      assert.equal(reflected.position.y, -3);
      assert.ok(reflected.projectionMatrix.elements.every(Number.isFinite));
      assert.equal(helper.visible, false);
      assert.equal(mirror.texture.value, null);
      calls++;
    },
  };
  const draw = wet => mirror.render(renderer, scene, cam, wet, [helper], false, 0);
  draw(0);
  assert.equal(calls, 0);
  draw(1);
  draw(1);
  assert.equal(calls, 1);
  assert.equal(target, null);
  assert.equal(helper.visible, true);
  cam.position.x++;
  draw(1);
  assert.equal(calls, 2);
  renderer.render = () => { throw new Error('test interruption'); };
  mirror.invalidate();
  assert.throws(() => draw(1), /test interruption/);
  assert.equal(helper.visible, true);
  assert.equal(target, null);
  mirror.dispose();
});

test('weather uniforms are reversible, preserve material maps and chain custom equipment shading', () => {
  const field = createWeatherField(32);
  const mirror = createWetReflection();
  const noise = createWeatherNoise();
  const clock = { value: 0 };
  const response = createWeatherSurfaces(noise, clock, field, mirror);
  const mat = new THREE.MeshStandardMaterial({ color: 0x778899, roughness: .85, metalness: .03, map: noise });
  const original = mat.color.clone();
  mat.onBeforeCompile = shader => { shader.uniforms.original = { value: 1 }; };
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(), mat);
  mesh.name = 'Road_Asphalt_Carriageway';
  response.attach(mesh);
  const signature = mat.customProgramCacheKey();
  response.attach(mesh);
  assert.equal(signature, mat.customProgramCacheKey());
  const shader = { ...THREE.ShaderLib.standard, uniforms: {} };
  mat.onBeforeCompile(shader, {});
  assert.equal(shader.uniforms.original.value, 1);
  assert.equal(shader.uniforms.wxType.value, Surface.pavement);
  assert.equal(surfaceType('village_ground', 'Ground_Farmland_Road'), Surface.terrain);
  assert.match(shader.fragmentShader, /#define ROAD_LANES/);
  for (let i = 0; i < 5; i++) {
    response.set(resolveAtmosphere(presets.rain), true);
    assert.ok(shader.uniforms.wxWet.value > 0);
    response.set(resolveAtmosphere(presets.snow), true);
    assert.ok(shader.uniforms.wxSnow.value > 0);
    response.set(resolveAtmosphere(presets.day), true);
  }
  assert.equal(shader.uniforms.wxWet.value, 0);
  assert.equal(shader.uniforms.wxSnow.value, 0);
  assert.equal(mat.color.equals(original), true);
  assert.equal(mat.map, noise);
  assert.equal(mat.roughness, .85);
  assert.equal(mat.metalness, .03);
  response.set(resolveAtmosphere(presets.night), false);
  assert.equal(shader.uniforms.wxEnabled.value, 0);
  mirror.dispose();
  field.dispose();
  noise.dispose();
});

test('precipitation follows a shared clock, respects visibility masks and does not light vehicle glass', () => {
  const field = createWeatherField(16);
  const clock = { value: 0 };
  const particles = createWeatherParticleSystem(field, clock);
  particles.set('rain', .5, false);
  const { group } = particles;
  assert.ok(group.visible && group.userData.gtaoExclude && group.userData.excludeFromOcclusion);
  const count = group.geometry.instanceCount;
  particles.set('rain', 1, true);
  assert.equal(group.geometry.instanceCount, count * 2);
  particles.set('snow', .6, false);
  assert.equal(group.material.uniforms.uSnow.value, 1);
  clock.value = 2;
  assert.equal(group.material.uniforms.uTime.value, 2);
  particles.set('clear', 1, false);
  assert.equal(group.visible, false);
  assert.equal(group.geometry.instanceCount, 0);
  const lamp = new THREE.MeshStandardMaterial({ name: 'eq_emissive_light', emissiveIntensity: .37 });
  const glass = new THREE.MeshStandardMaterial({ name: 'eq_glass' });
  const model = new THREE.Mesh(new THREE.BoxGeometry(), [lamp, glass]);
  applyEquipmentPreviewLighting(model, true);
  assert.ok(lamp.emissiveIntensity > 1);
  assert.equal(glass.emissive.getHex(), 0);
  applyEquipmentPreviewLighting(model, false);
  assert.equal(lamp.emissiveIntensity, .37);
  particles.dispose();
  field.dispose();
});
