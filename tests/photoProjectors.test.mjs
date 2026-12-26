import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../frontend/node_modules/three/build/three.module.js';
import { readPhotoProjectors } from '../frontend/src/photoProjectors.ts';

const camera = {
  texture: 0, depthTexture: 1, depthScale: 0.01, depthErrorRange: 0.3,
  eye: [0, 0, 10], rotation: [1, 0, 0, 0, -1, 0, 0, 0, -1],
  size: [640, 480], intrinsics: [300, 240, 300, 250],
};

function load(cameras = [camera]) {
  const textures = [new THREE.Texture(), new THREE.Texture()];
  return readPhotoProjectors({
    getDependency: async (_, i) => textures[i],
  }, { version: 1, cameras }, 8);
}

function shaderFor(material) {
  const { vertexShader, fragmentShader } = material.isMeshBasicMaterial ? THREE.ShaderLib.basic : THREE.ShaderLib.standard;
  const shader = { vertexShader, fragmentShader, uniforms: {} };
  material.onBeforeCompile(shader);
  return shader;
}

test('projectors ignore invalid or missing camera data and preserve the source intrinsics', async () => {
  assert.equal(await load([{ ...camera, depthScale: 0 }, { ...camera, texture: 9 }]), null);
  const p = await load([{ ...camera, eye: [] }, camera]);
  assert.deepEqual(p.reference.size, [640, 480]);
  assert.deepEqual(p.reference.principal, [300 / 640, 250 / 480]);
  assert.equal(p.reference.focalRatio, 1.25);
  assert.equal(p.reference.fov, 90);
  assert.equal(p.reference.up[1], 1);
  p.dispose();
});

test('projected PBR retains original maps, cutouts and a reusable unmodified relighting material', async () => {
  const p = await load();
  const base = new THREE.MeshStandardMaterial({
    map: new THREE.Texture(), normalMap: new THREE.Texture(), roughness: 0.72, metalness: 0.13,
  });
  const projected = p.projectedPBR(base);
  assert.notEqual(projected, base);
  assert.equal(p.projectedPBR(base), projected);
  for (const key of ['map', 'normalMap', 'roughness', 'metalness']) assert.equal(projected[key], base[key]);
  assert.equal(base.userData.photoProjectors, undefined);
  const leaves = base.clone();
  leaves.alphaTest = 0.45;
  const masked = p.projectedPBR(leaves);
  assert.equal(masked.alphaTest, leaves.alphaTest);
  assert.notEqual(masked.customProgramCacheKey(), projected.customProgramCacheKey());
  const { uniforms, fragmentShader } = shaderFor(projected);
  const blend = fragmentShader.indexOf('float photoCoverage');
  assert.ok(blend > fragmentShader.indexOf('#include <tonemapping_fragment>'));
  assert.ok(blend < fragmentShader.indexOf('#include <colorspace_fragment>'));
  assert.equal(uniforms.uImage0.value.colorSpace, THREE.SRGBColorSpace);
  assert.equal(uniforms.uImage0.value.anisotropy, 8);
  assert.equal(uniforms.uDepth0.value.colorSpace, THREE.NoColorSpace);
  assert.equal(uniforms.uDepth0.value.minFilter, THREE.NearestFilter);
  assert.equal(uniforms.uDepth0.value.generateMipmaps, false);
  assert.equal(fragmentShader.match(/uniform sampler2D u(Image|Depth)\d/g).length, 2);
  p.dispose();
});

test('camera motion fades leaf cards first, then PBR overlays, while calibrated photos retain their own weighting', async () => {
  const p = await load();
  const { uniforms } = shaderFor(p.projectedPBR(new THREE.MeshStandardMaterial()));
  const rank = uniforms.uRank0.value;
  const turn = angle => p.update(new THREE.Vector3(...camera.eye)
    .applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(angle)));
  turn(0);
  assert.deepEqual(rank.toArray(), [1, 1, 1]);
  turn(3);
  assert.ok(rank.z > 0 && rank.z < rank.y && rank.y < 1);
  turn(6);
  assert.equal(rank.z, 0);
  assert.ok(rank.y > 0 && rank.y < 1);
  turn(30);
  assert.deepEqual(rank.toArray(), [1, 0, 0]);
  turn(180);
  assert.deepEqual(rank.toArray(), [1, 0, 0]);
  turn(0);
  assert.deepEqual(rank.toArray(), [1, 1, 1]);
  p.dispose();
});

test('calibrated views still bind independent reference and paired photo banks', async () => {
  const p = await load([camera, { ...camera, eye: [10, 0, 0] }, { ...camera, paired: true }]);
  const mat = new THREE.MeshBasicMaterial({ toneMapped: false });
  p.bind(mat);
  const { fragmentShader, uniforms } = shaderFor(mat);
  assert.equal(fragmentShader.match(/uniform sampler2D u(Image|Depth)\d/g).length, 6);
  p.update(new THREE.Vector3(10, 0, 0));
  assert.equal(uniforms.uEye0.value.x, 10);
  assert.equal(uniforms.uRank2.value.x, 0);
  p.update(new THREE.Vector3(...camera.eye));
  assert.equal(uniforms.uEye0.value.z, 10);
  assert.equal(uniforms.uRank2.value.x, 1);
  p.dispose();
});
