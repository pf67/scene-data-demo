import * as THREE from "three";
import type { WeatherKind } from "../api/scene3d";
import type { createWeatherField } from "./weatherField";

const maxParticles = 18500;

// The equipment turntable has its own studio lights and no outdoor field.
// Keep the original tint of the vehicle lamps and never light the windshield.
const lampBaseline = new WeakMap<THREE.MeshStandardMaterial, number>();
export function applyEquipmentPreviewLighting(model: THREE.Object3D, night: boolean) {
  model.traverse(child => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      if (!(mat instanceof THREE.MeshStandardMaterial) || !/emissive_light/i.test(mat.name)) continue;
      const base = lampBaseline.get(mat) ?? mat.emissiveIntensity;
      lampBaseline.set(mat, base);
      mat.emissiveIntensity = night ? Math.max(1.65, base) : base;
    }
  });
}

// World-stationary tiles shared by all cameras. Camera motion changes the
// nearest tile, never the velocity of the drops. Fade each tile at its edge.
const vertexShader = /* glsl */ `
  attribute vec4 seed;
  uniform sampler2D uHeight;
  uniform vec4 uBounds;
  uniform float uTime, uSnow, uAmount, uPixels;
  varying vec2 vPoint;
  varying float vAlpha;

  void main() {
    vPoint = position.xy;
    float rnd = seed.w;
    float speed = mix(8.4 + 3.8 * rnd, .7 + 1.35 * rnd, uSnow);
    vec3 velocity = vec3(1.15 + 1.5 * uAmount, -speed, .64 + .5 * rnd);
    velocity.xz *= mix(1., .47, uSnow);
    float phase = seed.z * 93.2 + uTime * (.64 + rnd);
    vec3 span = mix(vec3(58., 42., 58.), vec3(46., 39., 46.), uSnow);
    vec3 world = seed.xyz * span + velocity * uTime;
    world.xz += uSnow * vec2(sin(phase), cos(phase * 1.24)) * (.28 + .35 * rnd);
    vec3 local = mod(world - cameraPosition + .5 * span, span) - .5 * span;
    world = cameraPosition + local;
    vec2 st = (world.xz - uBounds.xy) * uBounds.z;
    float height = texture2D(uHeight, st).r * uBounds.w;
    if (any(lessThan(st, vec2(0.))) || any(greaterThan(st, vec2(1.)))) height = 0.;
    float dist = length(local);
    vec3 edge = abs(local) / span;
    float fade = 1. - smoothstep(.36, .50, max(edge.x, max(edge.y, edge.z)));
    fade *= smoothstep(1.2, 3.7, dist) * smoothstep(.03, .38, world.y - height);
    vec4 view = viewMatrix * vec4(world, 1.);
    vec4 center = projectionMatrix * view;
    float size = uPixels * projectionMatrix[1][1] * .5 / max(.3, -view.z);
    float halfSize = mix(.0031 + .003 * rnd, .014 + .022 * rnd, uSnow);
    float width = clamp(halfSize * size + .44, .54, mix(1.25, 4.8, uSnow));
    vec3 fall = mat3(viewMatrix) * velocity;
    vec2 flow = fall.xy - view.xy * fall.z / min(-.2, view.z);
    vec2 axis = normalize(flow + vec2(.00001));
    float lengthPx = min(22., size * length(flow) * (.007 + .007 * uAmount));
    float extent = mix(max(width, lengthPx), width * (.94 + .22 * cos(phase)), uSnow);
    vec2 px = position.x * vec2(axis.y, -axis.x) * width + position.y * axis * extent;
    vec2 xy = vec2(projectionMatrix[0][0] / projectionMatrix[1][1], 1.);
    center.xy += px * xy * 2. * center.w / uPixels;
    gl_Position = center;
    vAlpha = fade * (.42 + .58 * rnd) * mix(.43, .84, uSnow) * (.65 + .35 * uAmount);
  }
`;

const fragmentShader = /* glsl */ `
  uniform float uSnow;
  uniform vec3 uColor;
  varying vec2 vPoint;
  varying float vAlpha;
  void main() {
    float r = length(vPoint);
    float rain = (1. - smoothstep(.05, .95, abs(vPoint.x))) * (1. - smoothstep(.36, 1., abs(vPoint.y)));
    float flake = 1. - smoothstep(.21, 1., r);
    float alpha = mix(rain, flake, uSnow) * vAlpha;
    if (alpha < .004) discard;
    gl_FragColor = vec4(uColor, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createWeatherParticleSystem(field: ReturnType<typeof createWeatherField>, clock: THREE.IUniform<number>) {
  const geo = new THREE.InstancedBufferGeometry();
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  geo.setAttribute("position", new THREE.Float32BufferAttribute([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0], 3));
  const seeds = new Float32Array(maxParticles * 4);
  let seed = 7349;
  for (let i = 0; i < seeds.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    seeds[i] = seed / 4294967296;
  }
  geo.setAttribute("seed", new THREE.InstancedBufferAttribute(seeds, 4));
  const uniforms = {
    uTime: clock, uBounds: { value: field.bounds }, uHeight: { value: field.texture },
    uAmount: { value: 0 }, uSnow: { value: 0 }, uColor: { value: new THREE.Color() }, uPixels: { value: 800 },
  };
  const mat = new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader,
    transparent: true, depthWrite: false, depthTest: true, side: THREE.DoubleSide, forceSinglePass: true });
  const group = new THREE.Mesh(geo, mat);
  group.name = "weather_particles";
  group.visible = false;
  group.frustumCulled = false;
  group.renderOrder = 30;
  group.raycast = () => {};
  group.userData.gtaoExclude = true;
  group.userData.excludeFromOcclusion = true;
  const viewport = new THREE.Vector4();
  group.onBeforeRender = (renderer) => {
    uniforms.uPixels.value = Math.max(1, renderer.getCurrentViewport(viewport).w);
  };

  function set(weather: WeatherKind, intensity: number, night: boolean) {
    const strength = THREE.MathUtils.clamp(intensity, 0, 1);
    group.visible = weather !== "clear" && strength > .001;
    const snow = weather === "snow";
    uniforms.uSnow.value = Number(snow);
    uniforms.uAmount.value = strength;
    uniforms.uColor.value.setHex(snow ? 0xf2f6ff : 0xc1d1df).multiplyScalar(night ? .24 : 1.15);
    geo.instanceCount = group.visible ? Math.round(maxParticles * strength * (snow ? .73 : 1)) : 0;
  }
  return { group, set, dispose() { geo.dispose(); mat.dispose(); } };
}
