import * as THREE from "three";
import type { Atmosphere } from "./atmosphere";

// A repeatable, seamless noise tile. R carries six scales of billow,
// G carries finer details, BA encode two signed gradients for moving water.
export function createWeatherNoise() {
  const size = 256;
  const field = new Float32Array(size * size);
  const fine = new Float32Array(size * size);
  let seed = 137421;
  const noise = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296 - .5;
  };
  const fade = (t: number) => t * t * (3 - 2 * t);
  for (let cells = 4; cells <= 128; cells *= 2) {
    const grid = Float32Array.from({ length: cells * cells }, noise);
    const get = (x: number, y: number) => grid[(x % cells) + (y % cells) * cells];
    for (let y = 0; y < size; y++) {
      const v = y * cells / size, j = Math.floor(v), ty = fade(v - j);
      for (let x = 0; x < size; x++) {
        const u = x * cells / size, i = Math.floor(u), tx = fade(u - i);
        const a = THREE.MathUtils.lerp(get(i, j), get(i + 1, j), tx);
        const b = THREE.MathUtils.lerp(get(i, j + 1), get(i + 1, j + 1), tx);
        const value = THREE.MathUtils.lerp(a, b, ty);
        field[y * size + x] += value * .68 * Math.pow(4 / cells, .73);
        if (cells >= 16) fine[y * size + x] += value * .68 * Math.pow(16 / cells, .6);
      }
    }
  }
  const rgba = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < field.length; i++) {
    const left = (i & ~255) | ((i + 255) & 255);
    const right = (i & ~255) | ((i + 1) & 255);
    rgba[i * 4] = 128 + 255 * field[i];
    rgba[i * 4 + 1] = 128 + 255 * fine[i];
    rgba[i * 4 + 2] = 128 + 570 * (fine[right] - fine[left]);
    rgba[i * 4 + 3] = 128 + 570 * (fine[(i + size) & 65535] - fine[(i - size) & 65535]);
  }
  const texture = new THREE.DataTexture(new Uint8Array(rgba.buffer), size, size);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

// Only the visible sky draws a solar disc. Reflections get the same diffuse
// sky without a second shadowless sun. Values stay linear through the HDR pass.
const skyFragment = /* glsl */ `
  uniform sampler2D uNoise;
  uniform vec3 uLightDir, uLightColor, uZenith, uHorizon, uGround;
  uniform float uCover, uDusk, uNight, uStorm, uClock, uDisc;
  varying vec3 vDirection;

  float billow(vec2 p) {
    vec2 n = texture2D(uNoise, p).rg;
    vec2 detail = texture2D(uNoise, p * 2.41 + .46).gr;
    float erosion = texture2D(uNoise, p * 6.7 + n.g * .07).g;
    return dot(n, vec2(.65, .16)) + dot(detail, vec2(.064, .081)) + .045 * erosion;
  }

  void main() {
    vec3 dir = normalize(vDirection);
    float y = max(0., dir.y);
    float facing = max(0., dot(uLightDir, dir));
    float height = pow(y, .51);
    float rim = pow(1. - y, 4.);
    vec3 sky = mix(uHorizon, uZenith, 1. - pow(1. - height, 2.1));
    float veil = 1. - smoothstep(.14, .98, uCover);
    vec3 solar = mix(uLightColor, vec3(.11, .17, .3), uNight);
    sky += veil * solar * (.20 * pow(facing, 5.) + .58 * pow(facing, 26.) + 2.6 * pow(facing, 370.));
    sky += uDusk * vec3(2.3, .73, .12) * pow(facing, 4.) * rim;

    // Intersect the view ray with the cloud layer. The rounded denominator
    // bounds sampling near the horizon and the lower hemisphere reflects soil.
    vec2 uv = .145 * dir.xz / sqrt(y * y + .018) - uClock * vec2(.00052, .00019);
    uv += vec2(.48, .72);
    float cloud = billow(uv);
    float edge = .81 - .68 * uCover;
    float coverage = smoothstep(edge - .038, edge + .05, cloud) * smoothstep(.0, .08, y) * smoothstep(0., .08, uCover);
    float thickness = smoothstep(edge - .04, edge + .21, cloud);
    float sunward = billow(uv + uLightDir.xz * .017);
    float edgeLight = clamp(.5 + (cloud - sunward) * 5., .0, 1.);
    vec3 white = mix(vec3(2.8, 2.77, 2.68), vec3(1.32, 1.42, 1.55), uCover);
    white = mix(white, vec3(2.25, 1.12, .58), uDusk);
    vec3 shadow = mix(vec3(.78, .89, 1.06), vec3(.41, .51, .63), uCover);
    shadow = mix(shadow, vec3(.38, .31, .38), uDusk);
    vec3 clouds = mix(white, shadow, clamp(thickness - (edgeLight - .5) * .5, 0., 1.));
    clouds *= (1. - .55 * uStorm) * (.63 + .50 * cloud + .25 * edgeLight);
    clouds = mix(clouds, vec3(.032, .045, .076) * (.62 + .54 * edgeLight - .26 * thickness), uNight);
    clouds += solar * veil * pow(facing, 18.) * (1. - thickness) * .85;
    sky = mix(sky, mix(clouds, uHorizon, rim * .70), coverage);
    float disc = 1. - smoothstep(.0034, .0058, length(dir - uLightDir));
    sky += solar * disc * uDisc * veil * (1. - coverage) * mix(19., 5., uNight);
    gl_FragColor = vec4(mix(uGround, sky, smoothstep(-.12, .0, dir.y)), 1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createWeatherSky(noise: THREE.Texture, clock: THREE.IUniform<number>) {
  const uniforms = {
    uNoise: { value: noise }, uClock: clock,
    uLightDir: { value: new THREE.Vector3() }, uLightColor: { value: new THREE.Color() },
    uZenith: { value: new THREE.Color() }, uHorizon: { value: new THREE.Color() },
    uGround: { value: new THREE.Color() }, uCover: { value: 0 },
    uDusk: { value: 0 }, uNight: { value: 0 }, uStorm: { value: 0 }, uDisc: { value: 1 },
  };
  const material = new THREE.ShaderMaterial({
    uniforms, depthWrite: false, side: THREE.BackSide, fog: false,
    vertexShader: /* glsl */ `
      varying vec3 vDirection;
      void main() {
        vDirection = position;
        vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.);
        gl_Position = p.xyww;
      }`,
    fragmentShader: skyFragment,
  });
  const dome = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), material);
  dome.name = "atmosphere_sky";
  dome.frustumCulled = false;
  dome.renderOrder = 100;
  dome.raycast = () => {};
  const probe = new THREE.Scene();
  probe.add(dome.clone());
  let lastKey = "";
  let map: THREE.WebGLRenderTarget | undefined;

  function update(a: Atmosphere, generator: THREE.PMREMGenerator) {
    uniforms.uLightDir.value.copy(a.direction);
    uniforms.uLightColor.value.copy(a.sun);
    uniforms.uZenith.value.copy(a.zenith);
    uniforms.uHorizon.value.copy(a.horizon);
    uniforms.uGround.value.copy(a.ground);
    uniforms.uCover.value = a.cover;
    uniforms.uDusk.value = a.dusk;
    uniforms.uNight.value = Number(a.night);
    uniforms.uStorm.value = a.rain * .85 + a.snow * .33;
    const key = [...a.direction.toArray(), ...a.sun.toArray(), a.cover, a.dusk, a.snowCover,
      uniforms.uNight.value, uniforms.uStorm.value].map(x => Math.round(x * 25)).join("/");
    if (key !== lastKey || !map) {
      uniforms.uDisc.value = 0;
      try {
        const next = generator.fromScene(probe, 0, .1, 5, { size: 128 });
        map?.dispose();
        map = next;
        lastKey = key;
      } finally {
        uniforms.uDisc.value = 1;
      }
    }
    return map.texture;
  }
  return { dome, update, dispose() {
    map?.dispose();
    dome.geometry.dispose();
    material.dispose();
  } };
}
