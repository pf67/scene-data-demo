import * as THREE from "three";
import type { Atmosphere } from "./atmosphere";
import type { createWeatherField } from "./weatherField";
import type { createWetReflection } from "./wetReflection";

export const Surface = {
  solid: 0, pavement: 1, terrain: 2, plant: 3, glass: 4, finish: 5, sign: 6, lamp: 7, vehicleLight: 8,
} as const;

export function surfaceType(mesh: string, material: string, equipment = false) {
  const id = (material + " " + mesh).toLowerCase();
  if (/emissive_light/.test(id)) return Surface.vehicleLight;
  if (/headlight|taillight|glass|windowpane|windshield|solarcollector/.test(id)) return Surface.glass;
  if (/shop_?sign/.test(id)) return Surface.sign;
  if (/bulb|lantern|lamp_light/.test(id)) return Surface.lamp;
  if (/tree|crown|shrub|foliage|leaf|leaves|grass/.test(id)) return Surface.plant;
  if (/car_|parked|vehicle|windowframe|window_frame|metal|steel|eq_|rubber/.test(id) || equipment) return Surface.finish;
  if (/ground|terrain|horizon|meadow|skirt/.test(id)) return Surface.terrain;
  if (/road|asphalt|pavement|apron|paving/.test(id)) return Surface.pavement;
  return Surface.solid;
}

const declarations = /* glsl */ `
  uniform sampler2D wxField, wxNoise, wxMirror;
  uniform mat4 wxMirrorMatrix;
  uniform vec4 wxBounds;
  uniform vec3 wxSun;
  uniform float wxEnabled, wxType, wxWet, wxRain, wxSnow, wxNight, wxDusk, wxClock;
  uniform float wxReflect, wxCloud;
  #ifdef ROOM_PANES
    varying vec4 vRoom;
  #endif
`;

// Compute exposure from the undisturbed surface normal. A brick or slate
// normal map shouldn't turn the sides of a wall into horizontal snow shelves.
const surfaces = /* glsl */ `
  vec3 wxPos = cameraPosition - vViewPosition * mat3(viewMatrix);
  vec3 wxN = nonPerturbedNormal * mat3(viewMatrix);
  float wxUp = max(wxN.y, 0.);
  vec2 wxXZ = wxPos.xz;
  // Sample just outside the facade. Sampling the wall/roof boundary cuts
  // diagonal walls into alternating bands of interior and exterior lighting.
  vec2 wxUV = (wxXZ - wxBounds.xy) * wxBounds.z + wxN.xz / vec2(textureSize(wxField, 0)) * 1.6;
  vec3 wxSite = texture2D(wxField, wxUV).rgb;
  if (any(lessThan(wxUV, vec2(0.))) || any(greaterThan(wxUV, vec2(1.)))) wxSite = vec3(0.);
  float wxShelter = smoothstep(.29, .95, wxSite.r * wxBounds.w - wxPos.y);
  float wxExposed = (1. - wxShelter) * (1. - wxSite.g * .52);
  float wxPool = 0.;
  float wxDust = 0.;
  vec2 wxRipple = vec2(0.);
  bool wxRoad = wxType == 1.;
  bool wxFieldGround = wxType == 2.;
  bool wxLeaves = wxType == 3.;
  if (wxEnabled > .5 && (wxWet > .001 || wxSnow > .001)) {
    vec2 noiseUV = wxXZ * .031 + vec2(.021, .043) * wxPos.y;
    vec2 patchNoise = texture2D(wxNoise, noiseUV).rg;
    vec2 detail = texture2D(wxNoise, noiseUV * 4.1 + .33).rg;
    float variability = dot(patchNoise, vec2(.38, .29)) + dot(detail, vec2(.15, .18));
    float green = smoothstep(.0, .056, diffuseColor.g - .5 * (diffuseColor.r + diffuseColor.b));
    float hard = wxRoad ? 1. : (wxFieldGround ? .9 * (1. - green) : .0);
    float tracks = 0.;
    float bank = 0.;
    #if defined(ROAD_LANES) && defined(USE_MAP)
      // The road atlas runs from one curb to the other in U. Two wheel
      // paths per lane clear the snow, with softer deposits at the curbs.
      float across = abs(vMapUv.x - .5 + .026 * (patchNoise.g - .5));
      float wheel = abs(abs(across - .245) - .087);
      tracks = 1. - smoothstep(.012, .067, wheel + .011 * (detail.g - .5));
      bank = smoothstep(.35, .495, across);
    #endif
    // Water absorbs diffuse light and smooths the surface. A wet mineral
    // remains a dielectric, so never raise its metallic response.
    if (wxWet > .001) {
      float exposure = mix(.25, 1., wxExposed);
      float film = wxWet * exposure * (.28 + .72 * wxUp) * (.68 + variability * .55);
      float soak = wxLeaves ? .16 : (wxType == 4. || wxType == 5. ? .08 : .41 + .19 * hard);
      wxPool = hard * smoothstep(.94, .998, wxUp) * (1. - wxShelter) * (1. - .28 * tracks)
        * smoothstep(.25, .84, wxWet) * smoothstep(.80 - .53 * wxWet, .95 - .53 * wxWet, variability);
      diffuseColor.rgb *= (1. - film * soak) * (1. - .23 * wxPool);
      roughnessFactor = mix(roughnessFactor, min(roughnessFactor, wxLeaves ? .38 : .30), min(film, 1.));
      roughnessFactor = mix(roughnessFactor, .105, wxPool);
      if (wxPool > .01) {
        vec2 wind = vec2(.13, .05) * wxClock;
        vec2 waves = texture2D(wxNoise, wxXZ * .19 - wind).ba
                   + texture2D(wxNoise, wxXZ.yx * .27 + wind * .81).ab - vec2(1.);
        wxRipple = waves * (.002 + .012 * wxRain) * wxPool;
        vec3 waterNormal = normalize(wxN + vec3(wxRipple.x, 0., wxRipple.y) * 2.8);
        normal = normalize(mix(normal, mat3(viewMatrix) * waterNormal, wxPool * .96));
      }
    }
    if (wxSnow > .001 && wxType != 4. && wxType != 6.) {
      float slope = smoothstep(.38, .9, wxUp + .21 * (detail.y - .5));
      if (wxLeaves) slope = smoothstep(.0, .83, wxUp + .2 * (detail.y - .5));
      float depth = wxSnow + (variability - .5) * 1.85 + (detail.x - .5) * .39;
      float clearance = wxRoad ? .44 + .34 * tracks - .31 * bank : (wxFieldGround ? (.09 + .23 * hard) : .0);
      wxDust = smoothstep(.07 + clearance, .55 + clearance, depth) * slope
        * smoothstep(.0, .16, wxSnow) * (1. - wxShelter) * (1. - wxSite.g * .55);
      if (wxLeaves) wxDust *= .78;
      vec3 frost = vec3(.82, .86, .90) * (.88 + .20 * detail.g - .16 * tracks);
      diffuseColor.rgb = mix(diffuseColor.rgb, frost, wxDust);
      metalnessFactor *= 1. - wxDust;
      roughnessFactor = mix(roughnessFactor, .79, wxDust);
      normal = normalize(mix(normal, nonPerturbedNormal, wxDust * .67));
      wxPool *= 1. - wxDust;
    }
  }
  if (wxEnabled > .5 && (wxNight > .0 || wxDusk > .0)) {
    float lampPower = wxNight + .26 * wxDusk;
    #ifdef ROOM_PANES
      // The recess, glass and frame are separate meshes. Illuminate only
      // glass, with a soft sill shadow and a few cooler, curtained rooms.
      float seed = vRoom.y;
      float curtains = .88 + .12 * cos(vRoom.z * (16. + seed * 17.) + seed * 31.);
      float border = min(min(vRoom.z, 1. - vRoom.z), min(vRoom.w, 1. - vRoom.w));
      float lamp = vRoom.x * (.46 + .54 * smoothstep(.0, .15, border)) * curtains;
      lamp *= (.69 + .48 * vRoom.w) * (wxNight + wxDusk * .30 * smoothstep(.44, 1.3, vRoom.x));
      vec3 warm = mix(vec3(1., .41, .13), vec3(1., .77, .47), seed);
      vec3 tint = mix(warm, vec3(.69, .83, 1.), smoothstep(.83, .99, seed));
      totalEmissiveRadiance += tint * lamp * 1.13;
    #endif
    if (wxType == 6.) totalEmissiveRadiance += (diffuseColor.rgb + .055) * lampPower * 1.85;
    if (wxType == 7.) totalEmissiveRadiance += vec3(2.45, 1.21, .43) * lampPower;
    if (wxType == 8.) totalEmissiveRadiance *= 1. + 3.5 * lampPower;
  }
`;

const illumination = /* glsl */ `
  if (wxEnabled > .5) {
    // The same projected cloud layer crosses roofs and the ground. Use
    // world coordinates so rotating the camera cannot move a cloud shadow.
    vec2 cloudUV = (wxXZ + wxSun.xz * (720. - wxPos.y) / max(.12, wxSun.y)) * (.145 / 720.)
                   + vec2(.48, .72) - wxClock * vec2(.00052, .00019);
    float shadow = smoothstep(.81 - .68 * wxCloud, .94 - .68 * wxCloud, texture2D(wxNoise, cloudUV).r);
    float transmission = 1. - shadow * .31 * smoothstep(.0, .28, wxCloud) * (1. - smoothstep(.62, .97, wxCloud));
    reflectedLight.directDiffuse *= transmission;
    reflectedLight.directSpecular *= transmission;
    float contact = 1. - .52 * wxSite.g * (1. - wxShelter) * mix(.32, 1., wxUp);
    reflectedLight.indirectDiffuse *= contact;
    if (wxNight > .0 || wxDusk > .0) {
      float falloff = (1. - smoothstep(.4, 3.8, wxPos.y)) * mix(.24, 1., wxUp);
      reflectedLight.indirectDiffuse += vec3(1., .46, .16) * diffuseColor.rgb * wxSite.b
        * falloff * (.92 * wxNight + .1 * wxDusk);
    }
    if (wxPool > .01 && wxReflect > .5 && abs(wxPos.y) < .085) {
      vec4 clip = wxMirrorMatrix * vec4(wxPos.x, 0., wxPos.z, 1.);
      vec2 uvMirror = clip.xy / max(.001, clip.w) * .5 + .5 + wxRipple;
      vec2 edge = min(uvMirror, 1. - uvMirror);
      float visible = smoothstep(.0, .055, min(edge.x, edge.y));
      float cosView = clamp(dot(normal, normalize(vViewPosition)), .0, 1.);
      float fresnel = .021 + .91 * pow(1. - cosView, 5.);
      vec3 reflected = textureLod(wxMirror, uvMirror, 2.3 - 1.82 * wxPool).rgb;
      float amount = visible * wxPool;
      reflectedLight.indirectSpecular = mix(reflectedLight.indirectSpecular, reflected * fresnel, amount);
      reflectedLight.indirectDiffuse *= 1. - amount * fresnel;
    }
  }
`;

/** Keep original textures, alpha cutouts and material properties untouched.
 * Weather toggles change uniforms; they don't clone materials or accumulate
 * changes when a session or preset is applied repeatedly. */
export function createWeatherSurfaces(
  noise: THREE.Texture, clock: THREE.IUniform<number>, field: ReturnType<typeof createWeatherField>,
  mirror: ReturnType<typeof createWetReflection>,
) {
  const shared = {
    wxWet: { value: 0 }, wxSnow: { value: 0 }, wxRain: { value: 0 }, wxNight: { value: 0 },
    wxEnabled: { value: 0 }, wxCloud: { value: 0 }, wxDusk: { value: 0 },
    wxNoise: { value: noise }, wxClock: clock, wxField: { value: field.texture },
    wxBounds: { value: field.bounds }, wxSun: { value: new THREE.Vector3() },
    wxMirror: mirror.texture, wxReflect: mirror.enabled, wxMirrorMatrix: { value: mirror.matrix },
  };
  const prepared = new WeakSet<THREE.Material>();
  function attach(root: THREE.Object3D | null, equipment = false) {
    root?.traverse(child => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh) return;
      for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        if (!(mat instanceof THREE.MeshStandardMaterial) || prepared.has(mat)) continue;
        const type = surfaceType(mesh.name, mat.name, equipment);
        const room = type === Surface.glass && !!mesh.geometry.getAttribute("roomLight");
        const lanes = /road_asphalt_carriageway/i.test(mesh.name);
        const compile = mat.onBeforeCompile.bind(mat);
        const key = mat.customProgramCacheKey();
        mat.customProgramCacheKey = () => key + (room ? ":weather-room" : lanes ? ":weather-road" : ":weather");
        mat.onBeforeCompile = (shader, renderer) => {
          compile(shader, renderer);
          Object.assign(shader.uniforms, shared, { wxType: { value: type } });
          if (room) {
            shader.vertexShader = "attribute vec4 roomLight; varying vec4 vRoom;\n" +
              shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n vRoom = roomLight;");
          }
          shader.fragmentShader = (room ? "#define ROOM_PANES\n" : lanes ? "#define ROAD_LANES\n" : "") + declarations +
            shader.fragmentShader
              .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n" + surfaces)
              .replace("#include <aomap_fragment>", "#include <aomap_fragment>\n" + illumination);
        };
        mat.needsUpdate = true;
        prepared.add(mat);
      }
    });
  }
  function set(a: Atmosphere, enabled: boolean) {
    shared.wxEnabled.value = Number(enabled);
    shared.wxSun.value.copy(a.direction);
    shared.wxWet.value = a.wet;
    shared.wxSnow.value = a.snowCover;
    shared.wxRain.value = a.rain;
    shared.wxNight.value = Number(a.night);
    shared.wxCloud.value = a.cover;
    shared.wxDusk.value = a.dusk;
  }
  return { attach, set };
}
