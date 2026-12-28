/** Deterministic PRNG, 2D value/FBM/ridged noise, and polyline distance helpers. */

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Quintic fade curve with C2 continuity at grid boundaries. */
function quintic(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/** Mulberry32 deterministic 32-bit PRNG returning values in [0, 1). */
export function mulberry32(seed: number): () => number {
  let state = (Math.trunc(seed) | 0) + 0x6d2b79f5;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Integer lattice hash returning [0, 1). */
export function hash2i(ix: number, iz: number, seed = 0): number {
  let h =
    Math.imul(ix | 0, 374761393) ^
    Math.imul(iz | 0, 668265263) ^
    Math.imul(seed | 0, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Continuous-input deterministic hash returning [0, 1). */
export function hash01(a: number, b = 0, seed = 0): number {
  const s = Math.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

/** 2D gradient-free smooth lattice noise in [-1, 1]. */
export function noise2(x: number, z: number, seed = 0): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const u = quintic(fx);
  const v = quintic(fz);
  const a = hash2i(ix, iz, seed);
  const b = hash2i(ix + 1, iz, seed);
  const c = hash2i(ix, iz + 1, seed);
  const d = hash2i(ix + 1, iz + 1, seed);
  return lerp(lerp(a, b, u), lerp(c, d, u), v) * 2 - 1;
}

/** Normalized 2D fractal Brownian motion in [-1, 1]. */
export function fbm2(x: number, z: number, octaves = 4, seed = 0): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i += 1) {
    sum += amp * noise2(x * freq, z * freq, seed + i * 101);
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return norm > 0 ? sum / norm : 0;
}

/** Ridged multi-octave 2D noise in [0, 1] for mountain crests and rock strata. */
export function ridged2(x: number, z: number, octaves = 4, seed = 0): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i += 1) {
    const n = 1 - Math.abs(noise2(x * freq, z * freq, seed + i * 137));
    sum += amp * n * n;
    norm += amp;
    amp *= 0.5;
    freq *= 2.07;
  }
  return norm > 0 ? sum / norm : 0;
}

export type SegmentHit2D = {
  dist: number;
  cx: number;
  cz: number;
  t: number;
  tangentX: number;
  tangentZ: number;
  segLen: number;
};

/** Closest point and tangent on segment AB in XZ plane. */
export function distToSegment2D(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number,
): SegmentHit2D {
  const dx = bx - ax;
  const dz = bz - az;
  const lenSq = dx * dx + dz * dz;
  if (lenSq < 1e-12) {
    return {
      dist: Math.hypot(px - ax, pz - az),
      cx: ax,
      cz: az,
      t: 0,
      tangentX: 1,
      tangentZ: 0,
      segLen: 0,
    };
  }
  const t = clamp(((px - ax) * dx + (pz - az) * dz) / lenSq, 0, 1);
  const cx = ax + dx * t;
  const cz = az + dz * t;
  const segLen = Math.sqrt(lenSq);
  return {
    dist: Math.hypot(px - cx, pz - cz),
    cx,
    cz,
    t,
    tangentX: dx / segLen,
    tangentZ: dz / segLen,
    segLen,
  };
}

export type PolylineHit2D = {
  dist: number;
  cx: number;
  cz: number;
  tangentX: number;
  tangentZ: number;
  along: number;
};

/** Closest point, unit tangent, and arc-length coordinate along an XZ polyline. */
export function distToPolyline2D(
  px: number,
  pz: number,
  pts: ReadonlyArray<readonly [number, number]>,
): PolylineHit2D {
  let bestDist = Infinity;
  let bestCx = pts[0]?.[0] ?? 0;
  let bestCz = pts[0]?.[1] ?? 0;
  let bestTx = 1;
  let bestTz = 0;
  let bestAlong = 0;
  let accum = 0;

  for (let i = 0; i < pts.length - 1; i += 1) {
    const [ax, az] = pts[i];
    const [bx, bz] = pts[i + 1];
    const hit = distToSegment2D(px, pz, ax, az, bx, bz);
    if (hit.dist < bestDist) {
      bestDist = hit.dist;
      bestCx = hit.cx;
      bestCz = hit.cz;
      bestTx = hit.tangentX;
      bestTz = hit.tangentZ;
      bestAlong = accum + hit.t * hit.segLen;
    }
    accum += hit.segLen;
  }

  return {
    dist: bestDist,
    cx: bestCx,
    cz: bestCz,
    tangentX: bestTx,
    tangentZ: bestTz,
    along: bestAlong,
  };
}
