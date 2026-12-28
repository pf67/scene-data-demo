/** Pure-TS explicit-normal geometry builder and baked vertex-shading pipeline adapted from majo-no-tabitabi's GeoBuilder. */

import { clamp, hash01, noise2, smoothstep } from "./noise";

export type Vec3 = readonly [number, number, number];
export type Vec2 = readonly [number, number];

export type MaterialFamily =
  | "plaster"
  | "brick"
  | "stone"
  | "timber"
  | "roof_tile"
  | "roof_slate"
  | "metal"
  | "glass"
  | "cloth"
  | "foliage"
  | "bark"
  | "rock";

export const MATERIAL_FAMILIES: readonly MaterialFamily[] = [
  "plaster",
  "brick",
  "stone",
  "timber",
  "roof_tile",
  "roof_slate",
  "metal",
  "glass",
  "cloth",
  "foliage",
  "bark",
  "rock",
];

export type RawMeshBuffers = {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  colors: Float32Array;
  vertexCount: number;
  triangleCount: number;
};

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Convert 24-bit sRGB hex color to linear RGB [0..1] triple for Three.js vertexColors. */
export function hexToLinearRgb(hex: number, gain = 1): [number, number, number] {
  const r = srgbToLinear(((hex >> 16) & 255) / 255) * gain;
  const g = srgbToLinear(((hex >> 8) & 255) / 255) * gain;
  const b = srgbToLinear((hex & 255) / 255) * gain;
  return [r, g, b];
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  return len > 1e-9 ? [x / len, y / len, z / len] : [0, 1, 0];
}

function cross3(a: Vec3, b: Vec3, c: Vec3): [number, number, number] {
  const abx = b[0] - a[0];
  const aby = b[1] - a[1];
  const abz = b[2] - a[2];
  const acx = c[0] - a[0];
  const acy = c[1] - a[1];
  const acz = c[2] - a[2];
  return [
    aby * acz - abz * acy,
    abz * acx - abx * acz,
    abx * acy - aby * acx,
  ];
}

/** World-aligned box-projection UV coordinates derived from position and outward normal. */
function projectBoxUv(p: Vec3, n: Vec3, scale: number): [number, number] {
  const ax = Math.abs(n[0]);
  const ay = Math.abs(n[1]);
  const az = Math.abs(n[2]);
  if (ay >= ax && ay >= az) return [p[0] * scale, p[2] * scale];
  if (ax >= az) return [p[2] * scale, p[1] * scale];
  return [p[0] * scale, p[1] * scale];
}

/**
 * Accumulates non-indexed triangles with explicit normals, box-projected UVs, and linear vertex colors.
 * Flat faces maintain crisp arris normals while lathe/tube/squad segments interpolate smoothly.
 */
export class GeoBuilder {
  readonly p: number[] = [];
  readonly n: number[] = [];
  readonly u: number[] = [];
  readonly c: number[] = [];
  private col: [number, number, number] = [1, 1, 1];
  private uvScale = 0.45;

  get tris(): number {
    return this.p.length / 9;
  }

  get vertices(): number {
    return this.p.length / 3;
  }

  setUvScale(scale: number): this {
    this.uvScale = scale;
    return this;
  }

  colorHex(hex: number, gain = 1): this {
    this.col = hexToLinearRgb(hex, gain);
    return this;
  }

  colorLinear(r: number, g: number, b: number): this {
    this.col = [r, g, b];
    return this;
  }

  v(p: Vec3, n: Vec3, gain = 1, uv?: Vec2): void {
    this.p.push(p[0], p[1], p[2]);
    this.n.push(n[0], n[1], n[2]);
    const coord = uv ?? projectBoxUv(p, n, this.uvScale);
    this.u.push(coord[0], coord[1]);
    this.c.push(this.col[0] * gain, this.col[1] * gain, this.col[2] * gain);
  }

  /** Flat triangle; auto-orients winding so geometric cross product aligns with `out` when provided. */
  tri(a: Vec3, b: Vec3, c: Vec3, out?: Vec3, gain = 1): void {
    let bx = b;
    let cx = c;
    let cr = cross3(a, bx, cx);
    if (out && cr[0] * out[0] + cr[1] * out[1] + cr[2] * out[2] < 0) {
      bx = c;
      cx = b;
      cr = [-cr[0], -cr[1], -cr[2]];
    }
    const n = normalize3(cr[0], cr[1], cr[2]);
    this.v(a, n, gain);
    this.v(bx, n, gain);
    this.v(cx, n, gain);
  }

  /** Flat convex quad a-b-c-d oriented toward `out` (inferred from diagonals if omitted). */
  quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, out?: Vec3, gain = 1): void {
    let dir = out;
    if (!dir) {
      const acx = c[0] - a[0];
      const acy = c[1] - a[1];
      const acz = c[2] - a[2];
      const bdx = d[0] - b[0];
      const bdy = d[1] - b[1];
      const bdz = d[2] - b[2];
      dir = [acy * bdz - acz * bdy, acz * bdx - acx * bdz, acx * bdy - acy * bdx];
    }
    this.tri(a, b, c, dir, gain);
    this.tri(a, c, d, dir, gain);
  }

  /** Smooth quad with per-corner normals and optional per-corner color gain multipliers. */
  squad(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    nd: Vec3,
    gains?: readonly [number, number, number, number],
  ): void {
    const g0 = gains ? gains[0] : 1;
    const g1 = gains ? gains[1] : 1;
    const g2 = gains ? gains[2] : 1;
    const g3 = gains ? gains[3] : 1;
    const emit = (p0: Vec3, p1: Vec3, p2: Vec3, n0: Vec3, n1: Vec3, n2: Vec3, k0: number, k1: number, k2: number) => {
      const cr = cross3(p0, p1, p2);
      const nx = n0[0] + n1[0] + n2[0];
      const ny = n0[1] + n1[1] + n2[1];
      const nz = n0[2] + n1[2] + n2[2];
      if (cr[0] * nx + cr[1] * ny + cr[2] * nz < 0) {
        this.v(p0, n0, k0);
        this.v(p2, n2, k2);
        this.v(p1, n1, k1);
      } else {
        this.v(p0, n0, k0);
        this.v(p1, n1, k1);
        this.v(p2, n2, k2);
      }
    };
    emit(a, b, c, na, nb, nc, g0, g1, g2);
    emit(a, c, d, na, nc, nd, g0, g2, g3);
  }

  /** Axis-aligned box [x0..x1, y0..y1, z0..z1] skipping faces listed in `skip` ('px','nx','py','ny','pz','nz'). */
  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, skip = ""): void {
    if (!skip.includes("px")) {
      this.quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [1, 0, 0]);
    }
    if (!skip.includes("nx")) {
      this.quad([x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0], [-1, 0, 0]);
    }
    if (!skip.includes("py")) {
      this.quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [0, 1, 0]);
    }
    if (!skip.includes("ny")) {
      this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0]);
    }
    if (!skip.includes("pz")) {
      this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1]);
    }
    if (!skip.includes("nz")) {
      this.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1]);
    }
  }

  /** Box centered at (cx, cy, cz) with full dimensions (w, h, d). */
  centeredBox(cx: number, cy: number, cz: number, w: number, h: number, d: number, skip = ""): void {
    this.box(cx - w / 2, cy - h / 2, cz - d / 2, cx + w / 2, cy + h / 2, cz + d / 2, skip);
  }

  /** Box with chamfered top edges for copings, sills, and plinth caps. */
  slab(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    chamfer = 0.03,
    skipBottom = true,
  ): void {
    const b = Math.min(chamfer, (x1 - x0) * 0.3, (z1 - z0) * 0.3, (y1 - y0) * 0.6);
    if (b <= 1e-4) {
      this.box(x0, y0, z0, x1, y1, z1, skipBottom ? "ny" : "");
      return;
    }
    const ym = y1 - b;
    const top: Vec3[] = [
      [x0 + b, y1, z0 + b],
      [x1 - b, y1, z0 + b],
      [x1 - b, y1, z1 - b],
      [x0 + b, y1, z1 - b],
    ];
    const rim: Vec3[] = [
      [x0, ym, z0],
      [x1, ym, z0],
      [x1, ym, z1],
      [x0, ym, z1],
    ];
    const bot: Vec3[] = [
      [x0, y0, z0],
      [x1, y0, z0],
      [x1, y0, z1],
      [x0, y0, z1],
    ];
    this.quad(top[0], top[1], top[2], top[3], [0, 1, 0]);
    const outs: Vec3[] = [
      [0, 0, -1],
      [1, 0, 0],
      [0, 0, 1],
      [-1, 0, 0],
    ];
    for (let i = 0; i < 4; i += 1) {
      const j = (i + 1) % 4;
      const o = outs[i];
      this.quad(rim[i], rim[j], top[j], top[i], [o[0], 1, o[2]]);
      this.quad(bot[i], bot[j], rim[j], rim[i], o);
    }
    if (!skipBottom) this.quad(bot[0], bot[1], bot[2], bot[3], [0, -1, 0]);
  }

  /** Box with chamfered front (+z) edges for window frames, dressed stones, and lintels. */
  bevel(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    chamfer = 0.02,
    skip = "nz",
  ): void {
    const b = Math.min(chamfer, (x1 - x0) * 0.4, (y1 - y0) * 0.4, (z1 - z0) * 0.8);
    if (b <= 1e-4) {
      this.box(x0, y0, z0, x1, y1, z1, skip);
      return;
    }
    const zi = z1 - b;
    const front: Vec3[] = [
      [x0 + b, y0 + b, z1],
      [x1 - b, y0 + b, z1],
      [x1 - b, y1 - b, z1],
      [x0 + b, y1 - b, z1],
    ];
    const shoulder: Vec3[] = [
      [x0, y0, zi],
      [x1, y0, zi],
      [x1, y1, zi],
      [x0, y1, zi],
    ];
    const back: Vec3[] = [
      [x0, y0, z0],
      [x1, y0, z0],
      [x1, y1, z0],
      [x0, y1, z0],
    ];
    this.quad(front[0], front[1], front[2], front[3], [0, 0, 1]);
    const bevelOut: Vec3[] = [
      [0, -1, 1],
      [1, 0, 1],
      [0, 1, 1],
      [-1, 0, 1],
    ];
    const sideOut: ReadonlyArray<[string, Vec3]> = [
      ["ny", [0, -1, 0]],
      ["px", [1, 0, 0]],
      ["py", [0, 1, 0]],
      ["nx", [-1, 0, 0]],
    ];
    for (let i = 0; i < 4; i += 1) {
      const j = (i + 1) % 4;
      this.quad(shoulder[i], shoulder[j], front[j], front[i], bevelOut[i]);
      if (!skip.includes(sideOut[i][0])) {
        this.quad(back[i], back[j], shoulder[j], shoulder[i], sideOut[i][1]);
      }
    }
    if (!skip.includes("nz")) this.quad(back[1], back[0], back[3], back[2], [0, 0, -1]);
  }

  /** Extrude convex XY polygon `poly` along Z from `z0` to `z1`. `caps`: bit 1 = z0, bit 2 = z1. */
  prism(poly: ReadonlyArray<readonly [number, number]>, z0: number, z1: number, caps = 3): void {
    const n = poly.length;
    if (n < 3) return;
    let cx = 0;
    let cy = 0;
    for (const [x, y] of poly) {
      cx += x / n;
      cy += y / n;
    }
    for (let i = 0; i < n; i += 1) {
      const [ax, ay] = poly[i];
      const [bx, by] = poly[(i + 1) % n];
      const ox = (ax + bx) * 0.5 - cx;
      const oy = (ay + by) * 0.5 - cy;
      this.quad([ax, ay, z0], [bx, by, z0], [bx, by, z1], [ax, ay, z1], [ox, oy, 0]);
    }
    for (let i = 1; i < n - 1; i += 1) {
      if (caps & 2) {
        this.tri([poly[0][0], poly[0][1], z1], [poly[i][0], poly[i][1], z1], [poly[i + 1][0], poly[i + 1][1], z1], [0, 0, 1]);
      }
      if (caps & 1) {
        this.tri([poly[0][0], poly[0][1], z0], [poly[i][0], poly[i][1], z0], [poly[i + 1][0], poly[i + 1][1], z0], [0, 0, -1]);
      }
    }
  }

  /** Extrude convex XY polygon `poly` with front (+z1) chamfered arris. */
  prismBevel(poly: ReadonlyArray<readonly [number, number]>, z0: number, z1: number, chamfer = 0.03, back = false): void {
    const n = poly.length;
    if (n < 3) return;
    let area = 0;
    for (let i = 0; i < n; i += 1) {
      const [ax, ay] = poly[i];
      const [bx, by] = poly[(i + 1) % n];
      area += ax * by - bx * ay;
    }
    const sgn = area > 0 ? 1 : -1;
    const ins: Array<[number, number]> = [];
    for (let i = 0; i < n; i += 1) {
      const p = poly[(i + n - 1) % n];
      const c = poly[i];
      const q = poly[(i + 1) % n];
      let ex = c[0] - p[0];
      let ey = c[1] - p[1];
      let el = Math.hypot(ex, ey) || 1;
      const n1: [number, number] = [(-ey / el) * sgn, (ex / el) * sgn];
      ex = q[0] - c[0];
      ey = q[1] - c[1];
      el = Math.hypot(ex, ey) || 1;
      const n2: [number, number] = [(-ey / el) * sgn, (ex / el) * sgn];
      const k = chamfer / Math.max(0.25, 1 + n1[0] * n2[0] + n1[1] * n2[1]);
      ins.push([c[0] + (n1[0] + n2[0]) * k, c[1] + (n1[1] + n2[1]) * k]);
    }
    let cx = 0;
    let cy = 0;
    for (const [x, y] of poly) {
      cx += x / n;
      cy += y / n;
    }
    const zb = z1 - chamfer;
    for (let i = 1; i < n - 1; i += 1) {
      this.tri([ins[0][0], ins[0][1], z1], [ins[i][0], ins[i][1], z1], [ins[i + 1][0], ins[i + 1][1], z1], [0, 0, 1]);
    }
    for (let i = 0; i < n; i += 1) {
      const j = (i + 1) % n;
      const a = poly[i];
      const c = poly[j];
      const ox = (a[0] + c[0]) * 0.5 - cx;
      const oy = (a[1] + c[1]) * 0.5 - cy;
      this.quad([a[0], a[1], zb], [c[0], c[1], zb], [ins[j][0], ins[j][1], z1], [ins[i][0], ins[i][1], z1], [ox, oy, 1]);
      this.quad([a[0], a[1], z0], [c[0], c[1], z0], [c[0], c[1], zb], [a[0], a[1], zb], [ox, oy, 0]);
    }
    if (back) {
      for (let i = 1; i < n - 1; i += 1) {
        this.tri([poly[0][0], poly[0][1], z0], [poly[i][0], poly[i][1], z0], [poly[i + 1][0], poly[i + 1][1], z0], [0, 0, -1]);
      }
    }
  }

  /** Surface of revolution about +Y from profile `[[radius, y], ...]`. `caps`: 1=bottom, 2=top. */
  lathe(
    profile: ReadonlyArray<readonly [number, number]>,
    seg = 10,
    ox = 0,
    oy = 0,
    oz = 0,
    caps = 0,
    phase = 0,
    hard = false,
  ): void {
    const m = profile.length;
    if (m < 2) return;
    const nrm: Array<[number, number]> = [];
    const segNrm: Array<[number, number]> = [];
    for (let i = 0; i < m; i += 1) {
      const a = profile[Math.max(0, i - 1)];
      const b = profile[Math.min(m - 1, i + 1)];
      const dr = b[0] - a[0];
      const dy = b[1] - a[1];
      const l = Math.hypot(dr, dy) || 1;
      nrm.push([dy / l, -dr / l]);
      if (hard && i < m - 1) {
        const er = profile[i + 1][0] - profile[i][0];
        const ey = profile[i + 1][1] - profile[i][1];
        const el = Math.hypot(er, ey) || 1;
        segNrm.push([ey / el, -er / el]);
      }
    }
    for (let s = 0; s < seg; s += 1) {
      const t0 = phase + (s / seg) * Math.PI * 2;
      const t1 = phase + ((s + 1) / seg) * Math.PI * 2;
      const c0 = Math.cos(t0);
      const s0 = Math.sin(t0);
      const c1 = Math.cos(t1);
      const s1 = Math.sin(t1);
      for (let i = 0; i < m - 1; i += 1) {
        const [r0, y0] = profile[i];
        const [r1, y1] = profile[i + 1];
        if (r0 < 1e-4 && r1 < 1e-4) continue;
        const [nr0, ny0] = hard ? segNrm[i] : nrm[i];
        const [nr1, ny1] = hard ? segNrm[i] : nrm[i + 1];
        this.squad(
          [ox + r0 * s0, oy + y0, oz + r0 * c0],
          [ox + r0 * s1, oy + y0, oz + r0 * c1],
          [ox + r1 * s1, oy + y1, oz + r1 * c1],
          [ox + r1 * s0, oy + y1, oz + r1 * c0],
          [nr0 * s0, ny0, nr0 * c0],
          [nr0 * s1, ny0, nr0 * c1],
          [nr1 * s1, ny1, nr1 * c1],
          [nr1 * s0, ny1, nr1 * c0],
        );
      }
      if (caps & 1 && profile[0][0] > 1e-4) {
        const [r, y] = profile[0];
        this.tri([ox, oy + y, oz], [ox + r * s1, oy + y, oz + r * c1], [ox + r * s0, oy + y, oz + r * c0], [0, -1, 0]);
      }
      if (caps & 2 && profile[m - 1][0] > 1e-4) {
        const [r, y] = profile[m - 1];
        this.tri([ox, oy + y, oz], [ox + r * s0, oy + y, oz + r * c0], [ox + r * s1, oy + y, oz + r * c1], [0, 1, 0]);
      }
    }
  }

  /** Round tube swept along 3D polyline `pts`, radius constant or per-point array. */
  tube(pts: ReadonlyArray<Vec3>, radius: number | ReadonlyArray<number>, seg = 6, capEnds = false): void {
    const m = pts.length;
    if (m < 2) return;
    const rings: Array<Array<[Vec3, Vec3]>> = [];
    for (let i = 0; i < m; i += 1) {
      const a = pts[Math.max(0, i - 1)];
      const b = pts[Math.min(m - 1, i + 1)];
      const t = normalize3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      const ref: Vec3 = Math.abs(t[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
      const u = normalize3(
        ref[1] * t[2] - ref[2] * t[1],
        ref[2] * t[0] - ref[0] * t[2],
        ref[0] * t[1] - ref[1] * t[0],
      );
      const w: Vec3 = [
        t[1] * u[2] - t[2] * u[1],
        t[2] * u[0] - t[0] * u[2],
        t[0] * u[1] - t[1] * u[0],
      ];
      const rr = Array.isArray(radius) ? radius[i] : (radius as number);
      const ring: Array<[Vec3, Vec3]> = [];
      for (let s = 0; s < seg; s += 1) {
        const q = (s / seg) * Math.PI * 2;
        const cq = Math.cos(q);
        const sq = Math.sin(q);
        const nx = u[0] * cq + w[0] * sq;
        const ny = u[1] * cq + w[1] * sq;
        const nz = u[2] * cq + w[2] * sq;
        ring.push([
          [pts[i][0] + nx * rr, pts[i][1] + ny * rr, pts[i][2] + nz * rr],
          [nx, ny, nz],
        ]);
      }
      rings.push(ring);
    }
    for (let i = 0; i < m - 1; i += 1) {
      for (let s = 0; s < seg; s += 1) {
        const j = (s + 1) % seg;
        const a = rings[i][s];
        const b = rings[i][j];
        const c = rings[i + 1][j];
        const d = rings[i + 1][s];
        this.squad(a[0], b[0], c[0], d[0], a[1], b[1], c[1], d[1]);
      }
    }
    if (capEnds) {
      for (const [idx, sgn] of [
        [0, -1],
        [m - 1, 1],
      ] as const) {
        const a = pts[Math.max(0, idx - 1)];
        const b = pts[Math.min(m - 1, idx + 1)];
        const dir: Vec3 = [(b[0] - a[0]) * sgn, (b[1] - a[1]) * sgn, (b[2] - a[2]) * sgn];
        for (let s = 1; s < seg - 1; s += 1) {
          this.tri(rings[idx][0][0], rings[idx][s][0], rings[idx][s + 1][0], dir);
        }
      }
    }
  }

  /** Rectangular timber or steel brace connecting 3D endpoints `a` and `b`. */
  beam(a: Vec3, b: Vec3, width: number, depth: number): void {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-4) return;
    const fwd = [dx / len, dy / len, dz / len];
    const upRef: Vec3 = Math.abs(fwd[2]) > 0.9 ? [0, 1, 0] : [0, 0, 1];
    const side = normalize3(
      upRef[1] * fwd[2] - upRef[2] * fwd[1],
      upRef[2] * fwd[0] - upRef[0] * fwd[2],
      upRef[0] * fwd[1] - upRef[1] * fwd[0],
    );
    const ortho: Vec3 = [
      fwd[1] * side[2] - fwd[2] * side[1],
      fwd[2] * side[0] - fwd[0] * side[2],
      fwd[0] * side[1] - fwd[1] * side[0],
    ];
    const hw = width * 0.5;
    const hd = depth * 0.5;
    const ring = (p: Vec3): [Vec3, Vec3, Vec3, Vec3] => [
      [p[0] - side[0] * hw - ortho[0] * hd, p[1] - side[1] * hw - ortho[1] * hd, p[2] - side[2] * hw - ortho[2] * hd],
      [p[0] + side[0] * hw - ortho[0] * hd, p[1] + side[1] * hw - ortho[1] * hd, p[2] + side[2] * hw - ortho[2] * hd],
      [p[0] + side[0] * hw + ortho[0] * hd, p[1] + side[1] * hw + ortho[1] * hd, p[2] + side[2] * hw + ortho[2] * hd],
      [p[0] - side[0] * hw + ortho[0] * hd, p[1] - side[1] * hw + ortho[1] * hd, p[2] - side[2] * hw + ortho[2] * hd],
    ];
    const ra = ring(a);
    const rb = ring(b);
    const sideOuts: Vec3[] = [
      [-ortho[0], -ortho[1], -ortho[2]],
      side,
      ortho,
      [-side[0], -side[1], -side[2]],
    ];
    for (let i = 0; i < 4; i += 1) {
      const j = (i + 1) % 4;
      this.quad(ra[i], ra[j], rb[j], rb[i], sideOuts[i]);
    }
    this.quad(ra[3], ra[2], ra[1], ra[0], [-fwd[0], -fwd[1], -fwd[2]]);
    this.quad(rb[0], rb[1], rb[2], rb[3], [fwd[0], fwd[1], fwd[2]]);
  }

  /**
   * Sweep closed cross-section rings `stations` (`stations[s][i]` = Vec3), with optional start (1) / end (2) caps
   * and faceted (`hard = true`) or vertex-averaged smooth (`hard = false`) normals.
   */
  loft(stations: ReadonlyArray<ReadonlyArray<Vec3>>, caps = 3, hard = true): void {
    const numS = stations.length;
    if (numS < 2) return;
    const ringLen = stations[0].length;
    if (ringLen < 3) return;
    for (let s = 1; s < numS; s += 1) {
      if (stations[s].length !== ringLen) return;
    }

    const centers: Vec3[] = stations.map((ring) => {
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (const pt of ring) {
        cx += pt[0];
        cy += pt[1];
        cz += pt[2];
      }
      return [cx / ringLen, cy / ringLen, cz / ringLen];
    });

    const emitSafeTri = (p0: Vec3, p1: Vec3, p2: Vec3, out: Vec3) => {
      const cr = cross3(p0, p1, p2);
      if (Math.hypot(cr[0], cr[1], cr[2]) < 1e-8) return;
      this.tri(p0, p1, p2, out);
    };

    if (hard) {
      for (let s = 0; s < numS - 1; s += 1) {
        const ca = centers[s];
        const cb = centers[s + 1];
        const mcx = (ca[0] + cb[0]) * 0.5;
        const mcy = (ca[1] + cb[1]) * 0.5;
        const mcz = (ca[2] + cb[2]) * 0.5;
        for (let i = 0; i < ringLen; i += 1) {
          const j = (i + 1) % ringLen;
          const a = stations[s][i];
          const b = stations[s][j];
          const c = stations[s + 1][j];
          const d = stations[s + 1][i];
          const out: Vec3 = [
            (a[0] + b[0] + c[0] + d[0]) * 0.25 - mcx,
            (a[1] + b[1] + c[1] + d[1]) * 0.25 - mcy,
            (a[2] + b[2] + c[2] + d[2]) * 0.25 - mcz,
          ];
          emitSafeTri(a, b, c, out);
          emitSafeTri(a, c, d, out);
        }
      }
    } else {
      const accum: Array<Array<[number, number, number]>> = stations.map(() =>
        Array.from({ length: ringLen }, (): [number, number, number] => [0, 0, 0]),
      );
      const addOrientedFace = (
        sA: number,
        iA: number,
        sB: number,
        iB: number,
        sC: number,
        iC: number,
        out: Vec3,
      ) => {
        const pA = stations[sA][iA];
        const pB = stations[sB][iB];
        const pC = stations[sC][iC];
        let cr = cross3(pA, pB, pC);
        const len = Math.hypot(cr[0], cr[1], cr[2]);
        if (len < 1e-8) return;
        if (cr[0] * out[0] + cr[1] * out[1] + cr[2] * out[2] < 0) {
          cr = [-cr[0], -cr[1], -cr[2]];
        }
        const nx = cr[0] / len;
        const ny = cr[1] / len;
        const nz = cr[2] / len;
        for (const [s, i] of [
          [sA, iA],
          [sB, iB],
          [sC, iC],
        ] as const) {
          accum[s][i][0] += nx;
          accum[s][i][1] += ny;
          accum[s][i][2] += nz;
        }
      };

      for (let s = 0; s < numS - 1; s += 1) {
        const ca = centers[s];
        const cb = centers[s + 1];
        const mcx = (ca[0] + cb[0]) * 0.5;
        const mcy = (ca[1] + cb[1]) * 0.5;
        const mcz = (ca[2] + cb[2]) * 0.5;
        for (let i = 0; i < ringLen; i += 1) {
          const j = (i + 1) % ringLen;
          const a = stations[s][i];
          const b = stations[s][j];
          const c = stations[s + 1][j];
          const d = stations[s + 1][i];
          const out: Vec3 = [
            (a[0] + b[0] + c[0] + d[0]) * 0.25 - mcx,
            (a[1] + b[1] + c[1] + d[1]) * 0.25 - mcy,
            (a[2] + b[2] + c[2] + d[2]) * 0.25 - mcz,
          ];
          addOrientedFace(s, i, s, j, s + 1, j, out);
          addOrientedFace(s, i, s + 1, j, s + 1, i, out);
        }
      }

      const unitNormals: Vec3[][] = accum.map((ring, s) =>
        ring.map((sum, i) => {
          const len = Math.hypot(sum[0], sum[1], sum[2]);
          if (len > 1e-6) return [sum[0] / len, sum[1] / len, sum[2] / len];
          const p = stations[s][i];
          const c = centers[s];
          return normalize3(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
        }),
      );

      const emitSmoothTri = (p0: Vec3, p1: Vec3, p2: Vec3, n0: Vec3, n1: Vec3, n2: Vec3) => {
        const cr = cross3(p0, p1, p2);
        if (Math.hypot(cr[0], cr[1], cr[2]) < 1e-8) return;
        const nx = n0[0] + n1[0] + n2[0];
        const ny = n0[1] + n1[1] + n2[1];
        const nz = n0[2] + n1[2] + n2[2];
        if (cr[0] * nx + cr[1] * ny + cr[2] * nz < 0) {
          this.v(p0, n0);
          this.v(p2, n2);
          this.v(p1, n1);
        } else {
          this.v(p0, n0);
          this.v(p1, n1);
          this.v(p2, n2);
        }
      };

      for (let s = 0; s < numS - 1; s += 1) {
        for (let i = 0; i < ringLen; i += 1) {
          const j = (i + 1) % ringLen;
          const a = stations[s][i];
          const b = stations[s][j];
          const c = stations[s + 1][j];
          const d = stations[s + 1][i];
          const na = unitNormals[s][i];
          const nb = unitNormals[s][j];
          const nc = unitNormals[s + 1][j];
          const nd = unitNormals[s + 1][i];
          emitSmoothTri(a, b, c, na, nb, nc);
          emitSmoothTri(a, c, d, na, nc, nd);
        }
      }
    }

    if (caps & 1) {
      const c0 = centers[0];
      const c1 = centers[1];
      const out0 = normalize3(c0[0] - c1[0], c0[1] - c1[1], c0[2] - c1[2]);
      for (let i = 0; i < ringLen; i += 1) {
        const j = (i + 1) % ringLen;
        emitSafeTri(c0, stations[0][j], stations[0][i], out0);
      }
    }
    if (caps & 2) {
      const last = numS - 1;
      const cl = centers[last];
      const cp = centers[last - 1];
      const outL = normalize3(cl[0] - cp[0], cl[1] - cp[1], cl[2] - cp[2]);
      for (let i = 0; i < ringLen; i += 1) {
        const j = (i + 1) % ringLen;
        emitSafeTri(cl, stations[last][i], stations[last][j], outL);
      }
    }
  }

  /** Append another builder transformed by translation, +Y yaw rotation, uniform scale, and optional tint. */
  appendTransformed(
    other: GeoBuilder,
    tx: number,
    ty: number,
    tz: number,
    yawRad = 0,
    scale = 1,
    tint: readonly [number, number, number] = [1, 1, 1],
  ): void {
    const c = Math.cos(yawRad);
    const s = Math.sin(yawRad);
    const count = other.p.length / 3;
    for (let i = 0; i < count; i += 1) {
      const i3 = i * 3;
      const i2 = i * 2;
      const x = other.p[i3] * scale;
      const y = other.p[i3 + 1] * scale;
      const z = other.p[i3 + 2] * scale;
      this.p.push(tx + x * c + z * s, ty + y, tz - x * s + z * c);

      const nx = other.n[i3];
      const ny = other.n[i3 + 1];
      const nz = other.n[i3 + 2];
      this.n.push(nx * c + nz * s, ny, -nx * s + nz * c);

      this.u.push(other.u[i2], other.u[i2 + 1]);
      this.c.push(other.c[i3] * tint[0], other.c[i3 + 1] * tint[1], other.c[i3 + 2] * tint[2]);
    }
  }

  toBuffers(): RawMeshBuffers {
    const vertexCount = this.p.length / 3;
    return {
      positions: new Float32Array(this.p),
      normals: new Float32Array(this.n),
      uvs: new Float32Array(this.u),
      colors: new Float32Array(this.c),
      vertexCount,
      triangleCount: vertexCount / 3,
    };
  }
}

/** One GeoBuilder bucket per MaterialFamily for zero-overhead batched scene construction. */
export class MaterialBuckets {
  readonly map = new Map<MaterialFamily, GeoBuilder>();

  get(family: MaterialFamily): GeoBuilder {
    let builder = this.map.get(family);
    if (!builder) {
      builder = new GeoBuilder();
      this.map.set(family, builder);
    }
    return builder;
  }

  appendTransformed(
    other: MaterialBuckets,
    tx: number,
    ty: number,
    tz: number,
    yawRad = 0,
    scale = 1,
    tint: readonly [number, number, number] = [1, 1, 1],
  ): void {
    for (const [family, builder] of other.map) {
      if (!builder.p.length) continue;
      this.get(family).appendTransformed(builder, tx, ty, tz, yawRad, scale, tint);
    }
  }

  toBatchList(): Array<{ family: MaterialFamily; buffers: RawMeshBuffers }> {
    const out: Array<{ family: MaterialFamily; buffers: RawMeshBuffers }> = [];
    for (const family of MATERIAL_FAMILIES) {
      const builder = this.map.get(family);
      if (builder && builder.p.length > 0) {
        out.push({ family, buffers: builder.toBuffers() });
      }
    }
    return out;
  }
}

/**
 * Apply majo-no-tabitabi style baked vertex shading across merged architectural buckets:
 * ground-contact damp darkening, soffit/under-eave occlusion, stone top-edge highlights, and vertical weathering.
 */
export function applyBakedVertexShading(
  buckets: MaterialBuckets,
  heightAt: (x: number, z: number) => number,
  wallShadeAt?: (x: number, z: number) => number,
): void {
  for (const [family, builder] of buckets.map) {
    if (family === "glass") continue;
    const stoneLike = family === "stone" || family === "rock" || family === "brick";
    const roofLike = family === "roof_tile" || family === "roof_slate";
    const count = builder.vertices;
    for (let i = 0; i < count; i += 1) {
      const i3 = i * 3;
      const x = builder.p[i3];
      const y = builder.p[i3 + 1];
      const z = builder.p[i3 + 2];
      const ny = builder.n[i3 + 1];

      const dy = y - heightAt(x, z);
      let gain = 1;
      let rMul = 1;
      let gMul = 1;
      let bMul = 1;

      // Ground-contact dampness & subtle moss tint on lower stone/masonry.
      const contact = smoothstep(0, 1.8, dy);
      const ao = 0.78 + 0.22 * contact;
      gain *= ny > 0.65 ? 1 - (1 - ao) * 0.25 : ao;
      const damp = 1 - clamp(dy / 0.85, 0, 1);
      if (damp > 0 && ny < 0.7) {
        rMul *= 1 - 0.14 * damp;
        gMul *= 1 - 0.16 * damp;
        bMul *= 1 - 0.2 * damp;
        if (stoneLike) {
          const moss = clamp((0.5 + 0.5 * noise2(x * 1.1, z * 1.1, 17)) * 1.6 - 0.5, 0, 1) * damp;
          rMul *= 1 - 0.16 * moss;
          gMul *= 1 - 0.04 * moss;
          bMul *= 1 - 0.24 * moss;
        }
      }

      // Under-eave soffit occlusion and downward-facing overhang shadow.
      if (ny < -0.35) {
        gain *= 0.78;
      }

      // Broad vertical weather streaks on walls and subtle per-tile variance on roofs.
      if (Math.abs(ny) < 0.45 && !roofLike) {
        const streak = 0.5 + 0.5 * noise2((x + z) * 0.75, y * 0.15, 29);
        gain *= 0.93 + 0.09 * streak;
      } else if (roofLike && ny > 0.15) {
        const tileTone = hash01(Math.floor(x / 0.45), Math.floor(z / 0.45), 41);
        gain *= 0.92 + 0.12 * tileTone;
      }

      if (stoneLike && ny > 0.7) {
        gain *= 1.05;
      }

      if (wallShadeAt && dy < 4.5) {
        const shade = wallShadeAt(x, z);
        gain *= 1 - 0.1 * shade * (1 - clamp(dy / 4.5, 0, 1));
      }

      builder.c[i3] *= gain * rMul;
      builder.c[i3 + 1] *= gain * gMul;
      builder.c[i3 + 2] *= gain * bMul;
    }
  }
}
