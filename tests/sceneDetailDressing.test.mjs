import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildRoadSpineFromPolyline,
  clusterPointsToAabbs,
  computeRoadBoundaryClipPlanes,
  extractRoadSpineFromStripVertices,
  isPointClearOfBoxes,
  planCrosswalks,
  planCurbsideProps,
  planRooftopProps,
  planTrafficAgents,
  sampleRoadSpine,
  signedPlaneDistance,
  stepTrafficAgent,
} from '../frontend/src/utils/sceneDetailDressingMath.ts';

function buildDiagonalRoadStrip(count = 16, width = 12) {
  const arr = [];
  const tx = Math.SQRT1_2;
  const tz = -Math.SQRT1_2;
  const nx = -tz;
  const nz = tx;
  for (let i = 0; i < count; i += 1) {
    const s = i * 10;
    const cx = tx * s;
    const cz = tz * s;
    arr.push(cx - nx * width * 0.5, 0.015, cz - nz * width * 0.5);
    arr.push(cx + nx * width * 0.5, 0.015, cz + nz * width * 0.5);
  }
  return arr;
}

function buildSplitRailRoadStrip(count = 16, width = 8.8) {
  const tx = Math.SQRT1_2;
  const tz = -Math.SQRT1_2;
  const nx = -tz;
  const nz = tx;
  const left = [];
  const right = [];
  for (let i = 0; i < count; i += 1) {
    const s = i * 14;
    const cx = tx * s;
    const cz = tz * s;
    left.push(cx - nx * width * 0.5, 0.015, cz - nz * width * 0.5);
    right.push(cx + nx * width * 0.5, 0.015, cz + nz * width * 0.5);
  }
  return [...left, ...right];
}

test('extractRoadSpineFromStripVertices parses both interleaved and Blender split-rail vertices cleanly', () => {
  const spine = extractRoadSpineFromStripVertices(buildDiagonalRoadStrip(18, 16));
  assert.ok(spine);
  assert.equal(spine.stations.length, 18);
  assert.ok(Math.abs(spine.avgWidth - 16) < 0.05);
  assert.ok(Math.abs(spine.totalLength - 170) < 0.1);

  const mid = sampleRoadSpine(spine, 85);
  assert.ok(Math.abs(mid.tx - Math.SQRT1_2) < 1e-3);
  assert.ok(Math.abs(mid.tz + Math.SQRT1_2) < 1e-3);
  assert.ok(Math.abs(mid.tx * mid.nx + mid.tz * mid.nz) < 1e-6);

  const splitSpine = extractRoadSpineFromStripVertices(buildSplitRailRoadStrip(29, 8.8));
  assert.ok(splitSpine);
  assert.equal(splitSpine.stations.length, 29);
  assert.ok(Math.abs(splitSpine.avgWidth - 8.8) < 0.05);
});

test('buildRoadSpineFromPolyline handles procedural roads', () => {
  const spine = buildRoadSpineFromPolyline(
    [
      { x: -40, y: 0.2, z: 0 },
      { x: 0, y: 0.4, z: 5 },
      { x: 40, y: 0.2, z: -2 },
    ],
    6.5,
  );
  assert.ok(spine);
  assert.equal(spine.avgWidth, 6.5);
  assert.ok(spine.totalLength > 80);
});

test('planCurbsideProps guarantees zero overlap with obstacle AABBs', () => {
  const spine = extractRoadSpineFromStripVertices(buildDiagonalRoadStrip(24, 14));
  assert.ok(spine);

  const obstacles = [];
  for (let s = 20; s <= 210; s += 20) {
    const st = sampleRoadSpine(spine, s);
    // Place buildings tightly along +side edge on alternating blocks
    const bx = st.x + st.nx * (st.width * 0.5 + 2.2);
    const bz = st.z + st.nz * (st.width * 0.5 + 2.2);
    obstacles.push({ minX: bx - 3, maxX: bx + 3, minZ: bz - 3, maxZ: bz + 3 });
  }

  const props = planCurbsideProps([spine], obstacles);
  assert.ok(props.length > 10);
  for (const prop of props) {
    assert.equal(isPointClearOfBoxes(prop.x, prop.z, 0.4, obstacles), true);
  }
});

test('computeRoadBoundaryClipPlanes encloses interior and clips outside endpoints', () => {
  const spine = extractRoadSpineFromStripVertices(buildDiagonalRoadStrip(14, 10));
  assert.ok(spine);
  const [pStart, pEnd] = computeRoadBoundaryClipPlanes(spine, 3.0);
  const inside = sampleRoadSpine(spine, spine.totalLength * 0.5);
  assert.ok(signedPlaneDistance(pStart, inside.x, inside.y, inside.z) > 10);
  assert.ok(signedPlaneDistance(pEnd, inside.x, inside.y, inside.z) > 10);

  const beforeStart = sampleRoadSpine(spine, 0);
  const bx = beforeStart.x - beforeStart.tx * 5;
  const bz = beforeStart.z - beforeStart.tz * 5;
  assert.ok(signedPlaneDistance(pStart, bx, 0, bz) < 0);
});

test('stepTrafficAgent advances vehicles and yields to user-placed obstacles', () => {
  const spine = extractRoadSpineFromStripVertices(buildDiagonalRoadStrip(16, 12));
  assert.ok(spine);
  const agents = planTrafficAgents([spine]);
  assert.ok(agents.length >= 2);
  const a0 = agents[0];
  const sBefore = a0.s;
  const p1 = stepTrafficAgent(a0, 1.0, spine, []);
  assert.notEqual(a0.s, sBefore);
  assert.equal(a0.paused, false);
  assert.ok(p1.alpha > 0.9);

  // Place a tank directly ahead of agent 0
  const aheadS = ((a0.s + a0.dir * 3.0) % spine.totalLength + spine.totalLength) % spine.totalLength;
  const stAhead = sampleRoadSpine(spine, aheadS);
  const obs = [
    {
      x: stAhead.x + stAhead.nx * a0.dir * a0.laneOffset,
      z: stAhead.z + stAhead.nz * a0.dir * a0.laneOffset,
      radius: 4.0,
    },
  ];
  const sFrozen = a0.s;
  const p2 = stepTrafficAgent(a0, 0.5, spine, obs);
  assert.equal(a0.paused, true);
  assert.equal(a0.s, sFrozen);
  assert.ok(p2.alpha < 1.0);
});

test('planCrosswalks and planRooftopProps dodge parked cars and solar panels', () => {
  const spine = extractRoadSpineFromStripVertices(buildDiagonalRoadStrip(20, 14));
  assert.ok(spine);
  const parked = sampleRoadSpine(spine, spine.totalLength * 0.52);
  const parkedBoxes = [{ minX: parked.x - 2, maxX: parked.x + 2, minZ: parked.z - 2, maxZ: parked.z + 2 }];
  const crosswalks = planCrosswalks([spine], parkedBoxes);
  assert.ok(crosswalks.length >= 1);
  for (const cw of crosswalks) {
    assert.equal(isPointClearOfBoxes(cw.x, cw.z, 1.5, parkedBoxes), true);
  }

  const roofObs = clusterPointsToAabbs([0.5, 4.0, 0.5, 2.2, 4.0, 2.2], 2.0, 0.4);
  assert.ok(roofObs.length >= 1);
  const roofProps = planRooftopProps(
    [{ minX: 0, maxX: 10, minZ: 0, maxZ: 10, roofY: 4.0 }],
    roofObs,
  );
  for (const rp of roofProps) {
    assert.equal(isPointClearOfBoxes(rp.x, rp.z, 0.65, roofObs), true);
  }
});
