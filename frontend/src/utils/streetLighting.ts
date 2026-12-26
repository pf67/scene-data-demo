import * as THREE from "three";
import type { PoleMount } from "./weatherField";

// Small luminaires fitted to the existing poles. A real spotlight per
// fixture lets cars, walls and wet streets receive and occlude its light.
export function createStreetLighting() {
  const group = new THREE.Group();
  group.name = "road_luminaires";
  group.userData.excludeFromOcclusion = true;
  group.userData.gtaoExclude = true;
  const steel = new THREE.MeshStandardMaterial({ color: 0x626464, metalness: .48, roughness: .54 });
  const lens = new THREE.MeshStandardMaterial({
    color: 0xced6cf, emissive: 0xffd099, emissiveIntensity: 0, roughness: .35,
  });
  const tube = new THREE.CylinderGeometry(.045, .054, 1, 8);
  const shell = new THREE.SphereGeometry(1, 12, 8);
  const up = new THREE.Vector3(0, 1, 0);
  const lights: THREE.SpotLight[] = [];
  let current: PoleMount[] | undefined;
  function clear() {
    group.clear();
    for (const light of lights) light.dispose();
    lights.length = 0;
  }
  function rebuild(mounts: PoleMount[]) {
    if (mounts === current) return;
    clear();
    current = mounts;
    // Bound the number of shadow samplers even on very large maps.
    for (const { base, toward } of mounts.slice(0, 5)) {
      const foot = base.clone().setY(5.65);
      const arm = toward.clone().multiplyScalar(2.28).setY(.62);
      const top = foot.clone().add(arm);
      const bracket = new THREE.Mesh(tube, steel);
      bracket.quaternion.setFromUnitVectors(up, arm.clone().normalize());
      bracket.scale.y = arm.length();
      bracket.position.copy(foot).addScaledVector(arm, .5);
      const casing = new THREE.Mesh(shell, steel);
      casing.position.copy(top);
      casing.scale.set(.43, .106, .22);
      casing.rotation.y = -Math.atan2(toward.z, toward.x);
      const lamp = new THREE.Mesh(shell, lens);
      lamp.position.copy(top).y -= .079;
      lamp.scale.set(.355, .075, .19);
      lamp.rotation.y = casing.rotation.y;
      const light = new THREE.SpotLight(0xffc78c, 0, 18, .99, .84, 2);
      light.position.copy(top).y -= .19;
      light.target.position.copy(base).addScaledVector(toward, 4.35);
      light.castShadow = true;
      light.shadow.mapSize.set(512, 512);
      light.shadow.camera.near = .35;
      light.shadow.bias = -.00018;
      light.shadow.normalBias = .025;
      light.shadow.radius = 2.7;
      light.shadow.autoUpdate = false;
      group.add(bracket, casing, lamp, light, light.target);
      lights.push(light);
    }
  }
  function set(mounts: PoleMount[], enabled: boolean, night: boolean, dusk: number) {
    rebuild(mounts);
    group.visible = enabled && lights.length > 0;
    const power = night ? 1 : .37 * THREE.MathUtils.smoothstep(dusk, .45, 1);
    lens.emissiveIntensity = 11 * power;
    for (const light of lights) {
      light.visible = power > .01;
      light.intensity = 73 * power;
      light.shadow.needsUpdate = true;
    }
  }
  return { group, set,
    invalidate() { for (const light of lights) light.shadow.needsUpdate = true; },
    dispose() { clear(); tube.dispose(); shell.dispose(); steel.dispose(); lens.dispose(); },
  };
}
