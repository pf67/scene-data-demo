import * as THREE from "three";

/** Mirror the actual scene at the road plane. The tilted near plane removes
 * everything below the water. Render only for visible wet, level pavement. */
export function createWetReflection() {
  const camera = new THREE.PerspectiveCamera();
  const eye = new THREE.Vector3();
  const forward = new THREE.Vector3();
  const clip = new THREE.Plane();
  const normal = new THREE.Vector3(0, 1, 0);
  const plane = new THREE.Vector4(), q = new THREE.Vector4();
  const matrix = new THREE.Matrix4();
  const last = new THREE.Matrix4();
  const texture: THREE.IUniform<THREE.Texture | null> = { value: null };
  const enabled = { value: 0 };
  let target: THREE.WebGLRenderTarget | undefined;
  let dirty = true;
  let lastTime = -1;

  function render(renderer: THREE.WebGLRenderer, scene: THREE.Scene, active: THREE.PerspectiveCamera,
    wetness: number, helpers: (THREE.Object3D | null | undefined)[], moving: boolean, seconds: number) {
    enabled.value = 0;
    texture.value = null;
    if (wetness <= .25) return;
    active.updateWorldMatrix(true, false);
    active.getWorldPosition(eye);
    active.getWorldDirection(forward);
    if (eye.y < .15 || eye.y > 160 || forward.y < -.91) return;
    camera.position.copy(eye);
    camera.position.y *= -1;
    forward.y *= -1;
    camera.up.setFromMatrixColumn(active.matrixWorld, 1);
    camera.up.y *= -1;
    camera.lookAt(forward.add(camera.position));
    camera.updateMatrixWorld(true);
    camera.projectionMatrix.copy(active.projectionMatrix);
    matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const aspect = Math.max(.5, Math.min(2.4, active.aspect));
    const width = Math.round(640 * Math.min(1, aspect));
    const height = Math.round(width / aspect);
    if (!target) {
      target = new THREE.WebGLRenderTarget(width, height, {
        type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter,
      });
    }
    if (target.width !== width || target.height !== height) {
      target.setSize(width, height);
      dirty = true;
    }
    if (dirty || !matrix.equals(last) || (moving && seconds - lastTime > .09)) {
      clip.set(normal, -.045).applyMatrix4(camera.matrixWorldInverse);
      plane.set(clip.normal.x, clip.normal.y, clip.normal.z, clip.constant);
      const e = camera.projectionMatrix.elements;
      q.set((Math.sign(plane.x) + e[8]) / e[0], (Math.sign(plane.y) + e[9]) / e[5], -1, (1 + e[10]) / e[14]);
      const denominator = plane.dot(q);
      if (denominator < 1e-5) return;
      plane.multiplyScalar(2 / denominator);
      e[2] = plane.x;
      e[6] = plane.y;
      e[10] = plane.z + 1;
      e[14] = plane.w;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
      const oldTarget = renderer.getRenderTarget();
      const hidden = helpers.filter((item): item is THREE.Object3D => !!item?.visible);
      try {
        for (const item of hidden) item.visible = false;
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
        last.copy(matrix);
        lastTime = seconds;
        dirty = false;
      } finally {
        renderer.setRenderTarget(oldTarget);
        for (const item of hidden) item.visible = true;
      }
    }
    texture.value = target.texture;
    enabled.value = 1;
  }
  return {
    render, matrix, texture, enabled,
    invalidate() { dirty = true; },
    dispose() { texture.value = null; target?.dispose(); },
  };
}
