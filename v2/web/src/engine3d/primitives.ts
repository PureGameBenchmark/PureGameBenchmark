import * as THREE from "three";

export interface StudioLightingOptions {
  backgroundHex?: number;
  fogHex?: number;
  fogNear?: number;
  fogFar?: number;
  keyPosition?: [number, number, number];
  keyIntensity?: number;
  shadowExtent?: number;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function damp(current: number, target: number, lambda: number, dt: number): number {
  return lerp(current, target, 1 - Math.exp(-lambda * dt));
}

export function easeOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return 1 - Math.pow(1 - x, 3);
}

export function easeInOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

/**
 * Configure consistent high-craft dark-slate studio lighting across all 3D game scenes.
 */
export function setupStudioLighting(
  scene: THREE.Scene,
  opts: StudioLightingOptions = {},
): THREE.Group {
  const bg = opts.backgroundHex ?? 0x0b1220;
  scene.background = new THREE.Color(bg);
  if (opts.fogHex !== undefined) {
    scene.fog = new THREE.Fog(opts.fogHex, opts.fogNear ?? 22, opts.fogFar ?? 75);
  }

  const rig = new THREE.Group();
  rig.name = "studio-lighting-rig";

  const ambient = new THREE.AmbientLight(0xcbd5e1, 0.42);
  rig.add(ambient);

  const hemi = new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 0.72);
  hemi.position.set(0, 18, 0);
  rig.add(hemi);

  const keyPos = opts.keyPosition ?? [10, 18, 12];
  const key = new THREE.DirectionalLight(0xfff7ed, opts.keyIntensity ?? 1.45);
  key.position.set(keyPos[0], keyPos[1], keyPos[2]);
  key.castShadow = true;
  const extent = opts.shadowExtent ?? 12;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 1;
  key.shadow.camera.far = 65;
  key.shadow.camera.left = -extent;
  key.shadow.camera.right = extent;
  key.shadow.camera.top = extent;
  key.shadow.camera.bottom = -extent;
  key.shadow.bias = -0.0005;
  rig.add(key);

  const rim = new THREE.DirectionalLight(0x38bdf8, 0.55);
  rim.position.set(-keyPos[0] * 0.9, keyPos[1] * 0.55, -keyPos[2] * 0.9);
  rig.add(rim);

  scene.add(rig);
  return rig;
}

/**
 * Build a smooth beveled box geometry using extruded rounded rectangle profile.
 */
export function createRoundedBoxGeometry(
  width: number,
  height: number,
  depth: number,
  radius: number,
  smoothness = 3,
): THREE.BufferGeometry {
  const eps = 0.00001;
  const maxR = Math.min(width, height, depth) * 0.45;
  const r = clamp(radius, Math.min(0.001, maxR), maxR);
  const minCore = eps * 4;
  const w = Math.max(minCore, width - r * 2);
  const h = Math.max(minCore, height - r * 2);
  const d = Math.max(minCore, depth - r * 2);

  const shape = new THREE.Shape();
  shape.absarc(eps, eps, eps, -Math.PI / 2, -Math.PI, true);
  shape.absarc(eps, h, eps, Math.PI, Math.PI / 2, true);
  shape.absarc(w, h, eps, Math.PI / 2, 0, true);
  shape.absarc(w, eps, eps, 0, -Math.PI / 2, true);

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: d,
    bevelEnabled: true,
    bevelSegments: smoothness,
    steps: 1,
    bevelSize: r,
    bevelThickness: r,
    curveSegments: smoothness,
  });
  geom.center();
  geom.computeVertexNormals();
  return geom;
}

const _UP = new THREE.Vector3(0, 1, 0);
const _DIR = new THREE.Vector3();
const _MID = new THREE.Vector3();
const _QUAT = new THREE.Quaternion();

/**
 * Position and orient a unit-height (height=1) cylinder mesh between two 3D points.
 */
export function orientCylinderBetween(
  mesh: THREE.Object3D,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radius: number,
): void {
  _DIR.subVectors(b, a);
  const len = _DIR.length();
  if (len < 1e-6) {
    mesh.visible = false;
    return;
  }
  mesh.visible = true;
  _MID.addVectors(a, b).multiplyScalar(0.5);
  mesh.position.copy(_MID);
  _DIR.normalize();
  _QUAT.setFromUnitVectors(_UP, _DIR);
  mesh.quaternion.copy(_QUAT);
  mesh.scale.set(radius, len, radius);
}

/**
 * Dispose all geometries, materials, and textures within an Object3D subtree.
 */
export function disposeObject3D(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry && !mesh.geometry.userData?.shared) {
      mesh.geometry.dispose();
    }
    const mat = mesh.material;
    if (Array.isArray(mat)) {
      for (const m of mat) {
        if (!m.userData?.shared) {
          disposeMaterial(m);
        }
      }
    } else if (mat && !mat.userData?.shared) {
      disposeMaterial(mat);
    }
  });
}

function disposeMaterial(mat: THREE.Material): void {
  const rec = mat as unknown as Record<string, unknown>;
  for (const val of Object.values(rec)) {
    if (val instanceof THREE.Texture) {
      val.dispose();
    }
  }
  mat.dispose();
}
