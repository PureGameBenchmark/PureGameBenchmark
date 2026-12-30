import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeInOutCubic,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

type FaceName = "U" | "R" | "F" | "D" | "L" | "B";

interface CubeState {
  size: number;
  faces: Record<FaceName, string[]>;
  state_str?: string;
}

interface CubeMeta {
  moves_used?: number;
  max_moves?: number;
  solved?: boolean;
}

interface CubeHint {
  type?: string;
  move?: string;
  face?: FaceName;
  axis?: "x" | "y" | "z";
  quarters?: number;
}

const FACE_LIST: FaceName[] = ["U", "R", "F", "D", "L", "B"];

const FACE_NORMALS: Record<FaceName, [number, number, number]> = {
  U: [0, 1, 0],
  R: [1, 0, 0],
  F: [0, 0, 1],
  D: [0, -1, 0],
  L: [-1, 0, 0],
  B: [0, 0, -1],
};

const ROW_DIR: Record<FaceName, [number, number, number]> = {
  U: [0, 0, -1],
  R: [0, 1, 0],
  F: [0, 1, 0],
  D: [0, 0, 1],
  L: [0, 1, 0],
  B: [0, 1, 0],
};

const COL_DIR: Record<FaceName, [number, number, number]> = {
  U: [1, 0, 0],
  R: [0, 0, -1],
  F: [1, 0, 0],
  D: [1, 0, 0],
  L: [0, 0, 1],
  B: [-1, 0, 0],
};

const STICKER_COLORS: Record<string, number> = {
  U: 0xf8fafc, // Crisp Ivory White
  R: 0xef4444, // Crimson Red
  F: 0x22c55e, // Emerald Green
  D: 0xfacc15, // Amber Yellow
  L: 0xf97316, // Tangerine Orange
  B: 0x3b82f6, // Cobalt Blue
};

const AXIS_VECTORS: Record<"x" | "y" | "z", THREE.Vector3> = {
  x: new THREE.Vector3(1, 0, 0),
  y: new THREE.Vector3(0, 1, 0),
  z: new THREE.Vector3(0, 0, 1),
};

interface CubieSlot {
  gx: number;
  gy: number;
  gz: number;
  group: THREE.Group;
  stickers: Partial<Record<FaceName, THREE.MeshStandardMaterial>>;
}

export class CubeSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private pivotGroup = new THREE.Group();
  private cubies: CubieSlot[] = [];

  private size = 0;
  private cubieGeom: THREE.BufferGeometry | null = null;
  private stickerGeom: THREE.BufferGeometry | null = null;
  private bodyMat: THREE.MeshStandardMaterial | null = null;

  private activeAxis: THREE.Vector3 | null = null;
  private startAngle = 0;
  private animElapsed = 0;
  private animDuration = 0;
  private solved = false;
  private clockSec = 0;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [7, 11, 9],
      shadowExtent: 7,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.pivotGroup);

    this.bodyMat = new THREE.MeshStandardMaterial({
      color: 0x111827,
      roughness: 0.32,
      metalness: 0.25,
    });
    this.bodyMat.userData.shared = true;

    this.rebuildCubies(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as CubeState;
    const n = st.size || 3;
    const dist = n === 2 ? 5.2 : 6.8;
    return {
      position: [dist * 0.72, dist * 0.58, dist * 0.85],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI, // Allow orbiting freely underneath to view D face
    };
  }

  private rebuildCubies(snapshot: Snapshot): void {
    this.detachPivotToStatic();
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    this.cubies = [];

    this.cubieGeom?.dispose();
    this.stickerGeom?.dispose();

    const st = snapshot.state as unknown as CubeState;
    this.size = st.size === 2 ? 2 : 3;
    const half = (this.size - 1) / 2;

    this.cubieGeom = createRoundedBoxGeometry(0.93, 0.93, 0.93, 0.08, 3);
    this.stickerGeom = createRoundedBoxGeometry(0.76, 0.76, 0.04, 0.06, 2);

    for (let ix = 0; ix < this.size; ix++) {
      for (let iy = 0; iy < this.size; iy++) {
        for (let iz = 0; iz < this.size; iz++) {
          const gx = ix - half;
          const gy = iy - half;
          const gz = iz - half;

          const group = new THREE.Group();
          group.position.set(gx, gy, gz);

          const core = new THREE.Mesh(this.cubieGeom, this.bodyMat!);
          core.castShadow = true;
          core.receiveShadow = true;
          group.add(core);

          const stickers: Partial<Record<FaceName, THREE.MeshStandardMaterial>> = {};
          for (const face of FACE_LIST) {
            const [nx, ny, nz] = FACE_NORMALS[face];
            const isOuter =
              (nx !== 0 && Math.abs(gx - nx * half) < 1e-4) ||
              (ny !== 0 && Math.abs(gy - ny * half) < 1e-4) ||
              (nz !== 0 && Math.abs(gz - nz * half) < 1e-4);

            if (!isOuter) {
              continue;
            }

            const mat = new THREE.MeshStandardMaterial({
              color: STICKER_COLORS[face],
              roughness: 0.16,
              metalness: 0.06,
            });
            const tile = new THREE.Mesh(this.stickerGeom, mat);
            tile.position.set(nx * 0.47, ny * 0.47, nz * 0.47);
            tile.lookAt(nx * 2, ny * 2, nz * 2);
            group.add(tile);
            stickers[face] = mat;
          }

          this.staticGroup.add(group);
          this.cubies.push({ gx, gy, gz, group, stickers });
        }
      }
    }
  }

  private detachPivotToStatic(): void {
    while (this.pivotGroup.children.length > 0) {
      const child = this.pivotGroup.children[0];
      this.pivotGroup.remove(child);
      this.staticGroup.add(child);
    }
    this.pivotGroup.quaternion.identity();
    this.activeAxis = null;
  }

  private paintStickers(faces: Record<FaceName, string[]>): void {
    const half = (this.size - 1) / 2;
    const offsets: number[] = [];
    for (let i = 0; i < this.size; i++) {
      offsets.push(i - half);
    }

    for (const face of FACE_LIST) {
      const cells = faces[face];
      if (!Array.isArray(cells) || cells.length !== this.size * this.size) {
        continue;
      }
      const n = FACE_NORMALS[face];
      const rDir = ROW_DIR[face];
      const cDir = COL_DIR[face];

      for (let r = 0; r < this.size; r++) {
        // Descending along ROW_DIR for top-row first
        const rVal = offsets[this.size - 1 - r];
        for (let c = 0; c < this.size; c++) {
          // Ascending along COL_DIR for left-col first
          const cVal = offsets[c];
          const px = n[0] * half + rDir[0] * rVal + cDir[0] * cVal;
          const py = n[1] * half + rDir[1] * rVal + cDir[1] * cVal;
          const pz = n[2] * half + rDir[2] * rVal + cDir[2] * cVal;

          const cubie = this.cubies.find(
            (cb) =>
              Math.abs(cb.gx - px) < 1e-4 &&
              Math.abs(cb.gy - py) < 1e-4 &&
              Math.abs(cb.gz - pz) < 1e-4,
          );
          const mat = cubie?.stickers[face];
          if (mat) {
            const colorCode = cells[r * this.size + c];
            mat.color.setHex(STICKER_COLORS[colorCode] ?? 0x94a3b8);
          }
        }
      }
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as CubeState;
    const meta = (snapshot.meta ?? {}) as CubeMeta;
    const hint = (snapshot.anim_hint ?? {}) as CubeHint;

    this.solved = Boolean(meta.solved);

    if (st.size !== this.size || this.cubies.length === 0) {
      this.rebuildCubies(snapshot);
    }

    this.detachPivotToStatic();
    this.paintStickers(st.faces);

    if (
      hint.type === "rotate_face" &&
      hint.face &&
      hint.axis &&
      typeof hint.quarters === "number" &&
      hint.quarters !== 0 &&
      animateMs > 0
    ) {
      const normal = FACE_NORMALS[hint.face];
      const axisName = hint.axis;
      const axisIndex = axisName === "x" ? 0 : axisName === "y" ? 1 : 2;
      const half = (this.size - 1) / 2;
      const layerCoord = normal[axisIndex] * half;

      for (const cb of this.cubies) {
        const coord = axisIndex === 0 ? cb.gx : axisIndex === 1 ? cb.gy : cb.gz;
        if (Math.abs(coord - layerCoord) < 1e-4) {
          this.staticGroup.remove(cb.group);
          this.pivotGroup.add(cb.group);
        }
      }

      // Rotate pivot back by -quarters initially and slerp to 0 (no drift).
      this.activeAxis = AXIS_VECTORS[axisName];
      this.startAngle = -hint.quarters * (Math.PI / 2);
      this.pivotGroup.quaternion.setFromAxisAngle(this.activeAxis, this.startAngle);
      this.animElapsed = 0;
      this.animDuration = Math.max(0.05, animateMs / 1000);
    } else {
      this.animElapsed = 0;
      this.animDuration = 0;
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.activeAxis && this.animDuration > 0) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      const t = easeInOutCubic(this.animElapsed / this.animDuration);
      const angle = this.startAngle * (1 - t);
      this.pivotGroup.quaternion.setFromAxisAngle(this.activeAxis, angle);
      if (this.animElapsed >= this.animDuration) {
        this.detachPivotToStatic();
        this.animDuration = 0;
      }
    }

    if (this.solved) {
      this.root.position.y = Math.sin(this.clockSec * 2.8) * 0.08;
      this.root.rotation.y += dt * 0.35;
    } else {
      this.root.position.y = 0;
      this.root.rotation.y = 0;
    }
  }

  dispose(): void {
    this.detachPivotToStatic();
    disposeObject3D(this.root);
    this.root.clear();
    this.cubieGeom?.dispose();
    this.stickerGeom?.dispose();
    this.bodyMat?.dispose();
    this.cubieGeom = null;
    this.stickerGeom = null;
    this.bodyMat = null;
    this.cubies = [];
  }
}

registerScene("cube", () => new CubeSceneRenderer());
