import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeInOutCubic,
  lerp,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

export interface FlipState {
  rows: number;
  cols: number;
  grid: number[][];
  rule_type: "cross" | "neighborhood" | "per_cell" | string;
  lit_count: number;
  offsets?: [number, number][];
  flip_map?: [number, number][][][];
}

interface FlipMeta {
  lit_count?: number;
  off_count?: number;
  total_cells?: number;
  total_steps?: number;
  solved?: boolean;
}

interface FlipHint {
  type?: string;
  pressed?: [number, number][];
  flipped?: [number, number][];
}

interface FlipTileVisual {
  r: number;
  c: number;
  value: 0 | 1;
  pivotGroup: THREE.Group;
  offFaceMat: THREE.MeshStandardMaterial;
  pressedRing: THREE.Mesh;
  pressedMat: THREE.MeshStandardMaterial;
  isPressed: boolean;
  isFlipping: boolean;
  startRotX: number;
  endRotX: number;
}

const BASE_TOP_Y = 0.04;
const TILE_BASE_Y = 0.24;

export function buildFlipSignature(st: FlipState): string {
  const rows = st.rows || 4;
  const cols = st.cols || 4;
  const rule = st.rule_type || "cross";
  let ruleDetail = "";
  if (Array.isArray(st.offsets)) {
    ruleDetail = st.offsets.map(([dr, dc]) => `${dr},${dc}`).join(";");
  } else if (Array.isArray(st.flip_map)) {
    ruleDetail = st.flip_map
      .map((row) =>
        (row ?? [])
          .map((targets) =>
            (targets ?? []).map(([tr, tc]) => `${tr},${tc}`).join("+"),
          )
          .join(","),
      )
      .join("/");
  }
  return `${rows}x${cols}|${rule}|${ruleDetail}`;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class FlipSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private tilesGroup = new THREE.Group();

  private tiles: FlipTileVisual[][] = [];
  private solvedRimMesh: THREE.Mesh | null = null;
  private solvedRimMat: THREE.MeshStandardMaterial | null = null;

  private rows = 4;
  private cols = 4;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private socketPadGeom: THREE.BufferGeometry | null = null;
  private tileCoreGeom: THREE.BufferGeometry | null = null;
  private tileFaceGeom: THREE.BufferGeometry | null = null;
  private tileInlayGeom: THREE.BufferGeometry | null = null;
  private pressedRingGeom: THREE.BufferGeometry | null = null;

  private socketMatA: THREE.MeshStandardMaterial | null = null;
  private socketMatB: THREE.MeshStandardMaterial | null = null;
  private coreRimMat: THREE.MeshStandardMaterial | null = null;
  private offInlayMat: THREE.MeshStandardMaterial | null = null;
  private onFaceMat: THREE.MeshStandardMaterial | null = null;
  private onInlayMat: THREE.MeshStandardMaterial | null = null;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as FlipState;
    const span = Math.max(4, st.rows || 4, st.cols || 4);
    setupStudioLighting(scene, {
      backgroundHex: 0x090d16,
      keyPosition: [span * 1.1, span * 1.6, span * 1.15],
      shadowExtent: span * 0.9,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.tilesGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as FlipState;
    const span = Math.max(4, st.rows || 4, st.cols || 4);
    return {
      position: [0, span * 1.25 + 0.95, span * 0.92 + 0.65],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.socketPadGeom = createRoundedBoxGeometry(0.92, 0.04, 0.92, 0.04, 1);
    this.socketPadGeom.userData.shared = true;

    this.tileCoreGeom = createRoundedBoxGeometry(0.84, 0.09, 0.84, 0.04, 2);
    this.tileCoreGeom.userData.shared = true;

    this.tileFaceGeom = createRoundedBoxGeometry(0.75, 0.036, 0.75, 0.03, 1);
    this.tileFaceGeom.userData.shared = true;

    this.tileInlayGeom = new THREE.TorusGeometry(0.18, 0.022, 8, 24);
    this.tileInlayGeom.rotateX(Math.PI / 2);
    this.tileInlayGeom.userData.shared = true;

    this.pressedRingGeom = new THREE.TorusGeometry(0.455, 0.022, 10, 32);
    this.pressedRingGeom.rotateX(Math.PI / 2);
    this.pressedRingGeom.userData.shared = true;

    this.socketMatA = new THREE.MeshStandardMaterial({
      color: 0x131c2e,
      roughness: 0.72,
      metalness: 0.22,
    });
    this.socketMatA.userData.shared = true;

    this.socketMatB = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.76,
      metalness: 0.22,
    });
    this.socketMatB.userData.shared = true;

    this.coreRimMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.26,
      metalness: 0.72,
    });
    this.coreRimMat.userData.shared = true;

    this.offInlayMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.45,
      metalness: 0.35,
    });
    this.offInlayMat.userData.shared = true;

    this.onFaceMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.76,
      roughness: 0.18,
      metalness: 0.2,
    });
    this.onFaceMat.userData.shared = true;

    this.onInlayMat = new THREE.MeshStandardMaterial({
      color: 0xfef3c7,
      emissive: 0xfde68a,
      emissiveIntensity: 0.92,
      roughness: 0.14,
      metalness: 0.15,
    });
    this.onInlayMat.userData.shared = true;
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.tilesGroup);
    this.tilesGroup.clear();
    this.tiles = [];
    this.solvedRimMesh = null;
    this.solvedRimMat = null;

    const st = snapshot.state as unknown as FlipState;
    this.rows = Math.max(1, st.rows || 4);
    this.cols = Math.max(1, st.cols || 4);
    this.boardSignature = buildFlipSignature(st);

    // Dark architectural magnetic baseplate
    const baseplate = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.9, 0.24, this.rows + 0.9, 0.14, 2),
      new THREE.MeshStandardMaterial({
        color: 0x0b1120,
        roughness: 0.68,
        metalness: 0.28,
      }),
    );
    baseplate.position.y = -0.1;
    baseplate.receiveShadow = true;
    this.staticGroup.add(baseplate);

    // Subtle brushed steel bevel trim around baseplate
    const trim = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.52, 0.08, this.rows + 0.52, 0.08, 1),
      new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        roughness: 0.38,
        metalness: 0.62,
      }),
    );
    trim.position.y = 0.0;
    trim.receiveShadow = true;
    this.staticGroup.add(trim);

    // Solved emerald-teal ambient glow rim (hidden unless solved === true)
    this.solvedRimMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x14b8a6,
      emissiveIntensity: 0,
      roughness: 0.22,
      transparent: true,
      opacity: 0.85,
    });
    this.solvedRimMesh = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.62, 0.06, this.rows + 0.62, 0.09, 1),
      this.solvedRimMat,
    );
    this.solvedRimMesh.position.y = 0.02;
    this.solvedRimMesh.visible = false;
    this.staticGroup.add(this.solvedRimMesh);

    // Build floating double-sided magnetic tiles & recessed sockets
    for (let r = 0; r < this.rows; r++) {
      const rowTiles: FlipTileVisual[] = [];
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.gridToWorld(r, c);
        const socket = new THREE.Mesh(
          this.socketPadGeom!,
          (r + c) % 2 === 0 ? this.socketMatA! : this.socketMatB!,
        );
        socket.position.set(wx, BASE_TOP_Y - 0.015, wz);
        socket.receiveShadow = true;
        this.staticGroup.add(socket);

        const pressedMat = new THREE.MeshStandardMaterial({
          color: 0x38bdf8,
          emissive: 0x0ea5e9,
          emissiveIntensity: 0.95,
          roughness: 0.2,
          transparent: true,
          opacity: 0.9,
        });
        const pressedRing = new THREE.Mesh(this.pressedRingGeom!, pressedMat);
        pressedRing.position.set(wx, BASE_TOP_Y + 0.018, wz);
        pressedRing.visible = false;
        this.tilesGroup.add(pressedRing);

        const pivotGroup = new THREE.Group();
        pivotGroup.position.set(wx, TILE_BASE_Y, wz);

        const core = new THREE.Mesh(this.tileCoreGeom!, this.coreRimMat!);
        core.castShadow = true;
        core.receiveShadow = true;
        pivotGroup.add(core);

        // +Y face: Dark slate (0 = OFF)
        const offFaceMat = new THREE.MeshStandardMaterial({
          color: 0x1e293b,
          emissive: 0x000000,
          emissiveIntensity: 0,
          roughness: 0.42,
          metalness: 0.26,
        });
        const offPlate = new THREE.Mesh(this.tileFaceGeom!, offFaceMat);
        offPlate.position.y = 0.04;
        offPlate.castShadow = true;
        offPlate.receiveShadow = true;
        pivotGroup.add(offPlate);

        const offInlay = new THREE.Mesh(this.tileInlayGeom!, this.offInlayMat!);
        offInlay.position.y = 0.058;
        pivotGroup.add(offInlay);

        // -Y face: Luminous amber/gold (1 = ON, faces UP when rotation.x === PI)
        const onPlate = new THREE.Mesh(this.tileFaceGeom!, this.onFaceMat!);
        onPlate.position.y = -0.04;
        onPlate.castShadow = true;
        onPlate.receiveShadow = true;
        pivotGroup.add(onPlate);

        const onInlay = new THREE.Mesh(this.tileInlayGeom!, this.onInlayMat!);
        onInlay.position.y = -0.058;
        pivotGroup.add(onInlay);

        this.tilesGroup.add(pivotGroup);

        rowTiles.push({
          r,
          c,
          value: 0,
          pivotGroup,
          offFaceMat,
          pressedRing,
          pressedMat,
          isPressed: false,
          isFlipping: false,
          startRotX: 0,
          endRotX: 0,
        });
      }
      this.tiles.push(rowTiles);
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as FlipState;
    const meta = (snapshot.meta ?? {}) as FlipMeta;
    const hint = (snapshot.anim_hint ?? {}) as FlipHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildFlipSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.tiles.length !== (st.rows || 4);
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    const pressedSet = new Set<string>();
    const flippedSet = new Set<string>();
    if (hint.type === "press") {
      if (Array.isArray(hint.pressed)) {
        for (const [pr, pc] of hint.pressed) {
          pressedSet.add(keyRC(pr, pc));
        }
      }
      if (!snapInstant && Array.isArray(hint.flipped)) {
        for (const [fr, fc] of hint.flipped) {
          flippedSet.add(keyRC(fr, fc));
        }
      }
    }

    // Apply or reset solved ambient emerald/teal glow (supports backward scrub cleanly)
    if (this.solvedRimMesh && this.solvedRimMat) {
      this.solvedRimMesh.visible = this.solved;
      this.solvedRimMat.emissiveIntensity = this.solved ? 0.55 : 0;
    }

    const grid = st.grid ?? [];
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const tile = this.tiles[r][c];
        const nextVal: 0 | 1 = Number(grid[r]?.[c] ?? 0) === 1 ? 1 : 0;
        const k = keyRC(r, c);
        const shouldFlip =
          !snapInstant && (flippedSet.has(k) || nextVal !== tile.value);

        tile.value = nextVal;
        tile.isPressed = pressedSet.has(k);
        tile.pressedRing.visible = tile.isPressed;

        if (shouldFlip) {
          tile.isFlipping = true;
          tile.endRotX = nextVal === 1 ? Math.PI : Math.PI * 2;
          tile.startRotX = tile.endRotX - Math.PI;
        } else {
          tile.isFlipping = false;
          tile.startRotX = nextVal === 1 ? Math.PI : 0;
          tile.endRotX = tile.startRotX;
        }

        if (this.solved) {
          tile.offFaceMat.color.setHex(0x0f3b36);
          tile.offFaceMat.emissive.setHex(0x10b981);
          tile.offFaceMat.emissiveIntensity = 0.28;
        } else {
          tile.offFaceMat.color.setHex(0x1e293b);
          tile.offFaceMat.emissive.setHex(0x000000);
          tile.offFaceMat.emissiveIntensity = 0;
        }
      }
    }

    this.animElapsed = 0;
    this.animDuration = !snapInstant && animateMs > 0 ? Math.max(0.06, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private syncAnimation(t: number): void {
    const eased = easeInOutCubic(t);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const tile = this.tiles[r][c];
        if (tile.isFlipping && t < 1) {
          tile.pivotGroup.rotation.x = lerp(tile.startRotX, tile.endRotX, eased);
          tile.pivotGroup.rotation.z = Math.sin(t * Math.PI) * 0.16;
          tile.pivotGroup.position.y = TILE_BASE_Y + Math.sin(t * Math.PI) * 0.34;
        } else {
          tile.isFlipping = false;
          tile.pivotGroup.rotation.x = tile.value === 1 ? Math.PI : 0;
          tile.pivotGroup.rotation.z = 0;
          tile.pivotGroup.position.y = TILE_BASE_Y;
        }
      }
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncAnimation(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    // Subtle pulse on pressed indicator rings
    const pressPulse = 0.72 + 0.28 * Math.sin(this.clockSec * 5.0);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const tile = this.tiles[r][c];
        if (tile.isPressed && tile.pressedRing.visible) {
          tile.pressedMat.emissiveIntensity = 0.65 + 0.5 * pressPulse;
        }
        if (this.solved && this.animDuration === 0) {
          const wave = 0.5 + 0.5 * Math.sin(this.clockSec * 2.6 - (r + c) * 0.4);
          tile.offFaceMat.emissiveIntensity = 0.2 + 0.18 * wave;
        }
      }
    }

    if (this.solved && this.animDuration === 0 && this.solvedRimMat) {
      this.solvedRimMat.emissiveIntensity =
        0.45 + 0.25 * Math.sin(this.clockSec * 2.8);
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.socketPadGeom?.dispose();
    this.tileCoreGeom?.dispose();
    this.tileFaceGeom?.dispose();
    this.tileInlayGeom?.dispose();
    this.pressedRingGeom?.dispose();

    this.socketMatA?.dispose();
    this.socketMatB?.dispose();
    this.coreRimMat?.dispose();
    this.offInlayMat?.dispose();
    this.onFaceMat?.dispose();
    this.onInlayMat?.dispose();

    this.socketPadGeom = null;
    this.tileCoreGeom = null;
    this.tileFaceGeom = null;
    this.tileInlayGeom = null;
    this.pressedRingGeom = null;

    this.socketMatA = null;
    this.socketMatB = null;
    this.coreRimMat = null;
    this.offInlayMat = null;
    this.onFaceMat = null;
    this.onInlayMat = null;

    this.tiles = [];
    this.solvedRimMesh = null;
    this.solvedRimMat = null;
  }
}

registerScene("flip", () => new FlipSceneRenderer());
