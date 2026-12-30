import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeOutCubic,
  lerp,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  createHiDpiCanvasTexture,
  disposeSharedMaterialMap,
} from "./canvasUtils.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

interface KlotskiPieceState {
  id: string;
  r: number;
  c: number;
  h: number;
  w: number;
  kind: "caocao" | "vertical" | "horizontal" | "soldier" | string;
}

interface KlotskiState {
  rows: number;
  cols: number;
  exit: [number, number];
  pieces: KlotskiPieceState[];
  grid?: (string | null)[][];
}

interface KlotskiMeta {
  total_steps?: number;
  solved?: boolean;
}

interface KlotskiHint {
  type?: string;
  piece?: string;
  dir?: string;
  from?: [number, number];
  to?: [number, number];
}

interface BlockVisual {
  id: string;
  kind: string;
  h: number;
  w: number;
  baseY: number;
  group: THREE.Group;
  fromX: number;
  fromZ: number;
  toX: number;
  toZ: number;
}

const BOARD_TOP_Y = 0.06;

export function buildKlotskiSignature(st: KlotskiState): string {
  const pieces = [...(st.pieces ?? [])]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((p) => `${p.id}:${p.h}x${p.w}:${p.kind}`)
    .join(";");
  return `${st.rows || 5}x${st.cols || 4}|${pieces}`;
}

function pieceWorldXZ(
  r: number,
  c: number,
  h: number,
  w: number,
  rows: number,
  cols: number,
): [number, number] {
  const x = c + (w - 1) * 0.5 - (cols - 1) * 0.5;
  const z = r + (h - 1) * 0.5 - (rows - 1) * 0.5;
  return [x, z];
}

function blockStyle(kind: string): {
  color: number;
  trimColor: number;
  height: number;
  textColor: string;
} {
  switch (kind) {
    case "caocao":
      return { color: 0x991b1b, trimColor: 0xf59e0b, height: 0.54, textColor: "#fef08a" };
    case "vertical":
      return { color: 0x6d3b1a, trimColor: 0x45240e, height: 0.42, textColor: "#fef3c7" };
    case "horizontal":
      return { color: 0xb0682c, trimColor: 0x784421, height: 0.42, textColor: "#fffbeb" };
    case "soldier":
    default:
      return { color: 0xd99f59, trimColor: 0x925e28, height: 0.38, textColor: "#271406" };
  }
}

export class KlotskiSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private blocksGroup = new THREE.Group();
  private blocks = new Map<string, BlockVisual>();
  private exitThresholdMat: THREE.MeshStandardMaterial | null = null;

  private rows = 5;
  private cols = 4;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private labelMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [6, 12, 8],
      shadowExtent: 6,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.blocksGroup);

    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(_snapshot: Snapshot): CameraPreset {
    return {
      position: [0, 7.6, 5.4],
      target: [0, 0, 0.15],
      fov: 40,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private getIdBadgeMaterial(id: string, colorHex: string): THREE.MeshStandardMaterial {
    const key = `${id}:${colorHex}`;
    const existing = this.labelMaterials.get(key);
    if (existing) return existing;

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = colorHex;
      ctx.font = id.length > 1
        ? "800 54px ui-sans-serif, system-ui, -apple-system, sans-serif"
        : "800 72px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(id, w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.35,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.labelMaterials.set(key, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.blocksGroup);
    this.blocksGroup.clear();
    this.blocks.clear();
    this.exitThresholdMat = null;

    const st = snapshot.state as unknown as KlotskiState;
    this.rows = st.rows || 5;
    this.cols = st.cols || 4;
    this.boardSignature = buildKlotskiSignature(st);

    // Dark teak recessed board bed
    const bedGeom = createRoundedBoxGeometry(this.cols + 0.16, 0.16, this.rows + 0.16, 0.06, 2);
    const bedMat = new THREE.MeshStandardMaterial({
      color: 0x26140c,
      roughness: 0.72,
      metalness: 0.06,
    });
    const bed = new THREE.Mesh(bedGeom, bedMat);
    bed.position.y = -0.02;
    bed.receiveShadow = true;
    this.staticGroup.add(bed);

    // Subtle inlaid 5x4 floor grid tiles
    const cellPadGeom = createRoundedBoxGeometry(0.92, 0.02, 0.92, 0.03, 1);
    const cellMatA = new THREE.MeshStandardMaterial({ color: 0x331b11, roughness: 0.78 });
    const cellMatB = new THREE.MeshStandardMaterial({ color: 0x2c170e, roughness: 0.78 });
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = pieceWorldXZ(r, c, 1, 1, this.rows, this.cols);
        const pad = new THREE.Mesh(cellPadGeom, (r + c) % 2 === 0 ? cellMatA : cellMatB);
        pad.position.set(wx, BOARD_TOP_Y - 0.005, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);
      }
    }

    // Warm rosewood outer frame with open bottom-center exit slot (cols 1..2)
    const rosewoodMat = new THREE.MeshStandardMaterial({
      color: 0x5c2224,
      roughness: 0.44,
      metalness: 0.08,
    });
    const frameH = 0.48;
    const frameThick = 0.34;
    const halfW = this.cols * 0.5; // 2.0
    const halfH = this.rows * 0.5; // 2.5

    const topRail = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + frameThick * 2, frameH, frameThick, 0.05, 2),
      rosewoodMat,
    );
    topRail.position.set(0, frameH * 0.5 - 0.06, -(halfH + frameThick * 0.5));
    topRail.castShadow = true;
    topRail.receiveShadow = true;
    this.staticGroup.add(topRail);

    const sideGeom = createRoundedBoxGeometry(
      frameThick,
      frameH,
      this.rows + frameThick * 2,
      0.05,
      2,
    );
    for (const sign of [-1, 1]) {
      const sideRail = new THREE.Mesh(sideGeom, rosewoodMat);
      sideRail.position.set(sign * (halfW + frameThick * 0.5), frameH * 0.5 - 0.06, 0);
      sideRail.castShadow = true;
      sideRail.receiveShadow = true;
      this.staticGroup.add(sideRail);
    }

    // Bottom-left & bottom-right frame stubs framing the central exit slot (cols 1..2)
    const stubW = 1.0 + frameThick;
    const stubGeom = createRoundedBoxGeometry(stubW, frameH, frameThick, 0.05, 2);
    for (const sign of [-1, 1]) {
      const stub = new THREE.Mesh(stubGeom, rosewoodMat);
      stub.position.set(
        sign * (1.0 + stubW * 0.5),
        frameH * 0.5 - 0.06,
        halfH + frameThick * 0.5,
      );
      stub.castShadow = true;
      stub.receiveShadow = true;
      this.staticGroup.add(stub);
    }

    // Glowing escape threshold strip in bottom-center exit slot
    this.exitThresholdMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.72,
      roughness: 0.25,
      metalness: 0.4,
    });
    const threshold = new THREE.Mesh(
      createRoundedBoxGeometry(1.94, 0.05, 0.3, 0.02, 1),
      this.exitThresholdMat,
    );
    threshold.position.set(0, BOARD_TOP_Y - 0.015, halfH + 0.16);
    this.staticGroup.add(threshold);

    // Carved wooden block visuals
    for (const p of st.pieces ?? []) {
      const style = blockStyle(p.kind);
      const bw = p.w - 0.08;
      const bd = p.h - 0.08;
      const bh = style.height;

      const group = new THREE.Group();
      const bodyGeom = createRoundedBoxGeometry(bw, bh, bd, 0.06, 2);
      const bodyMat = new THREE.MeshStandardMaterial({
        color: style.color,
        roughness: 0.36,
        metalness: p.kind === "caocao" ? 0.16 : 0.06,
      });
      const bodyMesh = new THREE.Mesh(bodyGeom, bodyMat);
      bodyMesh.castShadow = true;
      bodyMesh.receiveShadow = true;
      group.add(bodyMesh);

      // Decorative carved rim / gold collar on top
      const trimGeom = createRoundedBoxGeometry(bw - 0.1, 0.035, bd - 0.1, 0.03, 1);
      const trimMat = new THREE.MeshStandardMaterial({
        color: style.trimColor,
        roughness: p.kind === "caocao" ? 0.24 : 0.55,
        metalness: p.kind === "caocao" ? 0.65 : 0.08,
      });
      const trimMesh = new THREE.Mesh(trimGeom, trimMat);
      trimMesh.position.y = bh * 0.5 + 0.005;
      group.add(trimMesh);

      const badgeGeom = new THREE.PlaneGeometry(
        Math.min(bw, bd) * 0.68,
        Math.min(bw, bd) * 0.68,
      );
      const badge = new THREE.Mesh(badgeGeom, this.getIdBadgeMaterial(p.id, style.textColor));
      badge.rotation.x = -Math.PI / 2;
      badge.position.y = bh * 0.5 + 0.026;
      group.add(badge);

      const [wx, wz] = pieceWorldXZ(p.r, p.c, p.h, p.w, this.rows, this.cols);
      const baseY = BOARD_TOP_Y + bh * 0.5;
      group.position.set(wx, baseY, wz);
      this.blocksGroup.add(group);

      this.blocks.set(p.id, {
        id: p.id,
        kind: p.kind,
        h: p.h,
        w: p.w,
        baseY,
        group,
        fromX: wx,
        fromZ: wz,
        toX: wx,
        toZ: wz,
      });
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as KlotskiState;
    const meta = (snapshot.meta ?? {}) as KlotskiMeta;
    const hint = (snapshot.anim_hint ?? {}) as KlotskiHint;

    this.solved = Boolean(meta.solved);
    const nextSig = buildKlotskiSignature(st);
    const boardRebuilt = nextSig !== this.boardSignature || this.blocks.size === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";
    for (const p of st.pieces ?? []) {
      const bv = this.blocks.get(p.id);
      if (!bv) continue;
      const [wx, wz] = pieceWorldXZ(p.r, p.c, p.h, p.w, this.rows, this.cols);
      if (snapInstant) {
        bv.fromX = wx;
        bv.fromZ = wz;
      } else if (hint.type === "slide" && hint.piece === p.id && hint.from) {
        const [fx, fz] = pieceWorldXZ(
          hint.from[0],
          hint.from[1],
          p.h,
          p.w,
          this.rows,
          this.cols,
        );
        bv.fromX = fx;
        bv.fromZ = fz;
      } else {
        bv.fromX = bv.group.position.x;
        bv.fromZ = bv.group.position.z;
      }
      bv.toX = wx;
      bv.toZ = wz;
    }

    this.animElapsed = 0;
    this.animDuration = snapInstant ? 0 : Math.max(0.05, animateMs / 1000);
    if (this.animDuration === 0) {
      this.syncBlocks(1);
    }
  }

  private syncBlocks(t: number): void {
    const eased = easeOutCubic(t);
    for (const bv of this.blocks.values()) {
      bv.group.position.x = lerp(bv.fromX, bv.toX, eased);
      bv.group.position.z = lerp(bv.fromZ, bv.toZ, eased);
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncBlocks(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.exitThresholdMat) {
      if (this.solved) {
        this.exitThresholdMat.color.setHex(0x10b981);
        this.exitThresholdMat.emissive.setHex(0x34d399);
        this.exitThresholdMat.emissiveIntensity = 0.85 + 0.4 * Math.sin(this.clockSec * 5.0);
      } else {
        this.exitThresholdMat.color.setHex(0xf59e0b);
        this.exitThresholdMat.emissive.setHex(0xf59e0b);
        this.exitThresholdMat.emissiveIntensity = 0.55 + 0.2 * Math.sin(this.clockSec * 2.5);
      }
    }

    const cao = this.blocks.get("C");
    if (cao) {
      cao.group.position.y = this.solved
        ? cao.baseY + Math.abs(Math.sin(this.clockSec * 4.5)) * 0.1
        : cao.baseY;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    disposeSharedMaterialMap(this.labelMaterials);
    this.blocks.clear();
    this.exitThresholdMat = null;
  }
}

registerScene("klotski", () => new KlotskiSceneRenderer());
