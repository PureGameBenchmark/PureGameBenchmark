import * as THREE from "three";
import {
  clamp,
  createRoundedBoxGeometry,
  disposeObject3D,
  easeInOutCubic,
  easeOutCubic,
  lerp,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

export type PegCellState = "void" | "empty" | "peg";

export interface PegsState {
  rows: number;
  cols: number;
  variant: string;
  grid: PegCellState[][];
  target: [number, number];
}

interface PegsMeta {
  peg_count?: number;
  initial_peg_count?: number;
  hole_count?: number;
  legal_move_count?: number;
  total_steps?: number;
  solved?: boolean;
  deadlock?: boolean;
}

export interface PegsJumpMove {
  from: [number, number];
  over: [number, number];
  to: [number, number];
  dir?: string;
}

interface PegsHint {
  type?: string;
  moves?: PegsJumpMove[];
}

interface JumpSegment {
  t0: number;
  t1: number;
  fromX: number;
  fromZ: number;
  toX: number;
  toZ: number;
}

interface MarbleVisual {
  mesh: THREE.Mesh;
  mat: THREE.MeshPhysicalMaterial;
  initX: number;
  initZ: number;
  finalRC: [number, number];
  finalX: number;
  finalZ: number;
  jumps: JumpSegment[];
  captureWindow: { t0: number; t1: number } | null;
}

const BOARD_TOP_Y = 0.08;
const MARBLE_RADIUS = 0.3;
const MARBLE_REST_Y = BOARD_TOP_Y + MARBLE_RADIUS - 0.045;
const JUMP_ARC_HEIGHT = 0.92;

export function buildPegsSignature(st: PegsState): string {
  const rows = st.rows || 7;
  const cols = st.cols || 7;
  const variant = st.variant || "custom";
  const tr = st.target?.[0] ?? 0;
  const tc = st.target?.[1] ?? 0;
  const mask = (st.grid ?? [])
    .map((row) =>
      (row ?? []).map((cell) => (cell === "void" ? "." : "#")).join(""),
    )
    .join("/");
  return `${rows}x${cols}|${variant}|t:${tr},${tc}|${mask}`;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class PegsSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private marblesGroup = new THREE.Group();

  private marbles: MarbleVisual[] = [];
  private rimMat: THREE.MeshStandardMaterial | null = null;
  private victoryHalo: THREE.Mesh | null = null;
  private victoryHaloMat: THREE.MeshStandardMaterial | null = null;

  private rows = 7;
  private cols = 7;
  private targetRC: [number, number] = [3, 3];
  private boardSignature = "";
  private solved = false;
  private deadlock = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private woodCellGeom: THREE.BufferGeometry | null = null;
  private woodSkirtGeom: THREE.BufferGeometry | null = null;
  private dimpleGeom: THREE.BufferGeometry | null = null;
  private collarGeom: THREE.BufferGeometry | null = null;
  private targetRingGeom: THREE.BufferGeometry | null = null;
  private targetDiscGeom: THREE.BufferGeometry | null = null;
  private rimBarXGeom: THREE.BufferGeometry | null = null;
  private rimBarZGeom: THREE.BufferGeometry | null = null;
  private marbleGeom: THREE.BufferGeometry | null = null;
  private haloGeom: THREE.BufferGeometry | null = null;

  private woodTopMat: THREE.MeshStandardMaterial | null = null;
  private woodSkirtMat: THREE.MeshStandardMaterial | null = null;
  private dimpleMat: THREE.MeshStandardMaterial | null = null;
  private collarMat: THREE.MeshStandardMaterial | null = null;
  private targetBrassMat: THREE.MeshStandardMaterial | null = null;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as PegsState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    setupStudioLighting(scene, {
      backgroundHex: 0x110c09,
      keyPosition: [span * 0.95, span * 1.48, span * 1.0],
      shadowExtent: span * 0.82,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.marblesGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as PegsState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    return {
      position: [0, span * 1.18 + 0.9, span * 0.88 + 0.6],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.woodCellGeom = createRoundedBoxGeometry(1.06, 0.28, 1.06, 0.08, 2);
    this.woodCellGeom.userData.shared = true;

    this.woodSkirtGeom = createRoundedBoxGeometry(1.2, 0.18, 1.2, 0.1, 2);
    this.woodSkirtGeom.userData.shared = true;

    this.dimpleGeom = new THREE.CylinderGeometry(0.32, 0.21, 0.055, 22);
    this.dimpleGeom.userData.shared = true;

    this.collarGeom = new THREE.TorusGeometry(0.33, 0.032, 8, 24);
    this.collarGeom.rotateX(Math.PI / 2);
    this.collarGeom.userData.shared = true;

    this.targetRingGeom = new THREE.TorusGeometry(0.39, 0.042, 12, 32);
    this.targetRingGeom.rotateX(Math.PI / 2);
    this.targetRingGeom.userData.shared = true;

    this.targetDiscGeom = new THREE.CylinderGeometry(0.16, 0.16, 0.012, 20);
    this.targetDiscGeom.userData.shared = true;

    this.rimBarXGeom = createRoundedBoxGeometry(1.14, 0.1, 0.09, 0.025, 1);
    this.rimBarXGeom.userData.shared = true;

    this.rimBarZGeom = createRoundedBoxGeometry(0.09, 0.1, 1.14, 0.025, 1);
    this.rimBarZGeom.userData.shared = true;

    this.marbleGeom = new THREE.SphereGeometry(MARBLE_RADIUS, 24, 18);
    this.marbleGeom.userData.shared = true;

    this.haloGeom = new THREE.TorusGeometry(0.42, 0.036, 12, 32);
    this.haloGeom.rotateX(Math.PI / 2);
    this.haloGeom.userData.shared = true;

    this.woodTopMat = new THREE.MeshStandardMaterial({
      color: 0x4a2c18,
      roughness: 0.48,
      metalness: 0.06,
    });
    this.woodTopMat.userData.shared = true;

    this.woodSkirtMat = new THREE.MeshStandardMaterial({
      color: 0x2a160c,
      roughness: 0.62,
      metalness: 0.08,
    });
    this.woodSkirtMat.userData.shared = true;

    this.dimpleMat = new THREE.MeshStandardMaterial({
      color: 0x1a0d06,
      roughness: 0.78,
      metalness: 0.04,
    });
    this.dimpleMat.userData.shared = true;

    this.collarMat = new THREE.MeshStandardMaterial({
      color: 0x5c361d,
      roughness: 0.42,
      metalness: 0.08,
    });
    this.collarMat.userData.shared = true;

    this.targetBrassMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0x78350f,
      emissiveIntensity: 0.32,
      roughness: 0.2,
      metalness: 0.85,
    });
    this.targetBrassMat.userData.shared = true;
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.marblesGroup);
    this.marblesGroup.clear();
    this.marbles = [];
    this.rimMat = null;
    this.victoryHalo = null;
    this.victoryHaloMat = null;

    const st = snapshot.state as unknown as PegsState;
    this.rows = Math.max(1, st.rows || 7);
    this.cols = Math.max(1, st.cols || 7);
    this.targetRC = [st.target?.[0] ?? 0, st.target?.[1] ?? 0];
    this.boardSignature = buildPegsSignature(st);

    const grid = st.grid ?? [];
    const isPlayable = (r: number, c: number): boolean =>
      r >= 0 &&
      r < this.rows &&
      c >= 0 &&
      c < this.cols &&
      grid[r]?.[c] !== "void";

    this.rimMat = new THREE.MeshStandardMaterial({
      color: 0x2d180d,
      emissive: 0x000000,
      emissiveIntensity: 0,
      roughness: 0.42,
      metalness: 0.24,
    });

    // Sculpted walnut board strictly matching the playable mask (void omitted)
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        if (!isPlayable(r, c)) continue;
        const [wx, wz] = this.gridToWorld(r, c);

        const skirt = new THREE.Mesh(this.woodSkirtGeom!, this.woodSkirtMat!);
        skirt.position.set(wx, -0.18, wz);
        skirt.receiveShadow = true;
        this.staticGroup.add(skirt);

        const block = new THREE.Mesh(this.woodCellGeom!, this.woodTopMat!);
        block.position.set(wx, -0.06, wz);
        block.receiveShadow = true;
        block.castShadow = true;
        this.staticGroup.add(block);

        // Recessed hole dimple + wooden collar
        const dimple = new THREE.Mesh(this.dimpleGeom!, this.dimpleMat!);
        dimple.position.set(wx, BOARD_TOP_Y - 0.012, wz);
        dimple.receiveShadow = true;
        this.staticGroup.add(dimple);

        const collar = new THREE.Mesh(this.collarGeom!, this.collarMat!);
        collar.position.set(wx, BOARD_TOP_Y + 0.005, wz);
        this.staticGroup.add(collar);

        // Inlaid brass/gold ring at state.target
        if (r === this.targetRC[0] && c === this.targetRC[1]) {
          const brassRing = new THREE.Mesh(
            this.targetRingGeom!,
            this.targetBrassMat!,
          );
          brassRing.position.set(wx, BOARD_TOP_Y + 0.015, wz);
          this.staticGroup.add(brassRing);

          const brassDisc = new THREE.Mesh(
            this.targetDiscGeom!,
            this.targetBrassMat!,
          );
          brassDisc.position.set(wx, BOARD_TOP_Y + 0.018, wz);
          this.staticGroup.add(brassDisc);
        }

        // Perimeter rim bars along exposed borders against void/OOB
        if (!isPlayable(r - 1, c)) {
          const topRim = new THREE.Mesh(this.rimBarXGeom!, this.rimMat);
          topRim.position.set(wx, BOARD_TOP_Y - 0.02, wz - 0.54);
          this.staticGroup.add(topRim);
        }
        if (!isPlayable(r + 1, c)) {
          const botRim = new THREE.Mesh(this.rimBarXGeom!, this.rimMat);
          botRim.position.set(wx, BOARD_TOP_Y - 0.02, wz + 0.54);
          this.staticGroup.add(botRim);
        }
        if (!isPlayable(r, c - 1)) {
          const leftRim = new THREE.Mesh(this.rimBarZGeom!, this.rimMat);
          leftRim.position.set(wx - 0.54, BOARD_TOP_Y - 0.02, wz);
          this.staticGroup.add(leftRim);
        }
        if (!isPlayable(r, c + 1)) {
          const rightRim = new THREE.Mesh(this.rimBarZGeom!, this.rimMat);
          rightRim.position.set(wx + 0.54, BOARD_TOP_Y - 0.02, wz);
          this.staticGroup.add(rightRim);
        }
      }
    }

    // Victory golden halo over target hole (shown only when solved === true)
    const [tx, tz] = this.gridToWorld(this.targetRC[0], this.targetRC[1]);
    this.victoryHaloMat = new THREE.MeshStandardMaterial({
      color: 0xfde047,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.95,
      roughness: 0.16,
      metalness: 0.55,
    });
    this.victoryHalo = new THREE.Mesh(this.haloGeom!, this.victoryHaloMat);
    this.victoryHalo.position.set(tx, MARBLE_REST_Y + 0.04, tz);
    this.victoryHalo.visible = false;
    this.staticGroup.add(this.victoryHalo);
  }

  private createMarbleVisual(
    r: number,
    c: number,
    finalRC: [number, number],
  ): MarbleVisual {
    const [initX, initZ] = this.gridToWorld(r, c);
    const [finalX, finalZ] = this.gridToWorld(finalRC[0], finalRC[1]);
    const isTargetFinal =
      finalRC[0] === this.targetRC[0] && finalRC[1] === this.targetRC[1];

    const mat = new THREE.MeshPhysicalMaterial({
      color: this.solved && isTargetFinal ? 0xfbbf24 : 0x0284c7,
      emissive:
        this.solved && isTargetFinal
          ? 0xf59e0b
          : this.deadlock
            ? 0x7f1d1d
            : 0x082f49,
      emissiveIntensity:
        this.solved && isTargetFinal ? 0.52 : this.deadlock ? 0.24 : 0.12,
      roughness: 0.08,
      metalness: 0.06,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
    });

    const mesh = new THREE.Mesh(this.marbleGeom!, mat);
    mesh.position.set(initX, MARBLE_REST_Y, initZ);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.marblesGroup.add(mesh);

    return {
      mesh,
      mat,
      initX,
      initZ,
      finalRC,
      finalX,
      finalZ,
      jumps: [],
      captureWindow: null,
    };
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as PegsState;
    const meta = (snapshot.meta ?? {}) as PegsMeta;
    const hint = (snapshot.anim_hint ?? {}) as PegsHint;

    this.solved = Boolean(meta.solved);
    this.deadlock = !this.solved && Boolean(meta.deadlock);

    const nextSig = buildPegsSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.rimMat === null;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    // Update or reset board perimeter rim state (supports backward scrub cleanly)
    if (this.rimMat) {
      if (this.deadlock) {
        this.rimMat.color.setHex(0x7f1d1d);
        this.rimMat.emissive.setHex(0xdc2626);
        this.rimMat.emissiveIntensity = 0.62;
      } else if (this.solved) {
        this.rimMat.color.setHex(0x92400e);
        this.rimMat.emissive.setHex(0xf59e0b);
        this.rimMat.emissiveIntensity = 0.42;
      } else {
        this.rimMat.color.setHex(0x2d180d);
        this.rimMat.emissive.setHex(0x000000);
        this.rimMat.emissiveIntensity = 0;
      }
    }

    if (this.victoryHalo) {
      this.victoryHalo.visible = false;
      this.victoryHalo.scale.set(1, 1, 1);
    }

    // Rebuild marble visuals cleanly for this snapshot & animation sequence
    disposeObject3D(this.marblesGroup);
    this.marblesGroup.clear();
    this.marbles = [];

    const grid = st.grid ?? [];
    const moves =
      !snapInstant &&
      hint.type === "jump" &&
      Array.isArray(hint.moves) &&
      hint.moves.length > 0
        ? hint.moves
        : [];

    let usedReverseTrace = false;
    if (moves.length > 0) {
      const sim: PegCellState[][] = grid.map((row) => [...row]);
      let validChain = true;
      for (let i = moves.length - 1; i >= 0; i--) {
        const m = moves[i];
        const sr = m?.from?.[0];
        const sc = m?.from?.[1];
        const mr = m?.over?.[0];
        const mc = m?.over?.[1];
        const er = m?.to?.[0];
        const ec = m?.to?.[1];
        if (
          sr === undefined ||
          mr === undefined ||
          er === undefined ||
          sim[er]?.[ec] !== "peg" ||
          sim[mr]?.[mc] !== "empty" ||
          sim[sr]?.[sc] !== "empty"
        ) {
          validChain = false;
          break;
        }
        sim[er][ec] = "empty";
        sim[mr][mc] = "peg";
        sim[sr][sc] = "peg";
      }

      if (validChain) {
        usedReverseTrace = true;
        const activeByCell = new Map<string, MarbleVisual>();
        for (let r = 0; r < this.rows; r++) {
          for (let c = 0; c < this.cols; c++) {
            if (sim[r]?.[c] === "peg") {
              const mv = this.createMarbleVisual(r, c, [r, c]);
              activeByCell.set(keyRC(r, c), mv);
              this.marbles.push(mv);
            }
          }
        }

        const nMoves = moves.length;
        for (let k = 0; k < nMoves; k++) {
          const m = moves[k];
          const t0 = k / nMoves;
          const t1 = (k + 1) / nMoves;
          const fromKey = keyRC(m.from[0], m.from[1]);
          const overKey = keyRC(m.over[0], m.over[1]);
          const toKey = keyRC(m.to[0], m.to[1]);

          const jumper = activeByCell.get(fromKey);
          if (jumper) {
            const [fx, fz] = this.gridToWorld(m.from[0], m.from[1]);
            const [tx, tz] = this.gridToWorld(m.to[0], m.to[1]);
            jumper.jumps.push({ t0, t1, fromX: fx, fromZ: fz, toX: tx, toZ: tz });
            jumper.finalRC = [m.to[0], m.to[1]];
            jumper.finalX = tx;
            jumper.finalZ = tz;
            const isTargetFinal =
              m.to[0] === this.targetRC[0] && m.to[1] === this.targetRC[1];
            if (this.solved && isTargetFinal) {
              jumper.mat.color.setHex(0xfbbf24);
              jumper.mat.emissive.setHex(0xf59e0b);
              jumper.mat.emissiveIntensity = 0.52;
            }
            activeByCell.delete(fromKey);
            activeByCell.set(toKey, jumper);
          }

          const captured = activeByCell.get(overKey);
          if (captured) {
            captured.captureWindow = { t0, t1 };
            activeByCell.delete(overKey);
          }
        }
      }
    }

    if (!usedReverseTrace) {
      const lastMove = moves.length > 0 ? moves[moves.length - 1] : null;
      const lastToKey = lastMove
        ? keyRC(lastMove.to[0], lastMove.to[1])
        : null;

      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          if (grid[r]?.[c] !== "peg") continue;
          const k = keyRC(r, c);
          if (lastMove && k === lastToKey) {
            const mv = this.createMarbleVisual(
              lastMove.from[0],
              lastMove.from[1],
              [r, c],
            );
            const [fx, fz] = this.gridToWorld(lastMove.from[0], lastMove.from[1]);
            const [tx, tz] = this.gridToWorld(r, c);
            mv.jumps.push({ t0: 0, t1: 1, fromX: fx, fromZ: fz, toX: tx, toZ: tz });
            this.marbles.push(mv);
          } else {
            this.marbles.push(this.createMarbleVisual(r, c, [r, c]));
          }
        }
      }

      if (lastMove) {
        const cap = this.createMarbleVisual(
          lastMove.over[0],
          lastMove.over[1],
          [lastMove.over[0], lastMove.over[1]],
        );
        cap.captureWindow = { t0: 0, t1: 1 };
        this.marbles.push(cap);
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
    for (const mv of this.marbles) {
      if (mv.captureWindow) {
        const { t0, t1 } = mv.captureWindow;
        if (t < t0) {
          mv.mesh.visible = true;
          mv.mesh.scale.set(1, 1, 1);
          mv.mesh.position.set(mv.initX, MARBLE_REST_Y, mv.initZ);
          mv.mat.transparent = false;
          mv.mat.opacity = 1;
        } else if (t >= t1) {
          mv.mesh.visible = false;
          mv.mesh.scale.set(1, 1, 1);
          mv.mat.transparent = false;
          mv.mat.opacity = 1;
        } else {
          const u = (t - t0) / Math.max(1e-6, t1 - t0);
          const shrink = easeOutCubic(clamp((u - 0.15) / 0.78, 0, 1));
          const s = lerp(1.0, 0.05, shrink);
          mv.mesh.visible = true;
          mv.mesh.scale.set(s, s, s);
          mv.mesh.position.set(
            mv.initX,
            lerp(MARBLE_REST_Y, BOARD_TOP_Y - 0.04, shrink),
            mv.initZ,
          );
          mv.mat.transparent = true;
          mv.mat.opacity = lerp(1.0, 0.0, shrink);
        }
        continue;
      }

      mv.mesh.visible = true;
      mv.mesh.scale.set(1, 1, 1);
      mv.mat.transparent = false;
      mv.mat.opacity = 1;

      if (mv.jumps.length === 0 || t >= 1) {
        mv.mesh.position.set(mv.finalX, MARBLE_REST_Y, mv.finalZ);
      } else {
        let placed = false;
        for (let i = 0; i < mv.jumps.length; i++) {
          const seg = mv.jumps[i];
          if (t < seg.t0) {
            mv.mesh.position.set(seg.fromX, MARBLE_REST_Y, seg.fromZ);
            placed = true;
            break;
          }
          if (t >= seg.t0 && t < seg.t1) {
            const u = (t - seg.t0) / Math.max(1e-6, seg.t1 - seg.t0);
            const exz = easeInOutCubic(u);
            const wx = lerp(seg.fromX, seg.toX, exz);
            const wz = lerp(seg.fromZ, seg.toZ, exz);
            // Parabolic arc peaking cleanly at mid-jump (u = 0.5)
            const arcY = MARBLE_REST_Y + 4 * JUMP_ARC_HEIGHT * u * (1 - u);
            mv.mesh.position.set(wx, arcY, wz);
            placed = true;
            break;
          }
        }
        if (!placed) {
          mv.mesh.position.set(mv.finalX, MARBLE_REST_Y, mv.finalZ);
        }
      }
    }

    if (this.victoryHalo) {
      this.victoryHalo.visible = this.solved && t >= 1;
      if (!this.victoryHalo.visible) {
        this.victoryHalo.scale.set(1, 1, 1);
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

    if (this.deadlock && this.rimMat) {
      const pulse = 0.5 + 0.5 * Math.sin(this.clockSec * 4.2);
      this.rimMat.emissiveIntensity = 0.42 + 0.42 * pulse;
    }

    if (this.solved && this.animDuration === 0 && this.victoryHalo && this.victoryHaloMat) {
      this.victoryHalo.visible = true;
      const haloWave = 0.5 + 0.5 * Math.sin(this.clockSec * 3.4);
      const s = 0.96 + 0.08 * haloWave;
      this.victoryHalo.scale.set(s, 1, s);
      this.victoryHalo.position.y = MARBLE_REST_Y + 0.03 + 0.04 * haloWave;
      this.victoryHaloMat.emissiveIntensity = 0.72 + 0.45 * haloWave;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.woodCellGeom?.dispose();
    this.woodSkirtGeom?.dispose();
    this.dimpleGeom?.dispose();
    this.collarGeom?.dispose();
    this.targetRingGeom?.dispose();
    this.targetDiscGeom?.dispose();
    this.rimBarXGeom?.dispose();
    this.rimBarZGeom?.dispose();
    this.marbleGeom?.dispose();
    this.haloGeom?.dispose();

    this.woodTopMat?.dispose();
    this.woodSkirtMat?.dispose();
    this.dimpleMat?.dispose();
    this.collarMat?.dispose();
    this.targetBrassMat?.dispose();

    this.woodCellGeom = null;
    this.woodSkirtGeom = null;
    this.dimpleGeom = null;
    this.collarGeom = null;
    this.targetRingGeom = null;
    this.targetDiscGeom = null;
    this.rimBarXGeom = null;
    this.rimBarZGeom = null;
    this.marbleGeom = null;
    this.haloGeom = null;

    this.woodTopMat = null;
    this.woodSkirtMat = null;
    this.dimpleMat = null;
    this.collarMat = null;
    this.targetBrassMat = null;

    this.marbles = [];
    this.rimMat = null;
    this.victoryHalo = null;
    this.victoryHaloMat = null;
  }
}

registerScene("pegs", () => new PegsSceneRenderer());
