import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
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

interface SokobanState {
  rows: number;
  cols: number;
  walls: [number, number][];
  targets: [number, number][];
  boxes: [number, number][];
  player: [number, number];
  grid?: string[];
}

interface SokobanMeta {
  steps_in_chance?: number;
  total_steps?: number;
  chances_used?: number;
  max_chances?: number;
  pushes?: number;
  solved?: boolean;
  deadlock?: boolean;
}

interface SokobanHint {
  type?: string;
  direction?: string;
  player_from?: [number, number];
  player_to?: [number, number];
  pushed?: boolean;
  box_from?: [number, number] | null;
  box_to?: [number, number] | null;
  blocked?: boolean;
}

interface BoxVisual {
  group: THREE.Group;
  bodyMat: THREE.MeshStandardMaterial;
  trimMat: THREE.MeshStandardMaterial;
  fromX: number;
  fromZ: number;
  toX: number;
  toZ: number;
  row: number;
  col: number;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export function buildSokobanBoardSignature(st: SokobanState): string {
  const walls = st.walls.map(([r, c]) => `${r},${c}`).join(";");
  const targets = st.targets.map(([r, c]) => `${r},${c}`).join(";");
  return `${st.rows}x${st.cols}|w:${walls}|t:${targets}`;
}

function dirToYaw(dir?: string): number | null {
  switch (dir?.toUpperCase()) {
    case "R":
      return Math.PI * 0.5;
    case "L":
      return -Math.PI * 0.5;
    case "U":
      return Math.PI;
    case "D":
      return 0;
    default:
      return null;
  }
}

export class SokobanSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private targetRings: THREE.Mesh[] = [];
  private targetMats: THREE.MeshStandardMaterial[] = [];
  private boxVisuals: BoxVisual[] = [];
  private playerGroup = new THREE.Group();

  private rows = 0;
  private cols = 0;
  private boardSignature = "";
  private wallSet = new Set<string>();
  private targetSet = new Set<string>();

  private playerFrom = new THREE.Vector3();
  private playerTo = new THREE.Vector3();
  private playerYaw = 0;
  private playerTargetYaw = 0;
  private bumpOffset = new THREE.Vector3();
  private animElapsed = 0;
  private animDuration = 0;
  private isBlockedBump = false;
  private isSolved = false;
  private isDeadlock = false;
  private clockSec = 0;

  private boxGeom: THREE.BufferGeometry | null = null;
  private crateBraceGeom: THREE.BufferGeometry | null = null;
  private sharedBoxWood = new THREE.Color(0xd97706);
  private sharedBoxGoal = new THREE.Color(0x10b981);
  private sharedBraceWood = new THREE.Color(0x78350f);
  private sharedBraceGoal = new THREE.Color(0xfbbf24);

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [9, 16, 11],
      shadowExtent: 12,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);

    this.boxGeom = createRoundedBoxGeometry(0.78, 0.78, 0.78, 0.06, 3);
    this.boxGeom.userData.shared = true;
    this.crateBraceGeom = new THREE.BoxGeometry(0.82, 0.11, 0.82);
    this.crateBraceGeom.userData.shared = true;

    this.buildPlayerMesh();
    this.root.add(this.playerGroup);

    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as SokobanState;
    const rows = Math.max(4, st.rows || 7);
    const cols = Math.max(4, st.cols || 7);
    const span = Math.max(rows, cols);
    return {
      position: [0, span * 1.15, span * 0.95],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private gridToWorld(r: number, c: number): [number, number] {
    const x = c - (this.cols - 1) / 2;
    const z = r - (this.rows - 1) / 2;
    return [x, z];
  }

  private buildPlayerMesh(): void {
    this.playerGroup.clear();

    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.35,
      metalness: 0.15,
    });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.3, 0.48, 20), bodyMat);
    body.position.y = 0.28;
    body.castShadow = true;
    body.receiveShadow = true;
    this.playerGroup.add(body);

    const headMat = new THREE.MeshStandardMaterial({
      color: 0xfef3c7,
      roughness: 0.4,
    });
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.18, 20, 16), headMat);
    head.position.y = 0.64;
    head.castShadow = true;
    this.playerGroup.add(head);

    const helmetMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.25,
      metalness: 0.3,
    });
    const helmet = new THREE.Mesh(
      new THREE.SphereGeometry(0.205, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.55),
      helmetMat,
    );
    helmet.position.y = 0.66;
    helmet.castShadow = true;
    this.playerGroup.add(helmet);

    const visor = new THREE.Mesh(
      new THREE.BoxGeometry(0.22, 0.05, 0.16),
      helmetMat,
    );
    visor.position.set(0, 0.65, 0.17);
    this.playerGroup.add(visor);
  }

  private computeInteriorFloor(st: SokobanState): Set<string> {
    const interior = new Set<string>();
    const dirs = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    const queue: [number, number][] = [];
    const seeds: [number, number][] = [st.player, ...st.boxes, ...st.targets];
    for (const [r, c] of seeds) {
      const k = keyRC(r, c);
      if (!this.wallSet.has(k) && !interior.has(k)) {
        interior.add(k);
        queue.push([r, c]);
      }
    }
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const [dr, dc] of dirs) {
        const nr = cur[0] + dr;
        const nc = cur[1] + dc;
        if (nr < 0 || nr >= st.rows || nc < 0 || nc >= st.cols) {
          continue;
        }
        const nk = keyRC(nr, nc);
        if (!this.wallSet.has(nk) && !interior.has(nk)) {
          interior.add(nk);
          queue.push([nr, nc]);
        }
      }
    }
    return interior;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    this.targetRings = [];
    this.targetMats = [];

    for (const bv of this.boxVisuals) {
      this.root.remove(bv.group);
      disposeObject3D(bv.group);
    }
    this.boxVisuals = [];

    const st = snapshot.state as unknown as SokobanState;
    this.rows = st.rows;
    this.cols = st.cols;
    this.boardSignature = buildSokobanBoardSignature(st);
    this.wallSet = new Set(st.walls.map(([r, c]) => keyRC(r, c)));
    this.targetSet = new Set(st.targets.map(([r, c]) => keyRC(r, c)));

    const interior = this.computeInteriorFloor(st);

    // Base plinth
    const plinthGeom = createRoundedBoxGeometry(this.cols + 0.6, 0.36, this.rows + 0.6, 0.12, 2);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.85,
      metalness: 0.1,
    });
    const plinth = new THREE.Mesh(plinthGeom, plinthMat);
    plinth.position.y = -0.22;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    const tileGeom = createRoundedBoxGeometry(0.94, 0.1, 0.94, 0.04, 2);
    const tileMatA = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.78 });
    const tileMatB = new THREE.MeshStandardMaterial({ color: 0x263449, roughness: 0.78 });

    const wallBaseGeom = createRoundedBoxGeometry(0.94, 0.88, 0.94, 0.06, 2);
    const wallCapGeom = createRoundedBoxGeometry(0.86, 0.14, 0.86, 0.04, 2);
    const wallMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.72,
      metalness: 0.08,
    });
    const wallCapMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.62,
      metalness: 0.12,
    });

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const k = keyRC(r, c);
        const [wx, wz] = this.gridToWorld(r, c);
        if (this.wallSet.has(k)) {
          const wall = new THREE.Mesh(wallBaseGeom, wallMat);
          wall.position.set(wx, 0.44, wz);
          wall.castShadow = true;
          wall.receiveShadow = true;
          this.staticGroup.add(wall);

          const cap = new THREE.Mesh(wallCapGeom, wallCapMat);
          cap.position.set(wx, 0.92, wz);
          cap.castShadow = true;
          cap.receiveShadow = true;
          this.staticGroup.add(cap);
        } else if (interior.has(k)) {
          const tile = new THREE.Mesh(tileGeom, (r + c) % 2 === 0 ? tileMatA : tileMatB);
          tile.position.set(wx, -0.04, wz);
          tile.receiveShadow = true;
          this.staticGroup.add(tile);
        }
      }
    }

    // Glowing target pads
    const padGeom = new THREE.CylinderGeometry(0.32, 0.36, 0.04, 24);
    const ringGeom = new THREE.TorusGeometry(0.34, 0.035, 10, 28);
    for (const [tr, tc] of st.targets) {
      const [wx, wz] = this.gridToWorld(tr, tc);
      const padMat = new THREE.MeshStandardMaterial({
        color: 0x059669,
        emissive: 0x10b981,
        emissiveIntensity: 0.55,
        roughness: 0.3,
      });
      const pad = new THREE.Mesh(padGeom, padMat);
      pad.position.set(wx, 0.02, wz);
      pad.receiveShadow = true;
      this.staticGroup.add(pad);

      const ringMat = new THREE.MeshStandardMaterial({
        color: 0x34d399,
        emissive: 0x34d399,
        emissiveIntensity: 0.85,
        roughness: 0.2,
      });
      const ring = new THREE.Mesh(ringGeom, ringMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.set(wx, 0.045, wz);
      this.staticGroup.add(ring);
      this.targetRings.push(ring);
      this.targetMats.push(ringMat);
    }

    // Create persistent crate meshes
    for (const [br, bc] of st.boxes) {
      this.createBoxVisual(br, bc);
    }

    const [px, pz] = this.gridToWorld(st.player[0], st.player[1]);
    this.playerFrom.set(px, 0, pz);
    this.playerTo.set(px, 0, pz);
    this.playerGroup.position.set(px, 0, pz);
  }

  private createBoxVisual(r: number, c: number): BoxVisual {
    const group = new THREE.Group();
    const bodyMat = new THREE.MeshStandardMaterial({
      color: this.sharedBoxWood.clone(),
      roughness: 0.55,
      metalness: 0.08,
    });
    const trimMat = new THREE.MeshStandardMaterial({
      color: this.sharedBraceWood.clone(),
      roughness: 0.65,
      metalness: 0.12,
    });

    const cube = new THREE.Mesh(this.boxGeom!, bodyMat);
    cube.castShadow = true;
    cube.receiveShadow = true;
    group.add(cube);

    const topTrim = new THREE.Mesh(this.crateBraceGeom!, trimMat);
    topTrim.position.y = 0.28;
    group.add(topTrim);

    const botTrim = new THREE.Mesh(this.crateBraceGeom!, trimMat);
    botTrim.position.y = -0.28;
    group.add(botTrim);

    const [wx, wz] = this.gridToWorld(r, c);
    group.position.set(wx, 0.4, wz);
    this.root.add(group);

    const bv: BoxVisual = {
      group,
      bodyMat,
      trimMat,
      fromX: wx,
      fromZ: wz,
      toX: wx,
      toZ: wz,
      row: r,
      col: c,
    };
    this.boxVisuals.push(bv);
    return bv;
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as SokobanState;
    const meta = (snapshot.meta ?? {}) as SokobanMeta;
    const hint = (snapshot.anim_hint ?? {}) as SokobanHint;

    this.isSolved = Boolean(meta.solved);
    this.isDeadlock = Boolean(meta.deadlock);

    const nextSig = buildSokobanBoardSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature ||
      st.boxes.length !== this.boxVisuals.length ||
      hint.type === "reset";
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const [pxTo, pzTo] = this.gridToWorld(st.player[0], st.player[1]);
    if (hint.type === "step" && hint.player_from && animateMs > 0) {
      const [pxFrom, pzFrom] = this.gridToWorld(hint.player_from[0], hint.player_from[1]);
      this.playerFrom.set(pxFrom, 0, pzFrom);
    } else if (boardRebuilt || animateMs <= 0) {
      this.playerFrom.set(pxTo, 0, pzTo);
    } else {
      this.playerFrom.copy(this.playerGroup.position);
    }
    this.playerTo.set(pxTo, 0, pzTo);

    this.isBlockedBump = Boolean(hint.blocked);
    this.bumpOffset.set(0, 0, 0);
    const yaw = dirToYaw(hint.direction);
    if (yaw !== null) {
      this.playerTargetYaw = yaw;
      if (this.isBlockedBump) {
        this.bumpOffset.set(Math.sin(yaw) * 0.22, 0, Math.cos(yaw) * 0.22);
      }
    }

    // Match boxes cleanly using anim_hint if available, otherwise nearest pairing
    const nextBoxes = st.boxes;
    const unmatchedNext = new Set(nextBoxes.map((_, idx) => idx));
    const unmatchedVis = new Set(this.boxVisuals.map((_, idx) => idx));

    if (hint.type === "step" && hint.pushed && hint.box_from && hint.box_to) {
      const [bfR, bfC] = hint.box_from;
      const [btR, btC] = hint.box_to;
      const visIdx = this.boxVisuals.findIndex((b) => b.row === bfR && b.col === bfC);
      const nxtIdx = nextBoxes.findIndex(([r, c]) => r === btR && c === btC);
      if (visIdx >= 0 && nxtIdx >= 0) {
        const bv = this.boxVisuals[visIdx];
        const [fx, fz] = this.gridToWorld(bfR, bfC);
        const [tx, tz] = this.gridToWorld(btR, btC);
        bv.fromX = fx;
        bv.fromZ = fz;
        bv.toX = tx;
        bv.toZ = tz;
        bv.row = btR;
        bv.col = btC;
        unmatchedVis.delete(visIdx);
        unmatchedNext.delete(nxtIdx);
      }
    }

    // Exact stationary matches first
    for (const vi of Array.from(unmatchedVis)) {
      const bv = this.boxVisuals[vi];
      for (const ni of Array.from(unmatchedNext)) {
        const [nr, nc] = nextBoxes[ni];
        if (bv.row === nr && bv.col === nc) {
          const [wx, wz] = this.gridToWorld(nr, nc);
          bv.fromX = bv.group.position.x;
          bv.fromZ = bv.group.position.z;
          bv.toX = wx;
          bv.toZ = wz;
          unmatchedVis.delete(vi);
          unmatchedNext.delete(ni);
          break;
        }
      }
    }

    // Remaining moved boxes
    const remVis = Array.from(unmatchedVis);
    const remNxt = Array.from(unmatchedNext);
    remVis.forEach((vi, k) => {
      const ni = remNxt[k];
      if (ni === undefined) {
        return;
      }
      const bv = this.boxVisuals[vi];
      const [nr, nc] = nextBoxes[ni];
      const [wx, wz] = this.gridToWorld(nr, nc);
      bv.fromX = bv.group.position.x;
      bv.fromZ = bv.group.position.z;
      bv.toX = wx;
      bv.toZ = wz;
      bv.row = nr;
      bv.col = nc;
    });

    this.animElapsed = 0;
    this.animDuration = Math.max(0, animateMs / 1000);
    if (this.animDuration === 0) {
      this.syncTransforms(1);
    }
  }

  private syncTransforms(t: number): void {
    const eased = easeOutCubic(t);
    if (this.isBlockedBump && t < 1) {
      const bump = Math.sin(t * Math.PI);
      this.playerGroup.position.set(
        this.playerTo.x + this.bumpOffset.x * bump,
        0,
        this.playerTo.z + this.bumpOffset.z * bump,
      );
    } else {
      this.playerGroup.position.set(
        lerp(this.playerFrom.x, this.playerTo.x, eased),
        0,
        lerp(this.playerFrom.z, this.playerTo.z, eased),
      );
    }

    for (const bv of this.boxVisuals) {
      bv.group.position.x = lerp(bv.fromX, bv.toX, eased);
      bv.group.position.z = lerp(bv.fromZ, bv.toZ, eased);
      const onGoal = this.targetSet.has(keyRC(bv.row, bv.col));
      if (onGoal) {
        bv.bodyMat.color.copy(this.sharedBoxGoal);
        bv.bodyMat.emissive.setHex(0x10b981);
        bv.bodyMat.emissiveIntensity = this.isSolved ? 0.55 : 0.35;
        bv.trimMat.color.copy(this.sharedBraceGoal);
        bv.trimMat.emissive.setHex(0xf59e0b);
        bv.trimMat.emissiveIntensity = 0.25;
      } else {
        bv.bodyMat.color.copy(this.sharedBoxWood);
        bv.bodyMat.emissive.setHex(0x000000);
        bv.bodyMat.emissiveIntensity = 0;
        bv.trimMat.color.copy(this.sharedBraceWood);
        bv.trimMat.emissive.setHex(0x000000);
        bv.trimMat.emissiveIntensity = 0;
      }
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      const t = this.animElapsed / this.animDuration;
      this.syncTransforms(t);
    } else if (this.animDuration > 0) {
      this.syncTransforms(1);
      this.animDuration = 0;
    }

    // Smooth shortest-arc facing yaw
    let diff = this.playerTargetYaw - this.playerYaw;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    this.playerYaw += diff * Math.min(1, dt * 14);
    this.playerGroup.rotation.y = this.playerYaw;

    // Gentle celebratory bounce when solved, or target pulse
    if (this.isSolved) {
      this.playerGroup.position.y = Math.abs(Math.sin(this.clockSec * 5.0)) * 0.16;
    } else {
      this.playerGroup.position.y = 0;
    }

    const pulse = 0.65 + 0.35 * Math.sin(this.clockSec * 3.2);
    for (let i = 0; i < this.targetMats.length; i++) {
      this.targetMats[i].emissiveIntensity = this.isDeadlock ? 0.2 : pulse;
      this.targetMats[i].emissive.setHex(this.isDeadlock ? 0xef4444 : 0x34d399);
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.boxGeom?.dispose();
    this.crateBraceGeom?.dispose();
    this.boxGeom = null;
    this.crateBraceGeom = null;
    this.boxVisuals = [];
    this.targetRings = [];
    this.targetMats = [];
  }
}

registerScene("sokoban", () => new SokobanSceneRenderer());
