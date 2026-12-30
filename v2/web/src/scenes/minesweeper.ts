import * as THREE from "three";
import {
  clamp,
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

interface MinesweeperState {
  rows: number;
  cols: number;
  mine_count: number;
  visible: (number | null)[][];
  flags: [number, number][];
  hit_mine: [number, number] | null;
  mines?: [number, number][];
}

interface MinesweeperMeta {
  revealed_count?: number;
  safe_total?: number;
  flags_count?: number;
  total_steps?: number;
  solved?: boolean;
  failed?: boolean;
}

interface MinesweeperRevealCell {
  r: number;
  c: number;
  value: number;
}

interface MinesweeperHint {
  type?: string;
  cells?: MinesweeperRevealCell[] | [number, number][];
  hit_mine?: [number, number];
  revealed?: MinesweeperRevealCell[];
}

interface MineCellVisual {
  r: number;
  c: number;
  revealed: boolean;
  flagged: boolean;
  hasMine: boolean;
  isHitMine: boolean;
  coverMesh: THREE.Mesh;
  coverMat: THREE.MeshStandardMaterial;
  digitMesh: THREE.Mesh;
  flagGroup: THREE.Group;
  mineGroup: THREE.Group;
  revealDelayNorm: number;
  animType: "none" | "reveal" | "flag_in" | "flag_out";
  baseCoverColor: number;
}

const CLUE_COLORS: Record<number, string> = {
  1: "#1d4ed8", // Blue
  2: "#15803d", // Green
  3: "#dc2626", // Red
  4: "#1e3a8a", // Navy
  5: "#7f1d1d", // Maroon
  6: "#0f766e", // Teal
  7: "#111827", // Dark
  8: "#4b5563", // Gray
};

const COVER_Y_UP = 0.14;
const COVER_Y_DOWN = -0.06;

const SPIKE_DIRS: [number, number, number][] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
  [1, 1, 1],
  [-1, 1, 1],
  [1, -1, 1],
  [-1, -1, 1],
  [1, 1, -1],
  [-1, 1, -1],
  [1, -1, -1],
  [-1, -1, -1],
];

export function buildMinesweeperBoardSignature(st: MinesweeperState): string {
  return `${st.rows || 8}x${st.cols || 8}|m:${st.mine_count ?? 0}`;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class MinesweeperSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private dynamicGroup = new THREE.Group();
  private cells: MineCellVisual[][] = [];
  private blastRing: THREE.Mesh | null = null;
  private blastMat: THREE.MeshStandardMaterial | null = null;

  private rows = 0;
  private cols = 0;
  private boardSignature = "";
  private solved = false;
  private failed = false;
  private hitMinePos: [number, number] | null = null;

  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private coverGeom: THREE.BufferGeometry | null = null;
  private digitPlaneGeom: THREE.BufferGeometry | null = null;
  private poleGeom: THREE.BufferGeometry | null = null;
  private flagBaseGeom: THREE.BufferGeometry | null = null;
  private pennantGeom: THREE.BufferGeometry | null = null;
  private mineSphereGeom: THREE.BufferGeometry | null = null;
  private mineSpikeGeom: THREE.BufferGeometry | null = null;

  private poleMat: THREE.MeshStandardMaterial | null = null;
  private pennantMat: THREE.MeshStandardMaterial | null = null;
  private mineBodyMat: THREE.MeshStandardMaterial | null = null;
  private mineHitMat: THREE.MeshStandardMaterial | null = null;
  private clueMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as MinesweeperState;
    const span = Math.max(8, st.rows || 8, st.cols || 8);
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [span * 0.9, span * 1.4, span * 1.0],
      shadowExtent: span * 0.78,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.dynamicGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as MinesweeperState;
    const span = Math.max(6, st.rows || 8, st.cols || 8);
    return {
      position: [0, span * 1.18, span * 0.94],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private initSharedAssets(): void {
    this.coverGeom = createRoundedBoxGeometry(0.88, 0.24, 0.88, 0.05, 2);
    this.coverGeom.userData.shared = true;

    this.digitPlaneGeom = new THREE.PlaneGeometry(0.76, 0.76);
    this.digitPlaneGeom.userData.shared = true;

    this.poleGeom = new THREE.CylinderGeometry(0.025, 0.03, 0.46, 10);
    this.poleGeom.userData.shared = true;

    this.flagBaseGeom = new THREE.CylinderGeometry(0.11, 0.14, 0.04, 14);
    this.flagBaseGeom.userData.shared = true;

    const flagShape = new THREE.Shape();
    flagShape.moveTo(0, 0.12);
    flagShape.lineTo(0.28, 0.02);
    flagShape.lineTo(0, -0.09);
    flagShape.closePath();
    this.pennantGeom = new THREE.ExtrudeGeometry(flagShape, {
      depth: 0.024,
      bevelEnabled: false,
    });
    this.pennantGeom.translate(0, 0, -0.012);
    this.pennantGeom.userData.shared = true;

    this.mineSphereGeom = new THREE.SphereGeometry(0.23, 18, 14);
    this.mineSphereGeom.userData.shared = true;

    this.mineSpikeGeom = new THREE.ConeGeometry(0.045, 0.16, 8);
    this.mineSpikeGeom.userData.shared = true;

    this.poleMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      metalness: 0.75,
      roughness: 0.25,
    });
    this.poleMat.userData.shared = true;

    this.pennantMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0x991b1b,
      emissiveIntensity: 0.35,
      roughness: 0.35,
    });
    this.pennantMat.userData.shared = true;

    this.mineBodyMat = new THREE.MeshStandardMaterial({
      color: 0x111827,
      metalness: 0.82,
      roughness: 0.18,
    });
    this.mineBodyMat.userData.shared = true;

    this.mineHitMat = new THREE.MeshStandardMaterial({
      color: 0x7f1d1d,
      emissive: 0xef4444,
      emissiveIntensity: 0.95,
      metalness: 0.55,
      roughness: 0.22,
    });
    this.mineHitMat.userData.shared = true;

    for (let v = 1; v <= 8; v++) {
      const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
        ctx.fillStyle = CLUE_COLORS[v] ?? "#111827";
        ctx.font = "800 88px ui-sans-serif, system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(v), w / 2, h / 2 + 4);
      });
      const mat = new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        roughness: 0.4,
        depthWrite: false,
      });
      mat.userData.shared = true;
      this.clueMaterials.set(`clue:${v}`, mat);
    }
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private createMineMeshGroup(isHit: boolean): THREE.Group {
    const group = new THREE.Group();
    const mat = isHit ? this.mineHitMat! : this.mineBodyMat!;
    const core = new THREE.Mesh(this.mineSphereGeom!, mat);
    core.castShadow = true;
    group.add(core);

    const up = new THREE.Vector3(0, 1, 0);
    const dir = new THREE.Vector3();
    for (const [dx, dy, dz] of SPIKE_DIRS) {
      dir.set(dx, dy, dz).normalize();
      const spike = new THREE.Mesh(this.mineSpikeGeom!, mat);
      spike.position.copy(dir).multiplyScalar(0.24);
      spike.quaternion.setFromUnitVectors(up, dir);
      group.add(spike);
    }
    return group;
  }

  private setMineMaterial(group: THREE.Group, isHit: boolean): void {
    const mat = isHit ? this.mineHitMat! : this.mineBodyMat!;
    for (const child of group.children) {
      if (child instanceof THREE.Mesh) {
        child.material = mat;
      }
    }
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.dynamicGroup);
    this.dynamicGroup.clear();
    this.cells = [];
    this.blastRing = null;
    this.blastMat = null;

    const st = snapshot.state as unknown as MinesweeperState;
    this.rows = Math.max(1, st.rows || 8);
    this.cols = Math.max(1, st.cols || 8);
    this.boardSignature = buildMinesweeperBoardSignature(st);

    // Slate plinth
    const plinthGeom = createRoundedBoxGeometry(
      this.cols + 0.72,
      0.38,
      this.rows + 0.72,
      0.16,
      2,
    );
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.82,
      metalness: 0.14,
    });
    const plinth = new THREE.Mesh(plinthGeom, plinthMat);
    plinth.position.y = -0.22;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    // Light cool-stone recessed clue bed tiles so 1..8 classic colors have razor contrast
    const floorGeom = createRoundedBoxGeometry(0.92, 0.08, 0.92, 0.03, 1);
    const floorMatA = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.72 });
    const floorMatB = new THREE.MeshStandardMaterial({ color: 0xd2dce8, roughness: 0.72 });

    for (let r = 0; r < this.rows; r++) {
      const rowCells: MineCellVisual[] = [];
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.gridToWorld(r, c);
        const parity = (r + c) % 2 === 0;

        const floorTile = new THREE.Mesh(floorGeom, parity ? floorMatA : floorMatB);
        floorTile.position.set(wx, -0.02, wz);
        floorTile.receiveShadow = true;
        this.staticGroup.add(floorTile);

        const digitMesh = new THREE.Mesh(
          this.digitPlaneGeom!,
          this.clueMaterials.get("clue:1")!,
        );
        digitMesh.rotation.x = -Math.PI / 2;
        digitMesh.position.set(wx, 0.026, wz);
        digitMesh.visible = false;
        this.dynamicGroup.add(digitMesh);

        const baseCoverColor = parity ? 0x2f7d4f : 0x276b43;
        const coverMat = new THREE.MeshStandardMaterial({
          color: baseCoverColor,
          roughness: 0.56,
          metalness: 0.06,
        });
        const coverMesh = new THREE.Mesh(this.coverGeom!, coverMat);
        coverMesh.position.set(wx, COVER_Y_UP, wz);
        coverMesh.castShadow = true;
        coverMesh.receiveShadow = true;
        this.dynamicGroup.add(coverMesh);

        const flagGroup = new THREE.Group();
        flagGroup.position.set(wx, COVER_Y_UP + 0.12, wz);
        const baseMesh = new THREE.Mesh(this.flagBaseGeom!, this.poleMat!);
        baseMesh.position.y = 0.02;
        flagGroup.add(baseMesh);
        const poleMesh = new THREE.Mesh(this.poleGeom!, this.poleMat!);
        poleMesh.position.y = 0.24;
        poleMesh.castShadow = true;
        flagGroup.add(poleMesh);
        const pennant = new THREE.Mesh(this.pennantGeom!, this.pennantMat!);
        pennant.position.set(0.01, 0.35, 0);
        pennant.castShadow = true;
        flagGroup.add(pennant);
        flagGroup.visible = false;
        this.dynamicGroup.add(flagGroup);

        const mineGroup = this.createMineMeshGroup(false);
        mineGroup.position.set(wx, 0.22, wz);
        mineGroup.visible = false;
        this.dynamicGroup.add(mineGroup);

        rowCells.push({
          r,
          c,
          revealed: false,
          flagged: false,
          hasMine: false,
          isHitMine: false,
          coverMesh,
          coverMat,
          digitMesh,
          flagGroup,
          mineGroup,
          revealDelayNorm: 0,
          animType: "none",
          baseCoverColor,
        });
      }
      this.cells.push(rowCells);
    }

    // Explosion shockwave ring (reused on hit_mine)
    this.blastMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xf97316,
      emissiveIntensity: 1.1,
      transparent: true,
      opacity: 0.85,
      roughness: 0.2,
    });
    this.blastRing = new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.045, 10, 32), this.blastMat);
    this.blastRing.rotation.x = Math.PI / 2;
    this.blastRing.visible = false;
    this.dynamicGroup.add(this.blastRing);
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as MinesweeperState;
    const meta = (snapshot.meta ?? {}) as MinesweeperMeta;
    const hint = (snapshot.anim_hint ?? {}) as MinesweeperHint;

    this.solved = Boolean(meta.solved);
    this.failed = Boolean(meta.failed || st.hit_mine !== null);
    this.hitMinePos = st.hit_mine ?? null;

    const nextSig = buildMinesweeperBoardSignature(st);
    const boardRebuilt = nextSig !== this.boardSignature || this.cells.length !== st.rows;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const visible = st.visible ?? [];
    const flagSet = new Set((st.flags ?? []).map(([r, c]) => keyRC(r, c)));
    const secretMineSet = new Set<string>();
    if (Array.isArray(st.mines)) {
      for (const [mr, mc] of st.mines) {
        secretMineSet.add(keyRC(mr, mc));
      }
    }
    if (st.hit_mine) {
      secretMineSet.add(keyRC(st.hit_mine[0], st.hit_mine[1]));
    }

    // Detect cross-level reset on same board dimensions (e.g. 8x8 -> 8x8)
    let isCrossLevelReset = boardRebuilt || animateMs <= 0;
    if (!isCrossLevelReset) {
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const val = visible[r]?.[c] ?? null;
          if (this.cells[r][c].revealed && val === null) {
            isCrossLevelReset = true;
            break;
          }
        }
        if (isCrossLevelReset) break;
      }
    }

    // Extract BFS wave ordering from anim_hint
    const waveOrder = new Map<string, number>();
    if (hint.type === "reveal" && Array.isArray(hint.cells)) {
      const cellsList = hint.cells as MinesweeperRevealCell[];
      const n = Math.max(1, cellsList.length);
      cellsList.forEach((item, idx) => {
        if (typeof item === "object" && item !== null && "r" in item && "c" in item) {
          waveOrder.set(keyRC(item.r, item.c), idx / n);
        }
      });
    } else if (hint.type === "explode" && Array.isArray(hint.revealed)) {
      const n = Math.max(1, hint.revealed.length);
      hint.revealed.forEach((item, idx) => {
        waveOrder.set(keyRC(item.r, item.c), idx / n);
      });
    }

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        const k = keyRC(r, c);
        const val = visible[r]?.[c] ?? null;
        const nowRevealed = val !== null;
        const nowFlagged = !nowRevealed && flagSet.has(k);
        const nowMine = secretMineSet.has(k);
        const nowHit =
          st.hit_mine !== null && st.hit_mine[0] === r && st.hit_mine[1] === c;

        const wasRevealed = cell.revealed;
        const wasFlagged = cell.flagged;

        cell.revealed = nowRevealed;
        cell.flagged = nowFlagged;
        cell.hasMine = nowMine;
        cell.isHitMine = nowHit;

        if (nowRevealed && val >= 1 && val <= 8) {
          cell.digitMesh.material = this.clueMaterials.get(`clue:${val}`)!;
          cell.digitMesh.visible = true;
        } else {
          cell.digitMesh.visible = false;
        }

        // Mine rendering (strictly when mines[] present or hit_mine triggered)
        if (nowMine) {
          this.setMineMaterial(cell.mineGroup, nowHit);
          cell.mineGroup.visible = true;
          cell.mineGroup.position.y = nowHit ? 0.25 : 0.34;
        } else {
          cell.mineGroup.visible = false;
        }

        // Cover & transparency when secret mines are shown on unrevealed cells
        if (nowHit) {
          cell.coverMesh.visible = false;
        } else if (nowMine && !nowRevealed) {
          cell.coverMesh.visible = true;
          cell.coverMat.transparent = true;
          cell.coverMat.opacity = 0.36;
          cell.coverMat.color.setHex(0x475569);
          cell.coverMat.emissive.setHex(0xef4444);
          cell.coverMat.emissiveIntensity = 0.18;
        } else {
          cell.coverMat.transparent = false;
          cell.coverMat.opacity = 1.0;
          cell.coverMat.color.setHex(
            this.solved && !nowRevealed ? 0x10b981 : cell.baseCoverColor,
          );
          cell.coverMat.emissive.setHex(0x000000);
          cell.coverMat.emissiveIntensity = 0;
        }

        if (!isCrossLevelReset && !wasRevealed && nowRevealed) {
          cell.animType = "reveal";
          cell.revealDelayNorm = (waveOrder.get(k) ?? 0) * 0.55;
        } else if (!isCrossLevelReset && !wasFlagged && nowFlagged) {
          cell.animType = "flag_in";
          cell.revealDelayNorm = 0;
        } else if (!isCrossLevelReset && wasFlagged && !nowFlagged) {
          cell.animType = "flag_out";
          cell.revealDelayNorm = 0;
        } else {
          cell.animType = "none";
          cell.revealDelayNorm = 0;
        }
      }
    }

    if (this.blastRing && st.hit_mine) {
      const [hx, hz] = this.gridToWorld(st.hit_mine[0], st.hit_mine[1]);
      this.blastRing.position.set(hx, 0.08, hz);
      this.blastRing.visible = true;
    } else if (this.blastRing) {
      this.blastRing.visible = false;
    }

    this.animElapsed = 0;
    this.animDuration = !isCrossLevelReset && animateMs > 0 ? Math.max(0.08, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private syncAnimation(t: number): void {
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        if (cell.isHitMine) {
          cell.coverMesh.visible = false;
          cell.flagGroup.visible = false;
          continue;
        }

        if (cell.animType === "reveal") {
          const localT = clamp((t - cell.revealDelayNorm) / (1 - cell.revealDelayNorm + 1e-4), 0, 1);
          const eased = easeOutCubic(localT);
          if (localT >= 1) {
            cell.coverMesh.visible = false;
            cell.coverMesh.scale.set(1, 1, 1);
            cell.coverMesh.position.y = COVER_Y_DOWN;
            cell.animType = "none";
          } else {
            cell.coverMesh.visible = true;
            cell.coverMesh.position.y = lerp(COVER_Y_UP, COVER_Y_DOWN, eased);
            const sy = lerp(1.0, 0.1, eased);
            const sxz = lerp(1.0, 0.72, eased);
            cell.coverMesh.scale.set(sxz, sy, sxz);
          }
        } else {
          cell.coverMesh.visible = !cell.revealed;
          cell.coverMesh.position.y = COVER_Y_UP;
          cell.coverMesh.scale.set(1, 1, 1);
        }

        if (cell.animType === "flag_in") {
          const eased = easeOutCubic(t);
          cell.flagGroup.visible = true;
          const s = lerp(0.1, 1.0, eased);
          cell.flagGroup.scale.set(s, s, s);
          if (t >= 1) cell.animType = "none";
        } else if (cell.animType === "flag_out") {
          if (t >= 1) {
            cell.flagGroup.visible = false;
            cell.flagGroup.scale.set(1, 1, 1);
            cell.animType = "none";
          } else {
            const s = lerp(1.0, 0.05, easeOutCubic(t));
            cell.flagGroup.visible = true;
            cell.flagGroup.scale.set(s, s, s);
          }
        } else {
          cell.flagGroup.visible = cell.flagged;
          cell.flagGroup.scale.set(1, 1, 1);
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

    if (this.failed && this.hitMinePos && this.blastRing && this.blastMat) {
      const pulse = (this.clockSec * 1.6) % 1;
      const scale = 0.65 + pulse * 1.45;
      this.blastRing.visible = true;
      this.blastRing.scale.set(scale, scale, 1);
      this.blastMat.opacity = (1 - pulse) * 0.9;
      if (this.mineHitMat) {
        this.mineHitMat.emissiveIntensity = 0.65 + 0.55 * Math.sin(this.clockSec * 7.0);
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.coverGeom?.dispose();
    this.digitPlaneGeom?.dispose();
    this.poleGeom?.dispose();
    this.flagBaseGeom?.dispose();
    this.pennantGeom?.dispose();
    this.mineSphereGeom?.dispose();
    this.mineSpikeGeom?.dispose();
    this.poleMat?.dispose();
    this.pennantMat?.dispose();
    this.mineBodyMat?.dispose();
    this.mineHitMat?.dispose();
    this.coverGeom = null;
    this.digitPlaneGeom = null;
    this.poleGeom = null;
    this.flagBaseGeom = null;
    this.pennantGeom = null;
    this.mineSphereGeom = null;
    this.mineSpikeGeom = null;
    this.poleMat = null;
    this.pennantMat = null;
    this.mineBodyMat = null;
    this.mineHitMat = null;
    this.blastRing = null;
    this.blastMat = null;
    disposeSharedMaterialMap(this.clueMaterials);
    this.cells = [];
  }
}

registerScene("minesweeper", () => new MinesweeperSceneRenderer());
