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

export type PatternCellState = "clear" | "fill" | "empty";

export interface PatternState {
  rows: number;
  cols: number;
  row_clues: number[][];
  col_clues: number[][];
  grid: PatternCellState[][];
  row_satisfied: boolean[];
  col_satisfied: boolean[];
}

interface PatternMeta {
  filled_count?: number;
  empty_count?: number;
  clear_count?: number;
  target_filled_count?: number;
  satisfied_rows?: number;
  satisfied_cols?: number;
  total_steps?: number;
  solved?: boolean;
}

interface PatternCellDelta {
  r: number;
  c: number;
  state: PatternCellState;
  prev_state?: PatternCellState;
}

interface PatternHint {
  type?: string;
  cells?: PatternCellDelta[];
}

interface PatternCellVisual {
  r: number;
  c: number;
  state: PatternCellState;
  voxelMesh: THREE.Mesh;
  voxelMat: THREE.MeshStandardMaterial;
  emptyGroup: THREE.Group;
  animKind: "none" | "fill_pop" | "empty_pop" | "fill_shrink";
}

interface ClueStripVisual {
  index: number;
  clue: number[];
  tabletMesh: THREE.Mesh;
  textMesh: THREE.Mesh;
  satisfied: boolean;
}

const BOARD_TOP_Y = 0.06;
const VOXEL_H = 0.24;
const VOXEL_BASE_Y = BOARD_TOP_Y + VOXEL_H * 0.5;
const TABLET_H = 0.1;

function normalizeClue(clue: number[] | undefined): number[] {
  if (!Array.isArray(clue) || clue.length === 0) return [0];
  return clue;
}

export function buildPatternSignature(st: PatternState): string {
  const rClues = (st.row_clues ?? [])
    .map((c) => normalizeClue(c).join(","))
    .join(";");
  const cClues = (st.col_clues ?? [])
    .map((c) => normalizeClue(c).join(","))
    .join(";");
  return `${st.rows || 5}x${st.cols || 5}|r:${rClues}|c:${cClues}`;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class PatternSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private cluesGroup = new THREE.Group();
  private cellsGroup = new THREE.Group();

  private cells: PatternCellVisual[][] = [];
  private rowClueVisuals: ClueStripVisual[] = [];
  private colClueVisuals: ClueStripVisual[] = [];

  private rows = 5;
  private cols = 5;
  private maxRowClueLen = 1;
  private maxColClueLen = 1;
  private rowClueW = 1.8;
  private colClueH = 1.8;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private padGeom: THREE.BufferGeometry | null = null;
  private voxelGeom: THREE.BufferGeometry | null = null;
  private crossBarGeom: THREE.BufferGeometry | null = null;
  private cluePlaneGeom: THREE.BufferGeometry | null = null;

  private padMatA: THREE.MeshStandardMaterial | null = null;
  private padMatB: THREE.MeshStandardMaterial | null = null;
  private emptyMat: THREE.MeshStandardMaterial | null = null;
  private minorLineMat: THREE.MeshStandardMaterial | null = null;
  private majorLineMat: THREE.MeshStandardMaterial | null = null;
  private clueTabletNormMat: THREE.MeshStandardMaterial | null = null;
  private clueTabletSatMat: THREE.MeshStandardMaterial | null = null;
  private clueMaterials = new Map<string, THREE.MeshStandardMaterial>();

  private readonly shimmerColorA = new THREE.Color(0x0f766e);
  private readonly shimmerColorB = new THREE.Color(0x047857);
  private readonly shimmerEmissiveA = new THREE.Color(0x10b981);
  private readonly shimmerEmissiveB = new THREE.Color(0xfbbf24);
  private readonly tmpColor = new THREE.Color();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as PatternState;
    const span = this.computeVisualSpan(st);
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [span * 0.85, span * 1.38, span * 0.95],
      shadowExtent: span * 0.78,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.cluesGroup);
    this.root.add(this.cellsGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  private computeVisualSpan(st: PatternState): number {
    const rows = Math.max(1, st.rows || 5);
    const cols = Math.max(1, st.cols || 5);
    const maxR = Math.max(
      1,
      ...(st.row_clues ?? []).map((c) => normalizeClue(c).length),
    );
    const maxC = Math.max(
      1,
      ...(st.col_clues ?? []).map((c) => normalizeClue(c).length),
    );
    const rW = Math.max(1.8, Math.min(4.6, maxR * 0.58 + 0.45));
    const cH = Math.max(1.8, Math.min(4.6, maxC * 0.58 + 0.45));
    return Math.max(7, rows + cH + 1.2, cols + rW + 1.2);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as PatternState;
    const span = this.computeVisualSpan(st);
    return {
      position: [0, span * 1.12 + 0.75, span * 0.72 + 0.55],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.padGeom = createRoundedBoxGeometry(0.92, 0.04, 0.92, 0.03, 1);
    this.padGeom.userData.shared = true;

    this.voxelGeom = createRoundedBoxGeometry(0.84, VOXEL_H, 0.84, 0.06, 2);
    this.voxelGeom.userData.shared = true;

    this.crossBarGeom = new THREE.BoxGeometry(0.52, 0.024, 0.085);
    this.crossBarGeom.userData.shared = true;

    this.cluePlaneGeom = new THREE.PlaneGeometry(1, 1);
    this.cluePlaneGeom.userData.shared = true;

    this.padMatA = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.55,
      metalness: 0.04,
    });
    this.padMatA.userData.shared = true;

    this.padMatB = new THREE.MeshStandardMaterial({
      color: 0xd5dfec,
      roughness: 0.58,
      metalness: 0.04,
    });
    this.padMatB.userData.shared = true;

    this.emptyMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.48,
      metalness: 0.1,
    });
    this.emptyMat.userData.shared = true;

    this.minorLineMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.55,
      metalness: 0.15,
    });
    this.minorLineMat.userData.shared = true;

    this.majorLineMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.34,
      metalness: 0.48,
    });
    this.majorLineMat.userData.shared = true;

    this.clueTabletNormMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.46,
      metalness: 0.18,
    });
    this.clueTabletNormMat.userData.shared = true;

    this.clueTabletSatMat = new THREE.MeshStandardMaterial({
      color: 0x064e3b,
      emissive: 0x10b981,
      emissiveIntensity: 0.38,
      roughness: 0.35,
      metalness: 0.2,
    });
    this.clueTabletSatMat.userData.shared = true;
  }

  private getRowClueMaterial(
    clue: number[],
    satisfied: boolean,
  ): THREE.MeshStandardMaterial {
    const norm = normalizeClue(clue);
    const key = `r:${norm.join(",")}:len${this.maxRowClueLen}:${satisfied ? "sat" : "norm"}`;
    const existing = this.clueMaterials.get(key);
    if (existing) return existing;

    const texW = Math.max(128, this.maxRowClueLen * 54 + 28);
    const texH = 80;
    const label = norm.join(" ");
    const fg = satisfied ? "#6ee7b7" : "#e2e8f0";

    const tex = createHiDpiCanvasTexture(texW, texH, (ctx, w, h) => {
      ctx.fillStyle = fg;
      const fontPx = norm.length >= 6 ? 34 : norm.length >= 4 ? 40 : 46;
      ctx.font = `700 ${fontPx}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(label, w - 14, h / 2 + 2, w - 24);
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.32,
      depthWrite: false,
      emissive: satisfied ? 0x10b981 : 0x000000,
      emissiveMap: satisfied ? tex : null,
      emissiveIntensity: satisfied ? 0.45 : 0,
    });
    mat.userData.shared = true;
    this.clueMaterials.set(key, mat);
    return mat;
  }

  private getColClueMaterial(
    clue: number[],
    satisfied: boolean,
  ): THREE.MeshStandardMaterial {
    const norm = normalizeClue(clue);
    const key = `c:${norm.join(",")}:len${this.maxColClueLen}:${satisfied ? "sat" : "norm"}`;
    const existing = this.clueMaterials.get(key);
    if (existing) return existing;

    const texW = 80;
    const texH = Math.max(128, this.maxColClueLen * 50 + 28);
    const fg = satisfied ? "#6ee7b7" : "#e2e8f0";

    const tex = createHiDpiCanvasTexture(texW, texH, (ctx, w, h) => {
      ctx.fillStyle = fg;
      const count = norm.length;
      const step = Math.min(44, (h - 24) / Math.max(1, this.maxColClueLen));
      const fontPx = count >= 6 ? 30 : count >= 4 ? 34 : 40;
      ctx.font = `700 ${fontPx}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < count; i++) {
        const y = h - 14 - step * (count - 1 - i) - step * 0.35;
        ctx.fillText(String(norm[i]), w / 2, y);
      }
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.32,
      depthWrite: false,
      emissive: satisfied ? 0x10b981 : 0x000000,
      emissiveMap: satisfied ? tex : null,
      emissiveIntensity: satisfied ? 0.45 : 0,
    });
    mat.userData.shared = true;
    this.clueMaterials.set(key, mat);
    return mat;
  }

  private gridOriginXZ(): [number, number] {
    const gridLeft = (this.rowClueW - this.cols) * 0.5;
    const gridTop = (this.colClueH - this.rows) * 0.5;
    return [gridLeft, gridTop];
  }

  private cellWorldXZ(r: number, c: number): [number, number] {
    const [gridLeft, gridTop] = this.gridOriginXZ();
    return [gridLeft + c + 0.5, gridTop + r + 0.5];
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.cluesGroup);
    this.cluesGroup.clear();
    disposeObject3D(this.cellsGroup);
    this.cellsGroup.clear();

    this.cells = [];
    this.rowClueVisuals = [];
    this.colClueVisuals = [];

    const st = snapshot.state as unknown as PatternState;
    this.rows = Math.max(1, st.rows || 5);
    this.cols = Math.max(1, st.cols || 5);
    const rowClues = st.row_clues ?? [];
    const colClues = st.col_clues ?? [];

    this.maxRowClueLen = Math.max(
      1,
      ...rowClues.map((c) => normalizeClue(c).length),
    );
    this.maxColClueLen = Math.max(
      1,
      ...colClues.map((c) => normalizeClue(c).length),
    );
    this.rowClueW = Math.max(1.8, Math.min(4.6, this.maxRowClueLen * 0.58 + 0.45));
    this.colClueH = Math.max(1.8, Math.min(4.6, this.maxColClueLen * 0.58 + 0.45));
    this.boardSignature = buildPatternSignature(st);

    const totalW = this.rowClueW + this.cols;
    const totalD = this.colClueH + this.rows;
    const [gridLeft, gridTop] = this.gridOriginXZ();
    const gridCenterX = gridLeft + this.cols * 0.5;
    const gridCenterZ = gridTop + this.rows * 0.5;

    // Dark architectural drafting frame
    const frameMesh = new THREE.Mesh(
      createRoundedBoxGeometry(totalW + 0.9, 0.34, totalD + 0.9, 0.16, 2),
      new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        roughness: 0.72,
        metalness: 0.2,
      }),
    );
    frameMesh.position.set(0, -0.14, 0);
    frameMesh.receiveShadow = true;
    this.staticGroup.add(frameMesh);

    // Recessed drafting bed under playfield
    const bedMesh = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.24, 0.1, this.rows + 0.24, 0.05, 1),
      new THREE.MeshStandardMaterial({
        color: 0xcbd5e1,
        roughness: 0.65,
        metalness: 0.05,
      }),
    );
    bedMesh.position.set(gridCenterX, 0.0, gridCenterZ);
    bedMesh.receiveShadow = true;
    this.staticGroup.add(bedMesh);

    // Corner emblem plaque in top-left clue intersection
    const cornerPlaque = new THREE.Mesh(
      createRoundedBoxGeometry(this.rowClueW - 0.16, TABLET_H, this.colClueH - 0.16, 0.06, 1),
      new THREE.MeshStandardMaterial({
        color: 0x162032,
        roughness: 0.55,
        metalness: 0.28,
      }),
    );
    cornerPlaque.position.set(-this.cols * 0.5, BOARD_TOP_Y - 0.01, -this.rows * 0.5);
    cornerPlaque.receiveShadow = true;
    this.staticGroup.add(cornerPlaque);

    // Grid lines: minor lines between cells + crisp 5x5 major divider bars + outer border
    const minorHGeom = new THREE.BoxGeometry(this.cols, 0.014, 0.02);
    const minorVGeom = new THREE.BoxGeometry(0.02, 0.014, this.rows);
    const majorHGeom = new THREE.BoxGeometry(this.cols + 0.08, 0.028, 0.06);
    const majorVGeom = new THREE.BoxGeometry(0.06, 0.028, this.rows + 0.08);

    for (let r = 0; r <= this.rows; r++) {
      const isMajor = r === 0 || r === this.rows || r % 5 === 0;
      const line = new THREE.Mesh(
        isMajor ? majorHGeom : minorHGeom,
        isMajor ? this.majorLineMat! : this.minorLineMat!,
      );
      line.position.set(gridCenterX, BOARD_TOP_Y + (isMajor ? 0.012 : 0.004), gridTop + r);
      this.staticGroup.add(line);
    }

    for (let c = 0; c <= this.cols; c++) {
      const isMajor = c === 0 || c === this.cols || c % 5 === 0;
      const line = new THREE.Mesh(
        isMajor ? majorVGeom : minorVGeom,
        isMajor ? this.majorLineMat! : this.minorLineMat!,
      );
      line.position.set(gridLeft + c, BOARD_TOP_Y + (isMajor ? 0.012 : 0.004), gridCenterZ);
      this.staticGroup.add(line);
    }

    // Left row-clue strips
    const rowTabletGeom = createRoundedBoxGeometry(
      this.rowClueW - 0.14,
      TABLET_H,
      0.86,
      0.04,
      1,
    );
    const rowCenterX = -this.cols * 0.5;
    for (let r = 0; r < this.rows; r++) {
      const clue = normalizeClue(rowClues[r]);
      const wz = gridTop + r + 0.5;
      const tabletMesh = new THREE.Mesh(rowTabletGeom, this.clueTabletNormMat!);
      tabletMesh.position.set(rowCenterX, BOARD_TOP_Y - 0.01, wz);
      tabletMesh.receiveShadow = true;
      tabletMesh.castShadow = true;
      this.cluesGroup.add(tabletMesh);

      const textMesh = new THREE.Mesh(
        this.cluePlaneGeom!,
        this.getRowClueMaterial(clue, false),
      );
      textMesh.rotation.x = -Math.PI / 2;
      textMesh.scale.set(this.rowClueW - 0.2, 0.78, 1);
      textMesh.position.set(rowCenterX, BOARD_TOP_Y + TABLET_H * 0.5 - 0.005, wz);
      this.cluesGroup.add(textMesh);

      this.rowClueVisuals.push({
        index: r,
        clue,
        tabletMesh,
        textMesh,
        satisfied: false,
      });
    }

    // Top col-clue strips
    const colTabletGeom = createRoundedBoxGeometry(
      0.86,
      TABLET_H,
      this.colClueH - 0.14,
      0.04,
      1,
    );
    const colCenterZ = -this.rows * 0.5;
    for (let c = 0; c < this.cols; c++) {
      const clue = normalizeClue(colClues[c]);
      const wx = gridLeft + c + 0.5;
      const tabletMesh = new THREE.Mesh(colTabletGeom, this.clueTabletNormMat!);
      tabletMesh.position.set(wx, BOARD_TOP_Y - 0.01, colCenterZ);
      tabletMesh.receiveShadow = true;
      tabletMesh.castShadow = true;
      this.cluesGroup.add(tabletMesh);

      const textMesh = new THREE.Mesh(
        this.cluePlaneGeom!,
        this.getColClueMaterial(clue, false),
      );
      textMesh.rotation.x = -Math.PI / 2;
      textMesh.scale.set(0.78, this.colClueH - 0.2, 1);
      textMesh.position.set(wx, BOARD_TOP_Y + TABLET_H * 0.5 - 0.005, colCenterZ);
      this.cluesGroup.add(textMesh);

      this.colClueVisuals.push({
        index: c,
        clue,
        tabletMesh,
        textMesh,
        satisfied: false,
      });
    }

    // Build cell pads, voxels, and etched X markers (up to 15x15 = 225 cells)
    for (let r = 0; r < this.rows; r++) {
      const rowCells: PatternCellVisual[] = [];
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.cellWorldXZ(r, c);
        const padMat = (r + c) % 2 === 0 ? this.padMatA! : this.padMatB!;
        const pad = new THREE.Mesh(this.padGeom!, padMat);
        pad.position.set(wx, BOARD_TOP_Y - 0.016, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);

        const voxelMat = new THREE.MeshStandardMaterial({
          color: 0x1e293b,
          emissive: 0x0f172a,
          emissiveIntensity: 0.08,
          roughness: 0.24,
          metalness: 0.16,
        });
        const voxelMesh = new THREE.Mesh(this.voxelGeom!, voxelMat);
        voxelMesh.position.set(wx, VOXEL_BASE_Y, wz);
        voxelMesh.castShadow = true;
        voxelMesh.receiveShadow = true;
        voxelMesh.visible = false;
        this.cellsGroup.add(voxelMesh);

        const emptyGroup = new THREE.Group();
        emptyGroup.position.set(wx, BOARD_TOP_Y + 0.012, wz);
        const barA = new THREE.Mesh(this.crossBarGeom!, this.emptyMat!);
        barA.rotation.y = Math.PI / 4;
        emptyGroup.add(barA);
        const barB = new THREE.Mesh(this.crossBarGeom!, this.emptyMat!);
        barB.rotation.y = -Math.PI / 4;
        emptyGroup.add(barB);
        emptyGroup.visible = false;
        this.cellsGroup.add(emptyGroup);

        rowCells.push({
          r,
          c,
          state: "clear",
          voxelMesh,
          voxelMat,
          emptyGroup,
          animKind: "none",
        });
      }
      this.cells.push(rowCells);
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as PatternState;
    const meta = (snapshot.meta ?? {}) as PatternMeta;
    const hint = (snapshot.anim_hint ?? {}) as PatternHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildPatternSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.cells.length !== (st.rows || 5);
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    // Update row and column clue satisfaction highlights
    const rowSat = st.row_satisfied ?? [];
    for (const rv of this.rowClueVisuals) {
      const sat = Boolean(rowSat[rv.index]);
      rv.satisfied = sat;
      rv.tabletMesh.material = sat ? this.clueTabletSatMat! : this.clueTabletNormMat!;
      rv.textMesh.material = this.getRowClueMaterial(rv.clue, sat);
    }

    const colSat = st.col_satisfied ?? [];
    for (const cv of this.colClueVisuals) {
      const sat = Boolean(colSat[cv.index]);
      cv.satisfied = sat;
      cv.tabletMesh.material = sat ? this.clueTabletSatMat! : this.clueTabletNormMat!;
      cv.textMesh.material = this.getColClueMaterial(cv.clue, sat);
    }

    const hintCells = new Map<string, PatternCellDelta>();
    if (!snapInstant && hint.type === "set_cells" && Array.isArray(hint.cells)) {
      for (const delta of hint.cells) {
        hintCells.set(keyRC(delta.r, delta.c), delta);
      }
    }

    const grid = st.grid ?? [];
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        const nextState = (grid[r]?.[c] ?? "clear") as PatternCellState;
        const delta = hintCells.get(keyRC(r, c));
        const prevState = delta?.prev_state ?? cell.state;
        const changed = nextState !== cell.state;

        cell.state = nextState;

        if (!snapInstant && (delta !== undefined || changed)) {
          if (nextState === "fill" && prevState !== "fill") {
            cell.animKind = "fill_pop";
          } else if (nextState === "empty" && prevState !== "empty") {
            cell.animKind = "empty_pop";
          } else if (nextState !== "fill" && prevState === "fill") {
            cell.animKind = "fill_shrink";
          } else {
            cell.animKind = "none";
          }
        } else {
          cell.animKind = "none";
        }

        // Apply or reset terminal solved material state cleanly (supports backward scrub)
        if (this.solved) {
          cell.voxelMat.color.setHex(0x0f766e);
          cell.voxelMat.emissive.setHex(0x10b981);
          cell.voxelMat.emissiveIntensity = 0.35;
        } else {
          cell.voxelMat.color.setHex(0x1e293b);
          cell.voxelMat.emissive.setHex(0x0f172a);
          cell.voxelMat.emissiveIntensity = 0.08;
        }

        cell.voxelMesh.visible = nextState === "fill" || cell.animKind === "fill_shrink";
        cell.emptyGroup.visible = nextState === "empty";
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
    const eased = easeOutCubic(t);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        if (cell.animKind === "fill_pop") {
          cell.voxelMesh.visible = true;
          const sxz = lerp(0.58, 1.0, eased);
          const sy = lerp(0.06, 1.0, eased);
          cell.voxelMesh.scale.set(sxz, sy, sxz);
          cell.voxelMesh.position.y = lerp(BOARD_TOP_Y + 0.02, VOXEL_BASE_Y, eased);
          if (t >= 1) cell.animKind = "none";
        } else if (cell.animKind === "empty_pop") {
          cell.emptyGroup.visible = true;
          const s = lerp(0.15, 1.0, eased);
          cell.emptyGroup.scale.set(s, 1, s);
          if (t >= 1) cell.animKind = "none";
        } else if (cell.animKind === "fill_shrink") {
          if (t >= 1) {
            cell.voxelMesh.visible = false;
            cell.voxelMesh.scale.set(1, 1, 1);
            cell.voxelMesh.position.y = VOXEL_BASE_Y;
            cell.animKind = "none";
          } else {
            cell.voxelMesh.visible = true;
            const s = lerp(1.0, 0.06, eased);
            cell.voxelMesh.scale.set(s, s, s);
            cell.voxelMesh.position.y = lerp(VOXEL_BASE_Y, BOARD_TOP_Y + 0.02, eased);
          }
        } else {
          cell.voxelMesh.visible = cell.state === "fill";
          cell.voxelMesh.scale.set(1, 1, 1);
          cell.voxelMesh.position.y = VOXEL_BASE_Y;
          cell.emptyGroup.visible = cell.state === "empty";
          cell.emptyGroup.scale.set(1, 1, 1);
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

    // Gentle golden-emerald relief shimmer when solved
    if (this.solved && this.animDuration === 0) {
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const cell = this.cells[r][c];
          if (cell.state !== "fill") continue;
          const wave = 0.5 + 0.5 * Math.sin(this.clockSec * 3.2 - (r + c) * 0.38);
          this.tmpColor.lerpColors(this.shimmerColorB, this.shimmerColorA, wave);
          cell.voxelMat.color.copy(this.tmpColor);
          this.tmpColor.lerpColors(this.shimmerEmissiveA, this.shimmerEmissiveB, wave * 0.55);
          cell.voxelMat.emissive.copy(this.tmpColor);
          cell.voxelMat.emissiveIntensity = 0.24 + 0.34 * wave;
          cell.voxelMesh.position.y = VOXEL_BASE_Y + 0.028 * wave;
        }
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.padGeom?.dispose();
    this.voxelGeom?.dispose();
    this.crossBarGeom?.dispose();
    this.cluePlaneGeom?.dispose();

    this.padMatA?.dispose();
    this.padMatB?.dispose();
    this.emptyMat?.dispose();
    this.minorLineMat?.dispose();
    this.majorLineMat?.dispose();
    this.clueTabletNormMat?.dispose();
    this.clueTabletSatMat?.dispose();

    this.padGeom = null;
    this.voxelGeom = null;
    this.crossBarGeom = null;
    this.cluePlaneGeom = null;

    this.padMatA = null;
    this.padMatB = null;
    this.emptyMat = null;
    this.minorLineMat = null;
    this.majorLineMat = null;
    this.clueTabletNormMat = null;
    this.clueTabletSatMat = null;

    disposeSharedMaterialMap(this.clueMaterials);
    this.cells = [];
    this.rowClueVisuals = [];
    this.colClueVisuals = [];
  }
}

registerScene("pattern", () => new PatternSceneRenderer());
