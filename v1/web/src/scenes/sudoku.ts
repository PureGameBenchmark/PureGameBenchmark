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

interface SudokuState {
  givens: number[][];
  board: number[][];
  conflicts: [number, number][];
}

interface SudokuMeta {
  filled?: number;
  empty?: number;
  total_steps?: number;
  solved?: boolean;
}

interface SudokuCellHint {
  r: number;
  c: number;
  v: number;
  prev?: number;
}

interface SudokuHint {
  type?: string;
  cells?: SudokuCellHint[];
}

interface CellVisual {
  r: number;
  c: number;
  isGiven: boolean;
  value: number;
  prevValue: number;
  tileGroup: THREE.Group;
  tileMesh: THREE.Mesh;
  tileMat: THREE.MeshStandardMaterial;
  digitMesh: THREE.Mesh;
  conflictFrame: THREE.Mesh;
  conflictMat: THREE.MeshStandardMaterial;
  baseY: number;
  animKind: "none" | "drop" | "clear";
}

const CELL_STEP = 1.02;
const BOX_GAP = 0.14;
const GIVEN_TILE_H = 0.24;
const PLAYER_TILE_H = 0.19;
const BOARD_TOP_Y = 0.08;

export function buildSudokuBoardSignature(st: SudokuState): string {
  const givens = Array.isArray(st.givens) ? st.givens : [];
  return givens.map((row) => (Array.isArray(row) ? row.join(",") : "")).join(";");
}

function cellWorldXZ(r: number, c: number): [number, number] {
  const bx = Math.floor(c / 3) - 1;
  const bz = Math.floor(r / 3) - 1;
  return [(c - 4) * CELL_STEP + bx * BOX_GAP, (r - 4) * CELL_STEP + bz * BOX_GAP];
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class SudokuSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private dynamicGroup = new THREE.Group();
  private cells: CellVisual[][] = [];

  private boardSignature = "";
  private solved = false;
  private conflictKeys = new Set<string>();
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private givenTileGeom: THREE.BufferGeometry | null = null;
  private playerTileGeom: THREE.BufferGeometry | null = null;
  private digitPlaneGeom: THREE.BufferGeometry | null = null;
  private conflictRingGeom: THREE.BufferGeometry | null = null;
  private digitMaterials = new Map<string, THREE.MeshStandardMaterial>();

  private readonly colorGiven = new THREE.Color(0x1e293b);
  private readonly colorPlayer = new THREE.Color(0x0e7490);
  private readonly colorPlayerSolved = new THREE.Color(0x047857);
  private readonly colorConflict = new THREE.Color(0x991b1b);

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [10, 18, 12],
      shadowExtent: 9,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.dynamicGroup);

    this.givenTileGeom = createRoundedBoxGeometry(0.84, GIVEN_TILE_H, 0.84, 0.06, 2);
    this.givenTileGeom.userData.shared = true;

    this.playerTileGeom = createRoundedBoxGeometry(0.82, PLAYER_TILE_H, 0.82, 0.06, 2);
    this.playerTileGeom.userData.shared = true;

    this.digitPlaneGeom = new THREE.PlaneGeometry(0.7, 0.7);
    this.digitPlaneGeom.userData.shared = true;

    this.conflictRingGeom = new THREE.RingGeometry(0.42, 0.48, 4);
    this.conflictRingGeom.rotateZ(Math.PI / 4);
    this.conflictRingGeom.rotateX(-Math.PI / 2);
    this.conflictRingGeom.userData.shared = true;

    this.buildDigitMaterials();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(_snapshot: Snapshot): CameraPreset {
    return {
      position: [0, 12.2, 7.6],
      target: [0, 0, 0],
      fov: 40,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private buildDigitMaterials(): void {
    for (let v = 1; v <= 9; v++) {
      const givenTex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
        ctx.fillStyle = "#fde68a";
        ctx.font = "700 84px ui-sans-serif, system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(v), w / 2, h / 2 + 4);
      });
      const givenMat = new THREE.MeshStandardMaterial({
        map: givenTex,
        transparent: true,
        roughness: 0.35,
        metalness: 0.15,
        depthWrite: false,
      });
      givenMat.userData.shared = true;
      this.digitMaterials.set(`given:${v}`, givenMat);

      const playerTex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
        ctx.fillStyle = "#e0f2fe";
        ctx.font = "700 84px ui-sans-serif, system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.shadowColor = "rgba(56, 189, 248, 0.65)";
        ctx.shadowBlur = 10;
        ctx.fillText(String(v), w / 2, h / 2 + 4);
      });
      const playerMat = new THREE.MeshStandardMaterial({
        map: playerTex,
        emissive: 0x38bdf8,
        emissiveMap: playerTex,
        emissiveIntensity: 0.45,
        transparent: true,
        roughness: 0.2,
        depthWrite: false,
      });
      playerMat.userData.shared = true;
      this.digitMaterials.set(`player:${v}`, playerMat);
    }
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.dynamicGroup);
    this.dynamicGroup.clear();
    this.cells = [];

    const st = snapshot.state as unknown as SudokuState;
    this.boardSignature = buildSudokuBoardSignature(st);

    // Dark walnut/obsidian outer plinth
    const plinthGeom = createRoundedBoxGeometry(10.8, 0.44, 10.8, 0.18, 2);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.78,
      metalness: 0.18,
    });
    const plinth = new THREE.Mesh(plinthGeom, plinthMat);
    plinth.position.y = -0.22;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    // Beveled cream-marble 9x9 board slab
    const marbleGeom = createRoundedBoxGeometry(10.05, 0.16, 10.05, 0.1, 2);
    const marbleMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.34,
      metalness: 0.04,
    });
    const marble = new THREE.Mesh(marbleGeom, marbleMat);
    marble.position.y = 0.0;
    marble.receiveShadow = true;
    marble.castShadow = true;
    this.staticGroup.add(marble);

    // Subtle recessed marble cell pads shaded per 3x3 subgrid parity
    const padGeom = createRoundedBoxGeometry(0.92, 0.03, 0.92, 0.03, 1);
    const padMatA = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.28 });
    const padMatB = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.36 });

    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const [wx, wz] = cellWorldXZ(r, c);
        const boxParity = (Math.floor(r / 3) + Math.floor(c / 3)) % 2;
        const pad = new THREE.Mesh(padGeom, boxParity === 0 ? padMatA : padMatB);
        pad.position.set(wx, BOARD_TOP_Y - 0.005, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);
      }
    }

    // Raised brushed-metal 3x3 frame & dividers
    const metalMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.28,
      metalness: 0.74,
    });
    const outerSpan = 9.52;
    const outerBarLen = outerSpan + 0.16;
    const outerEdge = outerSpan / 2;
    const innerSpan = 9.32;
    const divOffset = 1.5 * CELL_STEP + 0.5 * BOX_GAP; // 1.60

    const hOuterGeom = createRoundedBoxGeometry(outerBarLen, 0.16, 0.16, 0.03, 1);
    const vOuterGeom = createRoundedBoxGeometry(0.16, 0.16, outerBarLen, 0.03, 1);
    for (const sign of [-1, 1]) {
      const hBar = new THREE.Mesh(hOuterGeom, metalMat);
      hBar.position.set(0, BOARD_TOP_Y + 0.06, sign * outerEdge);
      hBar.castShadow = true;
      hBar.receiveShadow = true;
      this.staticGroup.add(hBar);

      const vBar = new THREE.Mesh(vOuterGeom, metalMat);
      vBar.position.set(sign * outerEdge, BOARD_TOP_Y + 0.06, 0);
      vBar.castShadow = true;
      vBar.receiveShadow = true;
      this.staticGroup.add(vBar);
    }

    const hInnerGeom = createRoundedBoxGeometry(innerSpan, 0.14, 0.09, 0.02, 1);
    const vInnerGeom = createRoundedBoxGeometry(0.09, 0.14, innerSpan, 0.02, 1);
    for (const sign of [-1, 1]) {
      const hDiv = new THREE.Mesh(hInnerGeom, metalMat);
      hDiv.position.set(0, BOARD_TOP_Y + 0.065, sign * divOffset);
      hDiv.castShadow = true;
      this.staticGroup.add(hDiv);

      const vDiv = new THREE.Mesh(vInnerGeom, metalMat);
      vDiv.position.set(sign * divOffset, BOARD_TOP_Y + 0.065, 0);
      vDiv.castShadow = true;
      this.staticGroup.add(vDiv);
    }

    // Build 81 cell visual holders
    const givens = st.givens ?? [];
    for (let r = 0; r < 9; r++) {
      const rowCells: CellVisual[] = [];
      for (let c = 0; c < 9; c++) {
        const [wx, wz] = cellWorldXZ(r, c);
        const givenVal = givens[r]?.[c] ?? 0;
        const isGiven = givenVal !== 0;
        const tileH = isGiven ? GIVEN_TILE_H : PLAYER_TILE_H;
        const baseY = BOARD_TOP_Y + tileH * 0.5;

        const tileGroup = new THREE.Group();
        tileGroup.position.set(wx, baseY, wz);

        const tileMat = new THREE.MeshStandardMaterial({
          color: isGiven ? this.colorGiven.clone() : this.colorPlayer.clone(),
          roughness: isGiven ? 0.42 : 0.2,
          metalness: isGiven ? 0.16 : 0.25,
          emissive: isGiven ? 0x000000 : 0x0891b2,
          emissiveIntensity: isGiven ? 0 : 0.24,
        });
        const tileMesh = new THREE.Mesh(
          isGiven ? this.givenTileGeom! : this.playerTileGeom!,
          tileMat,
        );
        tileMesh.castShadow = true;
        tileMesh.receiveShadow = true;
        tileGroup.add(tileMesh);

        const initMat = this.digitMaterials.get(
          `${isGiven ? "given" : "player"}:${givenVal || 1}`,
        )!;
        const digitMesh = new THREE.Mesh(this.digitPlaneGeom!, initMat);
        digitMesh.rotation.x = -Math.PI / 2;
        digitMesh.position.y = tileH * 0.5 + 0.004;
        tileGroup.add(digitMesh);

        const conflictMat = new THREE.MeshStandardMaterial({
          color: 0xef4444,
          emissive: 0xef4444,
          emissiveIntensity: 0.9,
          roughness: 0.25,
          side: THREE.DoubleSide,
        });
        const conflictFrame = new THREE.Mesh(this.conflictRingGeom!, conflictMat);
        conflictFrame.position.set(wx, BOARD_TOP_Y + 0.016, wz);
        conflictFrame.visible = false;

        this.dynamicGroup.add(tileGroup);
        this.dynamicGroup.add(conflictFrame);

        rowCells.push({
          r,
          c,
          isGiven,
          value: givenVal,
          prevValue: givenVal,
          tileGroup,
          tileMesh,
          tileMat,
          digitMesh,
          conflictFrame,
          conflictMat,
          baseY,
          animKind: "none",
        });
      }
      this.cells.push(rowCells);
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as SudokuState;
    const meta = (snapshot.meta ?? {}) as SudokuMeta;
    const hint = (snapshot.anim_hint ?? {}) as SudokuHint;

    this.solved = Boolean(meta.solved);
    const nextSig = buildSudokuBoardSignature(st);
    const boardRebuilt = nextSig !== this.boardSignature || this.cells.length !== 9;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    this.conflictKeys = new Set(
      (st.conflicts ?? []).map(([r, c]) => keyRC(r, c)),
    );

    const hintChanged = new Set<string>();
    const hintCleared = new Set<string>();
    if (!boardRebuilt && animateMs > 0) {
      if (hint.type === "set_cells" && Array.isArray(hint.cells)) {
        for (const ch of hint.cells) {
          hintChanged.add(keyRC(ch.r, ch.c));
        }
      } else if (hint.type === "clear_cells" && Array.isArray(hint.cells)) {
        for (const ch of hint.cells) {
          hintCleared.add(keyRC(ch.r, ch.c));
        }
      }
    }

    const board = st.board ?? [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const cell = this.cells[r][c];
        const nextVal = board[r]?.[c] ?? 0;
        const k = keyRC(r, c);
        const changed = nextVal !== cell.value;

        cell.prevValue = cell.value;
        cell.value = nextVal;

        if (!boardRebuilt && animateMs > 0 && (hintChanged.has(k) || (changed && nextVal !== 0))) {
          cell.animKind = "drop";
        } else if (!boardRebuilt && animateMs > 0 && (hintCleared.has(k) || (changed && nextVal === 0))) {
          cell.animKind = cell.prevValue !== 0 ? "clear" : "none";
        } else {
          cell.animKind = "none";
        }

        const displayVal = cell.animKind === "clear" ? cell.prevValue : nextVal;
        if (displayVal >= 1 && displayVal <= 9) {
          const prefix = cell.isGiven ? "given" : "player";
          cell.digitMesh.material = this.digitMaterials.get(`${prefix}:${displayVal}`)!;
          cell.tileGroup.visible = true;
        } else {
          cell.tileGroup.visible = false;
        }

        const inConflict = this.conflictKeys.has(k);
        cell.conflictFrame.visible = inConflict && nextVal !== 0;

        if (inConflict && nextVal !== 0) {
          cell.tileMat.color.copy(this.colorConflict);
          cell.tileMat.emissive.setHex(0xef4444);
          cell.tileMat.emissiveIntensity = 0.65;
        } else if (cell.isGiven) {
          cell.tileMat.color.copy(this.colorGiven);
          cell.tileMat.emissive.setHex(0x000000);
          cell.tileMat.emissiveIntensity = 0;
        } else {
          cell.tileMat.color.copy(this.solved ? this.colorPlayerSolved : this.colorPlayer);
          cell.tileMat.emissive.setHex(this.solved ? 0x10b981 : 0x0891b2);
          cell.tileMat.emissiveIntensity = this.solved ? 0.5 : 0.25;
        }
      }
    }

    this.animElapsed = 0;
    this.animDuration = !boardRebuilt && animateMs > 0 ? Math.max(0.06, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const cell = this.cells[r][c];
        if (cell.animKind === "drop") {
          cell.tileGroup.position.y = lerp(cell.baseY + 0.58, cell.baseY, eased);
          const s = lerp(0.78, 1.0, eased);
          cell.tileGroup.scale.set(s, s, s);
          if (t >= 1) {
            cell.animKind = "none";
          }
        } else if (cell.animKind === "clear") {
          if (t >= 1) {
            cell.tileGroup.visible = false;
            cell.tileGroup.scale.set(1, 1, 1);
            cell.tileGroup.position.y = cell.baseY;
            cell.animKind = "none";
          } else {
            const s = lerp(1.0, 0.05, eased);
            cell.tileGroup.position.y = lerp(cell.baseY, cell.baseY + 0.35, eased);
            cell.tileGroup.scale.set(s, s, s);
          }
        } else {
          cell.tileGroup.position.y = cell.baseY;
          cell.tileGroup.scale.set(1, 1, 1);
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

    // Subtle crimson pulse on conflicts
    if (this.conflictKeys.size > 0) {
      const pulse = 0.55 + 0.45 * Math.sin(this.clockSec * 5.2);
      for (const k of this.conflictKeys) {
        const [rStr, cStr] = k.split(",");
        const cell = this.cells[Number(rStr)]?.[Number(cStr)];
        if (cell && cell.conflictFrame.visible) {
          cell.conflictMat.emissiveIntensity = pulse;
          cell.tileMat.emissiveIntensity = 0.35 + 0.4 * pulse;
        }
      }
    }

    // Gentle celebratory ripple on player-filled tiles when solved
    if (this.solved && this.animDuration === 0) {
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          const cell = this.cells[r][c];
          if (!cell.isGiven && cell.value !== 0) {
            const wave = Math.sin(this.clockSec * 3.4 - (r + c) * 0.45) * 0.035;
            cell.tileGroup.position.y = cell.baseY + Math.max(0, wave);
          }
        }
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.givenTileGeom?.dispose();
    this.playerTileGeom?.dispose();
    this.digitPlaneGeom?.dispose();
    this.conflictRingGeom?.dispose();
    this.givenTileGeom = null;
    this.playerTileGeom = null;
    this.digitPlaneGeom = null;
    this.conflictRingGeom = null;
    disposeSharedMaterialMap(this.digitMaterials);
    this.cells = [];
  }
}

registerScene("sudoku", () => new SudokuSceneRenderer());
