import * as THREE from "three";
import {
  clamp,
  createRoundedBoxGeometry,
  disposeObject3D,
  easeOutCubic,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

export type YinYangCellChar = "." | "W" | "B";

export interface YinYangCellDelta {
  r: number;
  c: number;
  color: string;
  prev?: string;
}

export interface YinYangState {
  rows: number;
  cols: number;
  givens: string[] | string[][];
  grid: string[] | string[][];
  violations_2x2: number[][];
  white_components: number;
  black_components: number;
}

interface ParsedYinYangSnapshot {
  rows: number;
  cols: number;
  givens: YinYangCellChar[][];
  grid: YinYangCellChar[][];
  violations: [number, number][];
  whiteComponents: number;
  blackComponents: number;
  solved: boolean;
  hintType: string;
  hintCells: YinYangCellDelta[];
}

interface StoneCellVisual {
  r: number;
  c: number;
  isGiven: boolean;
  color: YinYangCellChar;
  stoneMesh: THREE.Mesh;
  collarMesh: THREE.Mesh;
  animKind: "none" | "pop_in" | "recolor" | "clear_out";
  clearPrevColor: "W" | "B" | null;
}

interface ViolationFrameVisual {
  group: THREE.Group;
  barMat: THREE.MeshStandardMaterial;
  padMat: THREE.MeshBasicMaterial;
}

interface StatusPipVisual {
  bulbMat: THREE.MeshStandardMaterial;
  active: boolean;
  mode: "off" | "ok" | "warn" | "solved";
}

const BOARD_TOP_Y = 0.08;
const STONE_RADIUS = 0.4;
const STONE_FLATTEN = 0.44;
const STONE_HALF_H = STONE_RADIUS * STONE_FLATTEN;
const STONE_REST_Y = BOARD_TOP_Y + STONE_HALF_H - 0.015;
const COLLAR_Y = BOARD_TOP_Y + 0.022;
const FRAME_THICKNESS = 0.44;
const FRAME_HEIGHT = 0.24;
const MAX_STATUS_PIPS = 6;

function isRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function readPositiveInt(val: unknown, fallback: number): number {
  if (typeof val === "number" && Number.isFinite(val) && val >= 1) {
    return Math.floor(val);
  }
  return fallback;
}

function readNonNegativeInt(val: unknown, fallback: number): number {
  if (typeof val === "number" && Number.isFinite(val) && val >= 0) {
    return Math.floor(val);
  }
  return fallback;
}

function normalizeCellChar(raw: unknown): YinYangCellChar {
  if (raw === "W") return "W";
  if (raw === "B") return "B";
  return ".";
}

function readCharMatrix(
  raw: unknown,
  rows: number,
  cols: number,
): YinYangCellChar[][] {
  const out: YinYangCellChar[][] = [];
  const arr = Array.isArray(raw) ? raw : [];
  for (let r = 0; r < rows; r++) {
    const rowRaw = arr[r];
    const row: YinYangCellChar[] = [];
    if (typeof rowRaw === "string") {
      for (let c = 0; c < cols; c++) {
        row.push(normalizeCellChar(rowRaw.charAt(c)));
      }
    } else if (Array.isArray(rowRaw)) {
      for (let c = 0; c < cols; c++) {
        row.push(normalizeCellChar(rowRaw[c]));
      }
    } else {
      for (let c = 0; c < cols; c++) {
        row.push(".");
      }
    }
    out.push(row);
  }
  return out;
}

function readViolations(
  raw: unknown,
  rows: number,
  cols: number,
): [number, number][] {
  if (!Array.isArray(raw)) return [];
  const out: [number, number][] = [];
  for (const item of raw) {
    if (!Array.isArray(item) || item.length < 2) continue;
    const vr = item[0];
    const vc = item[1];
    if (
      typeof vr === "number" &&
      typeof vc === "number" &&
      Number.isInteger(vr) &&
      Number.isInteger(vc) &&
      vr >= 0 &&
      vr < rows - 1 &&
      vc >= 0 &&
      vc < cols - 1
    ) {
      out.push([vr, vc]);
    }
  }
  return out;
}

function readHintCells(raw: unknown): YinYangCellDelta[] {
  if (!Array.isArray(raw)) return [];
  const out: YinYangCellDelta[] = [];
  for (const item of raw) {
    if (!isRecord(item)) continue;
    const r = item.r;
    const c = item.c;
    const color = item.color;
    const prev = item.prev;
    if (
      typeof r === "number" &&
      typeof c === "number" &&
      Number.isInteger(r) &&
      Number.isInteger(c) &&
      typeof color === "string"
    ) {
      out.push({
        r,
        c,
        color,
        prev: typeof prev === "string" ? prev : undefined,
      });
    }
  }
  return out;
}

function parseSnapshot(snapshot: Snapshot): ParsedYinYangSnapshot {
  const st: Record<string, unknown> = isRecord(snapshot.state)
    ? snapshot.state
    : {};
  const meta: Record<string, unknown> = isRecord(snapshot.meta)
    ? snapshot.meta
    : {};
  const hint: Record<string, unknown> = isRecord(snapshot.anim_hint)
    ? snapshot.anim_hint
    : {};

  const rows = readPositiveInt(st.rows, 6);
  const cols = readPositiveInt(st.cols, 6);
  const givens = readCharMatrix(st.givens, rows, cols);
  const grid = readCharMatrix(st.grid, rows, cols);
  const violations = readViolations(st.violations_2x2, rows, cols);
  const whiteComponents = readNonNegativeInt(st.white_components, 0);
  const blackComponents = readNonNegativeInt(st.black_components, 0);
  const solved = meta.solved === true;
  const hintType = typeof hint.type === "string" ? hint.type : "idle";
  const hintCells = readHintCells(hint.cells);

  return {
    rows,
    cols,
    givens,
    grid,
    violations,
    whiteComponents,
    blackComponents,
    solved,
    hintType,
    hintCells,
  };
}

/**
 * Return a stable board-layout signature capturing dimensions and immutable givens.
 * Player stone edits on the same puzzle keep the same signature to avoid full rebuilds.
 */
export function buildYinYangSignature(snapshot: Snapshot): string {
  const parsed = parseSnapshot(snapshot);
  const givenStr = parsed.givens.map((row) => row.join("")).join("/");
  return `${parsed.rows}x${parsed.cols}|g:${givenStr}`;
}

function springPop(t: number): number {
  const x = clamp(t, 0, 1);
  if (x >= 1) return 1;
  const decay = Math.exp(-6.2 * x);
  return 1 - decay * Math.cos(x * Math.PI * 2.5);
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class YinYangSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private violationsGroup = new THREE.Group();
  private stonesGroup = new THREE.Group();
  private statusGroup = new THREE.Group();

  private cells: StoneCellVisual[][] = [];
  private violationPool: ViolationFrameVisual[] = [];
  private activeViolations = 0;
  private whitePips: StatusPipVisual[] = [];
  private blackPips: StatusPipVisual[] = [];
  private trimMat: THREE.MeshStandardMaterial | null = null;

  private rows = 6;
  private cols = 6;
  private boardSignature = "";
  private solved = false;
  private whiteComponents = 0;
  private blackComponents = 0;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private tileGeom: THREE.BufferGeometry | null = null;
  private seatGeom: THREE.BufferGeometry | null = null;
  private stoneGeom: THREE.BufferGeometry | null = null;
  private collarGeom: THREE.BufferGeometry | null = null;
  private violBarHGeom: THREE.BufferGeometry | null = null;
  private violBarVGeom: THREE.BufferGeometry | null = null;
  private violPadGeom: THREE.BufferGeometry | null = null;
  private pipBezelGeom: THREE.BufferGeometry | null = null;
  private pipBulbGeom: THREE.BufferGeometry | null = null;
  private legendDiscGeom: THREE.BufferGeometry | null = null;

  private woodFrameMat: THREE.MeshStandardMaterial | null = null;
  private woodPlinthMat: THREE.MeshStandardMaterial | null = null;
  private groutMat: THREE.MeshStandardMaterial | null = null;
  private tileMatA: THREE.MeshStandardMaterial | null = null;
  private tileMatB: THREE.MeshStandardMaterial | null = null;
  private seatMat: THREE.MeshStandardMaterial | null = null;
  private whiteStoneMat: THREE.MeshPhysicalMaterial | null = null;
  private blackStoneMat: THREE.MeshPhysicalMaterial | null = null;
  private collarMat: THREE.MeshStandardMaterial | null = null;
  private pipBezelMat: THREE.MeshStandardMaterial | null = null;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const parsed = parseSnapshot(snapshot);
    const span = Math.max(6, parsed.rows, parsed.cols);
    setupStudioLighting(scene, {
      backgroundHex: 0x0f1419,
      keyPosition: [span * 0.95, span * 1.55, span * 1.05],
      keyIntensity: 1.5,
      shadowExtent: span * 0.9,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.violationsGroup);
    this.root.add(this.stonesGroup);
    this.root.add(this.statusGroup);

    this.initSharedAssets();
    this.rebuildBoard(parsed, buildYinYangSignature(snapshot));
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const parsed = parseSnapshot(snapshot);
    const span = Math.max(6, parsed.rows, parsed.cols);
    return {
      position: [0, span * 1.2 + 0.9, span * 0.85 + 0.65],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.tileGeom = createRoundedBoxGeometry(0.94, 0.06, 0.94, 0.025, 1);
    this.tileGeom.userData.shared = true;

    this.seatGeom = new THREE.CylinderGeometry(0.35, 0.31, 0.008, 24);
    this.seatGeom.userData.shared = true;

    this.stoneGeom = new THREE.SphereGeometry(STONE_RADIUS, 28, 18);
    this.stoneGeom.userData.shared = true;

    this.collarGeom = new THREE.TorusGeometry(0.425, 0.03, 10, 32);
    this.collarGeom.rotateX(Math.PI / 2);
    this.collarGeom.userData.shared = true;

    this.violBarHGeom = createRoundedBoxGeometry(2.04, 0.045, 0.085, 0.016, 1);
    this.violBarHGeom.userData.shared = true;

    this.violBarVGeom = createRoundedBoxGeometry(0.085, 0.045, 2.04, 0.016, 1);
    this.violBarVGeom.userData.shared = true;

    this.violPadGeom = new THREE.PlaneGeometry(1.94, 1.94);
    this.violPadGeom.rotateX(-Math.PI / 2);
    this.violPadGeom.userData.shared = true;

    this.pipBezelGeom = new THREE.TorusGeometry(0.105, 0.02, 8, 20);
    this.pipBezelGeom.rotateX(Math.PI / 2);
    this.pipBezelGeom.userData.shared = true;

    this.pipBulbGeom = new THREE.SphereGeometry(0.088, 14, 10);
    this.pipBulbGeom.userData.shared = true;

    this.legendDiscGeom = new THREE.CylinderGeometry(0.135, 0.145, 0.04, 22);
    this.legendDiscGeom.userData.shared = true;

    this.woodFrameMat = new THREE.MeshStandardMaterial({
      color: 0x8a5a32,
      roughness: 0.44,
      metalness: 0.05,
    });
    this.woodFrameMat.userData.shared = true;

    this.woodPlinthMat = new THREE.MeshStandardMaterial({
      color: 0x52341b,
      roughness: 0.58,
      metalness: 0.06,
    });
    this.woodPlinthMat.userData.shared = true;

    this.groutMat = new THREE.MeshStandardMaterial({
      color: 0x46514a,
      roughness: 0.88,
      metalness: 0.04,
    });
    this.groutMat.userData.shared = true;

    // Matte sage-gray alternating board tiles
    this.tileMatA = new THREE.MeshStandardMaterial({
      color: 0x7e8d83,
      roughness: 0.82,
      metalness: 0.03,
    });
    this.tileMatA.userData.shared = true;

    this.tileMatB = new THREE.MeshStandardMaterial({
      color: 0x748379,
      roughness: 0.84,
      metalness: 0.03,
    });
    this.tileMatB.userData.shared = true;

    this.seatMat = new THREE.MeshStandardMaterial({
      color: 0x67756c,
      roughness: 0.9,
      metalness: 0.02,
    });
    this.seatMat.userData.shared = true;

    // Ivory white Go-style stone
    this.whiteStoneMat = new THREE.MeshPhysicalMaterial({
      color: 0xf6f1e6,
      roughness: 0.22,
      metalness: 0.02,
      clearcoat: 0.38,
      clearcoatRoughness: 0.2,
    });
    this.whiteStoneMat.userData.shared = true;

    // Obsidian black Go-style stone
    this.blackStoneMat = new THREE.MeshPhysicalMaterial({
      color: 0x171b22,
      roughness: 0.24,
      metalness: 0.08,
      clearcoat: 0.48,
      clearcoatRoughness: 0.16,
    });
    this.blackStoneMat.userData.shared = true;

    // Thin antique-brass metallic collar around immutable given stones
    this.collarMat = new THREE.MeshStandardMaterial({
      color: 0xd4b26a,
      roughness: 0.24,
      metalness: 0.86,
      emissive: 0x2c2008,
      emissiveIntensity: 0.12,
    });
    this.collarMat.userData.shared = true;

    this.pipBezelMat = new THREE.MeshStandardMaterial({
      color: 0xb99b5e,
      roughness: 0.3,
      metalness: 0.78,
    });
    this.pipBezelMat.userData.shared = true;
  }

  private cellWorldXZ(r: number, c: number): [number, number] {
    const x = c - (this.cols - 1) * 0.5;
    const z = r - (this.rows - 1) * 0.5;
    return [x, z];
  }

  private clearBoardGroups(): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.violationsGroup);
    this.violationsGroup.clear();
    disposeObject3D(this.stonesGroup);
    this.stonesGroup.clear();
    disposeObject3D(this.statusGroup);
    this.statusGroup.clear();

    this.cells = [];
    this.violationPool = [];
    this.activeViolations = 0;
    this.whitePips = [];
    this.blackPips = [];
    this.trimMat = null;
  }

  private rebuildBoard(parsed: ParsedYinYangSnapshot, signature: string): void {
    this.clearBoardGroups();

    this.rows = parsed.rows;
    this.cols = parsed.cols;
    this.boardSignature = signature;

    const boardW = this.cols;
    const boardD = this.rows;
    const outerW = boardW + FRAME_THICKNESS * 2 + 0.12;
    const outerD = boardD + FRAME_THICKNESS * 2 + 0.12;

    // Lower wooden plinth base
    const plinthGeom = createRoundedBoxGeometry(
      outerW + 0.22,
      0.22,
      outerD + 0.22,
      0.08,
      2,
    );
    const plinthMesh = new THREE.Mesh(plinthGeom, this.woodPlinthMat ?? undefined);
    plinthMesh.position.set(0, -0.15, 0);
    plinthMesh.receiveShadow = true;
    this.staticGroup.add(plinthMesh);

    // Recessed sage-slate grout bed underneath tiles
    const bedGeom = new THREE.BoxGeometry(boardW + 0.12, 0.12, boardD + 0.12);
    const bedMesh = new THREE.Mesh(bedGeom, this.groutMat ?? undefined);
    bedMesh.position.set(0, 0.0, 0);
    bedMesh.receiveShadow = true;
    this.staticGroup.add(bedMesh);

    // Warm wooden outer border rails (top, bottom, left, right)
    const railTopBotGeom = createRoundedBoxGeometry(
      outerW,
      FRAME_HEIGHT,
      FRAME_THICKNESS,
      0.055,
      2,
    );
    const railZOffset = (boardD + 0.12 + FRAME_THICKNESS) * 0.5;
    const railTop = new THREE.Mesh(railTopBotGeom, this.woodFrameMat ?? undefined);
    railTop.position.set(0, 0.06, -railZOffset);
    railTop.castShadow = true;
    railTop.receiveShadow = true;
    this.staticGroup.add(railTop);

    const railBot = new THREE.Mesh(
      createRoundedBoxGeometry(outerW, FRAME_HEIGHT, FRAME_THICKNESS, 0.055, 2),
      this.woodFrameMat ?? undefined,
    );
    railBot.position.set(0, 0.06, railZOffset);
    railBot.castShadow = true;
    railBot.receiveShadow = true;
    this.staticGroup.add(railBot);

    const sideLen = boardD + 0.14;
    const railXOffset = (boardW + 0.12 + FRAME_THICKNESS) * 0.5;
    const railLeft = new THREE.Mesh(
      createRoundedBoxGeometry(FRAME_THICKNESS, FRAME_HEIGHT, sideLen, 0.055, 2),
      this.woodFrameMat ?? undefined,
    );
    railLeft.position.set(-railXOffset, 0.06, 0);
    railLeft.castShadow = true;
    railLeft.receiveShadow = true;
    this.staticGroup.add(railLeft);

    const railRight = new THREE.Mesh(
      createRoundedBoxGeometry(FRAME_THICKNESS, FRAME_HEIGHT, sideLen, 0.055, 2),
      this.woodFrameMat ?? undefined,
    );
    railRight.position.set(railXOffset, 0.06, 0);
    railRight.castShadow = true;
    railRight.receiveShadow = true;
    this.staticGroup.add(railRight);

    // Subtle metallic inner trim strip (glows emerald when solved)
    this.trimMat = new THREE.MeshStandardMaterial({
      color: 0xc2a162,
      emissive: 0x10b981,
      emissiveIntensity: 0,
      roughness: 0.32,
      metalness: 0.72,
    });
    const trimH = 0.035;
    const trimT = 0.045;
    const trimY = BOARD_TOP_Y + 0.01;
    const trimTop = new THREE.Mesh(
      new THREE.BoxGeometry(boardW + 0.12, trimH, trimT),
      this.trimMat,
    );
    trimTop.position.set(0, trimY, -(boardD * 0.5 + 0.06));
    this.staticGroup.add(trimTop);

    const trimBot = new THREE.Mesh(
      new THREE.BoxGeometry(boardW + 0.12, trimH, trimT),
      this.trimMat,
    );
    trimBot.position.set(0, trimY, boardD * 0.5 + 0.06);
    this.staticGroup.add(trimBot);

    const trimLeft = new THREE.Mesh(
      new THREE.BoxGeometry(trimT, trimH, boardD + 0.12),
      this.trimMat,
    );
    trimLeft.position.set(-(boardW * 0.5 + 0.06), trimY, 0);
    this.staticGroup.add(trimLeft);

    const trimRight = new THREE.Mesh(
      new THREE.BoxGeometry(trimT, trimH, boardD + 0.12),
      this.trimMat,
    );
    trimRight.position.set(boardW * 0.5 + 0.06, trimY, 0);
    this.staticGroup.add(trimRight);

    // Grid tiles, seat dimples, stones, and given collar rings
    for (let r = 0; r < this.rows; r++) {
      const rowVisuals: StoneCellVisual[] = [];
      for (let c = 0; c < this.cols; c++) {
        const [x, z] = this.cellWorldXZ(r, c);
        const tileMat = (r + c) % 2 === 0 ? this.tileMatA : this.tileMatB;
        const tileMesh = new THREE.Mesh(
          this.tileGeom ?? undefined,
          tileMat ?? undefined,
        );
        tileMesh.position.set(x, BOARD_TOP_Y - 0.03, z);
        tileMesh.receiveShadow = true;
        this.staticGroup.add(tileMesh);

        const seatMesh = new THREE.Mesh(
          this.seatGeom ?? undefined,
          this.seatMat ?? undefined,
        );
        seatMesh.position.set(x, BOARD_TOP_Y + 0.002, z);
        seatMesh.receiveShadow = true;
        this.staticGroup.add(seatMesh);

        const isGiven = parsed.givens[r][c] !== ".";

        const collarMesh = new THREE.Mesh(
          this.collarGeom ?? undefined,
          this.collarMat ?? undefined,
        );
        collarMesh.position.set(x, COLLAR_Y, z);
        collarMesh.visible = isGiven;
        collarMesh.receiveShadow = true;
        this.stonesGroup.add(collarMesh);

        const stoneMesh = new THREE.Mesh(
          this.stoneGeom ?? undefined,
          this.whiteStoneMat ?? undefined,
        );
        stoneMesh.position.set(x, STONE_REST_Y, z);
        stoneMesh.scale.set(1, STONE_FLATTEN, 1);
        stoneMesh.castShadow = true;
        stoneMesh.receiveShadow = true;
        stoneMesh.visible = false;
        this.stonesGroup.add(stoneMesh);

        rowVisuals.push({
          r,
          c,
          isGiven,
          color: ".",
          stoneMesh,
          collarMesh,
          animKind: "none",
          clearPrevColor: null,
        });
      }
      this.cells.push(rowVisuals);
    }

    // Board-edge connectivity status indicator banks (left rail = White, right rail = Black)
    this.whitePips = this.buildStatusBank(
      -railXOffset,
      this.whiteStoneMat,
      "white-status-bank",
    );
    this.blackPips = this.buildStatusBank(
      railXOffset,
      this.blackStoneMat,
      "black-status-bank",
    );
  }

  private buildStatusBank(
    railX: number,
    legendMat: THREE.Material | null,
    name: string,
  ): StatusPipVisual[] {
    const bank = new THREE.Group();
    bank.name = name;
    const pipY = 0.06 + FRAME_HEIGHT * 0.5 + 0.008;
    const spacing = Math.min(0.42, (this.rows - 0.8) / (MAX_STATUS_PIPS + 1));
    const startZ = -((MAX_STATUS_PIPS) * spacing) * 0.5;

    // Color reference cap disc at top end of rail bank
    const legend = new THREE.Mesh(
      this.legendDiscGeom ?? undefined,
      legendMat ?? undefined,
    );
    legend.position.set(railX, pipY + 0.015, startZ - spacing * 0.45);
    bank.add(legend);

    const pips: StatusPipVisual[] = [];
    for (let i = 0; i < MAX_STATUS_PIPS; i++) {
      const pz = startZ + (i + 0.55) * spacing;
      const bezel = new THREE.Mesh(
        this.pipBezelGeom ?? undefined,
        this.pipBezelMat ?? undefined,
      );
      bezel.position.set(railX, pipY + 0.004, pz);
      bank.add(bezel);

      const bulbMat = new THREE.MeshStandardMaterial({
        color: 0x262e2a,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: 0.25,
        metalness: 0.15,
      });
      const bulb = new THREE.Mesh(this.pipBulbGeom ?? undefined, bulbMat);
      bulb.position.set(railX, pipY + 0.01, pz);
      bulb.scale.set(1, 0.55, 1);
      bank.add(bulb);

      pips.push({ bulbMat, active: false, mode: "off" });
    }

    this.statusGroup.add(bank);
    return pips;
  }

  private ensureViolationFrame(index: number): ViolationFrameVisual {
    while (this.violationPool.length <= index) {
      const group = new THREE.Group();
      const barMat = new THREE.MeshStandardMaterial({
        color: 0xef4444,
        emissive: 0xdc2626,
        emissiveIntensity: 1.05,
        roughness: 0.22,
        metalness: 0.12,
      });
      const padMat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });

      const barY = BOARD_TOP_Y + 0.025;
      const topBar = new THREE.Mesh(this.violBarHGeom ?? undefined, barMat);
      topBar.position.set(0, barY, -0.98);
      group.add(topBar);

      const botBar = new THREE.Mesh(this.violBarHGeom ?? undefined, barMat);
      botBar.position.set(0, barY, 0.98);
      group.add(botBar);

      const leftBar = new THREE.Mesh(this.violBarVGeom ?? undefined, barMat);
      leftBar.position.set(-0.98, barY, 0);
      group.add(leftBar);

      const rightBar = new THREE.Mesh(this.violBarVGeom ?? undefined, barMat);
      rightBar.position.set(0.98, barY, 0);
      group.add(rightBar);

      const pad = new THREE.Mesh(this.violPadGeom ?? undefined, padMat);
      pad.position.set(0, BOARD_TOP_Y + 0.008, 0);
      group.add(pad);

      group.visible = false;
      this.violationsGroup.add(group);
      this.violationPool.push({ group, barMat, padMat });
    }
    return this.violationPool[index];
  }

  private syncViolations(violations: [number, number][]): void {
    this.activeViolations = violations.length;
    for (let i = 0; i < violations.length; i++) {
      const [vr, vc] = violations[i];
      const frame = this.ensureViolationFrame(i);
      const [x0, z0] = this.cellWorldXZ(vr, vc);
      frame.group.position.set(x0 + 0.5, 0, z0 + 0.5);
      frame.group.visible = true;
      frame.barMat.emissiveIntensity = 1.05;
      frame.padMat.opacity = 0.22;
    }
    for (let i = violations.length; i < this.violationPool.length; i++) {
      this.violationPool[i].group.visible = false;
    }
  }

  private syncStatusPips(
    pips: StatusPipVisual[],
    components: number,
    solved: boolean,
  ): void {
    const litWarn = components > 1 ? Math.min(components, pips.length) : 0;
    for (let i = 0; i < pips.length; i++) {
      const pip = pips[i];
      if (solved && i === 0) {
        pip.active = true;
        pip.mode = "solved";
        pip.bulbMat.color.setHex(0x6ee7b7);
        pip.bulbMat.emissive.setHex(0x10b981);
        pip.bulbMat.emissiveIntensity = 0.95;
      } else if (components === 1 && i === 0) {
        pip.active = true;
        pip.mode = "ok";
        pip.bulbMat.color.setHex(0x34d399);
        pip.bulbMat.emissive.setHex(0x059669);
        pip.bulbMat.emissiveIntensity = 0.55;
      } else if (components > 1 && i < litWarn) {
        pip.active = true;
        pip.mode = "warn";
        pip.bulbMat.color.setHex(0xfb923c);
        pip.bulbMat.emissive.setHex(0xef4444);
        pip.bulbMat.emissiveIntensity = 0.9;
      } else {
        pip.active = false;
        pip.mode = "off";
        pip.bulbMat.color.setHex(0x262e2a);
        pip.bulbMat.emissive.setHex(0x000000);
        pip.bulbMat.emissiveIntensity = 0;
      }
    }
  }

  private materialForColor(color: "W" | "B"): THREE.Material | undefined {
    return (color === "W" ? this.whiteStoneMat : this.blackStoneMat) ?? undefined;
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const parsed = parseSnapshot(snapshot);
    const sig = buildYinYangSignature(snapshot);
    if (sig !== this.boardSignature) {
      this.rebuildBoard(parsed, sig);
    }

    this.solved = parsed.solved;
    this.whiteComponents = parsed.whiteComponents;
    this.blackComponents = parsed.blackComponents;

    const deltaMap = new Map<string, YinYangCellDelta>();
    for (const d of parsed.hintCells) {
      deltaMap.set(keyRC(d.r, d.c), d);
    }

    const shouldAnimate =
      animateMs > 0 &&
      (parsed.hintType === "set_cells" ||
        parsed.hintType === "clear_board" ||
        parsed.hintType === "solved");

    let anyAnimated = false;

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        const prevColor = cell.color;
        const nextColor = parsed.grid[r][c];
        const delta = deltaMap.get(keyRC(r, c));
        const deltaPrev = delta?.prev
          ? normalizeCellChar(delta.prev)
          : prevColor;

        cell.isGiven = parsed.givens[r][c] !== ".";
        cell.collarMesh.visible = cell.isGiven;
        cell.color = nextColor;
        cell.animKind = "none";
        cell.clearPrevColor = null;

        if (shouldAnimate && (delta !== undefined || prevColor !== nextColor)) {
          if (nextColor !== "." && deltaPrev === ".") {
            cell.animKind = "pop_in";
            anyAnimated = true;
          } else if (
            nextColor !== "." &&
            deltaPrev !== "." &&
            deltaPrev !== nextColor
          ) {
            cell.animKind = "recolor";
            anyAnimated = true;
          } else if (nextColor === "." && deltaPrev !== ".") {
            cell.animKind = "clear_out";
            cell.clearPrevColor = deltaPrev;
            anyAnimated = true;
          }
        }

        this.snapCellVisual(cell);
      }
    }

    this.syncViolations(parsed.violations);
    this.syncStatusPips(this.whitePips, this.whiteComponents, this.solved);
    this.syncStatusPips(this.blackPips, this.blackComponents, this.solved);

    if (this.trimMat) {
      if (this.solved) {
        this.trimMat.color.setHex(0x6ee7b7);
        this.trimMat.emissive.setHex(0x10b981);
        this.trimMat.emissiveIntensity = 0.55;
      } else {
        this.trimMat.color.setHex(0xc2a162);
        this.trimMat.emissive.setHex(0x10b981);
        this.trimMat.emissiveIntensity = 0;
      }
    }

    if (shouldAnimate && anyAnimated) {
      this.animElapsed = 0;
      this.animDuration = Math.max(0.08, animateMs / 1000);
      this.syncAnimation(0);
    } else {
      this.animElapsed = 0;
      this.animDuration = 0;
    }
  }

  private snapCellVisual(cell: StoneCellVisual): void {
    const [x, z] = this.cellWorldXZ(cell.r, cell.c);
    cell.stoneMesh.position.set(x, STONE_REST_Y, z);
    cell.stoneMesh.scale.set(1, STONE_FLATTEN, 1);
    if (cell.color === "W" || cell.color === "B") {
      const mat = this.materialForColor(cell.color);
      if (mat) {
        cell.stoneMesh.material = mat;
      }
      cell.stoneMesh.visible = true;
    } else {
      cell.stoneMesh.visible = false;
    }
  }

  private syncAnimation(progress: number): void {
    const t = clamp(progress, 0, 1);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const cell = this.cells[r][c];
        if (cell.animKind === "none") continue;
        const [x, z] = this.cellWorldXZ(r, c);

        if (cell.animKind === "pop_in" && (cell.color === "W" || cell.color === "B")) {
          const s = Math.max(0.02, springPop(t));
          const lift = (1 - easeOutCubic(t)) * 0.24;
          const mat = this.materialForColor(cell.color);
          if (mat) cell.stoneMesh.material = mat;
          cell.stoneMesh.visible = true;
          cell.stoneMesh.scale.set(s, STONE_FLATTEN * s, s);
          cell.stoneMesh.position.set(x, STONE_REST_Y + lift, z);
        } else if (
          cell.animKind === "recolor" &&
          (cell.color === "W" || cell.color === "B")
        ) {
          const pulse = 1 + 0.16 * Math.sin(t * Math.PI);
          const lift = 0.2 * Math.sin(t * Math.PI);
          const mat = this.materialForColor(cell.color);
          if (mat) cell.stoneMesh.material = mat;
          cell.stoneMesh.visible = true;
          cell.stoneMesh.scale.set(pulse, STONE_FLATTEN * pulse, pulse);
          cell.stoneMesh.position.set(x, STONE_REST_Y + lift, z);
        } else if (cell.animKind === "clear_out") {
          const remain = 1 - easeOutCubic(t);
          if (remain <= 0.02 || cell.clearPrevColor === null) {
            cell.stoneMesh.visible = false;
            cell.stoneMesh.scale.set(1, STONE_FLATTEN, 1);
            cell.stoneMesh.position.set(x, STONE_REST_Y, z);
          } else {
            const mat = this.materialForColor(cell.clearPrevColor);
            if (mat) cell.stoneMesh.material = mat;
            cell.stoneMesh.visible = true;
            cell.stoneMesh.scale.set(remain, STONE_FLATTEN * remain, remain);
            cell.stoneMesh.position.set(x, STONE_REST_Y + (1 - remain) * 0.1, z);
          }
        }
      }
    }
  }

  update(dt: number): void {
    const safeDt = Number.isFinite(dt) && dt > 0 ? dt : 0;
    this.clockSec += safeDt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + safeDt);
      this.syncAnimation(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
        for (let r = 0; r < this.rows; r++) {
          for (let c = 0; c < this.cols; c++) {
            const cell = this.cells[r][c];
            cell.animKind = "none";
            cell.clearPrevColor = null;
            this.snapCellVisual(cell);
          }
        }
      }
    }

    // Pulse active 2x2 monochrome violation red glow frames
    if (this.activeViolations > 0) {
      const pulse = 0.5 + 0.5 * Math.sin(this.clockSec * 5.4);
      for (let i = 0; i < this.activeViolations; i++) {
        const frame = this.violationPool[i];
        frame.barMat.emissiveIntensity = 0.7 + 0.7 * pulse;
        frame.padMat.opacity = 0.14 + 0.16 * pulse;
      }
    }

    // Pulse warning status pips when either color has > 1 connected component
    const warnPulse = 0.5 + 0.5 * Math.sin(this.clockSec * 4.4);
    for (const bank of [this.whitePips, this.blackPips]) {
      for (const pip of bank) {
        if (pip.mode === "warn") {
          pip.bulbMat.emissiveIntensity = 0.55 + 0.65 * warnPulse;
        } else if (pip.mode === "solved") {
          pip.bulbMat.emissiveIntensity = 0.75 + 0.35 * Math.sin(this.clockSec * 2.6);
        }
      }
    }

    // Subtle celebration wave & emerald trim pulse when solved
    if (this.solved && this.animDuration === 0) {
      if (this.trimMat) {
        this.trimMat.emissiveIntensity =
          0.45 + 0.3 * Math.sin(this.clockSec * 2.6);
      }
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const cell = this.cells[r][c];
          if (!cell.stoneMesh.visible) continue;
          const wave = 0.5 + 0.5 * Math.sin(this.clockSec * 2.4 - (r + c) * 0.42);
          cell.stoneMesh.position.y = STONE_REST_Y + wave * 0.032;
        }
      }
    }
  }

  dispose(): void {
    this.clearBoardGroups();
    this.root.clear();

    this.tileGeom?.dispose();
    this.seatGeom?.dispose();
    this.stoneGeom?.dispose();
    this.collarGeom?.dispose();
    this.violBarHGeom?.dispose();
    this.violBarVGeom?.dispose();
    this.violPadGeom?.dispose();
    this.pipBezelGeom?.dispose();
    this.pipBulbGeom?.dispose();
    this.legendDiscGeom?.dispose();

    this.woodFrameMat?.dispose();
    this.woodPlinthMat?.dispose();
    this.groutMat?.dispose();
    this.tileMatA?.dispose();
    this.tileMatB?.dispose();
    this.seatMat?.dispose();
    this.whiteStoneMat?.dispose();
    this.blackStoneMat?.dispose();
    this.collarMat?.dispose();
    this.pipBezelMat?.dispose();

    this.tileGeom = null;
    this.seatGeom = null;
    this.stoneGeom = null;
    this.collarGeom = null;
    this.violBarHGeom = null;
    this.violBarVGeom = null;
    this.violPadGeom = null;
    this.pipBezelGeom = null;
    this.pipBulbGeom = null;
    this.legendDiscGeom = null;

    this.woodFrameMat = null;
    this.woodPlinthMat = null;
    this.groutMat = null;
    this.tileMatA = null;
    this.tileMatB = null;
    this.seatMat = null;
    this.whiteStoneMat = null;
    this.blackStoneMat = null;
    this.collarMat = null;
    this.pipBezelMat = null;

    this.boardSignature = "";
    this.solved = false;
    this.animElapsed = 0;
    this.animDuration = 0;
  }
}

registerScene("yinyang", () => new YinYangSceneRenderer());
