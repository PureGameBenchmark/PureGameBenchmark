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

export interface KakuroClueCell {
  across?: number;
  down?: number;
}

export type KakuroCellSpec = KakuroClueCell | null;

export interface KakuroRunStatus {
  dir: "across" | "down";
  r: number;
  c: number;
  length: number;
  sum: number;
  satisfied: boolean;
  conflict: boolean;
}

export interface KakuroState {
  rows: number;
  cols: number;
  cells: KakuroCellSpec[][];
  grid: number[][];
  conflicts: [number, number][];
  satisfied_runs: KakuroRunStatus[];
}

interface KakuroMeta {
  filled_count?: number;
  total_white?: number;
  satisfied_runs?: number;
  total_runs?: number;
  conflict_count?: number;
  total_steps?: number;
  solved?: boolean;
}

interface KakuroCellDelta {
  r: number;
  c: number;
  value: number;
  prev?: number;
}

interface KakuroAnimHint {
  type?: string;
  cells?: KakuroCellDelta[];
}

interface ClueTileVisual {
  r: number;
  c: number;
  down: number | null;
  across: number | null;
  faceMesh: THREE.Mesh;
  acrossTrim: THREE.Mesh | null;
  downTrim: THREE.Mesh | null;
  downSat: boolean;
  acrossSat: boolean;
  downConf: boolean;
  acrossConf: boolean;
}

interface WhiteCellVisual {
  r: number;
  c: number;
  value: number;
  inConflict: boolean;
  capGroup: THREE.Group;
  capMesh: THREE.Mesh;
  capMat: THREE.MeshStandardMaterial;
  digitMesh: THREE.Mesh;
  conflictRing: THREE.Mesh;
  conflictMat: THREE.MeshStandardMaterial;
  animKind: "none" | "pop" | "shrink";
}

const CELL_STEP = 1.02;
const BOARD_BED_Y = 0.0;
const WALL_H = 0.22;
const CLUE_H = 0.24;
const WELL_TOP_Y = 0.04;
const CAP_H = 0.14;
const CAP_BASE_Y = WELL_TOP_Y + CAP_H * 0.5;

type DigitTone = "norm" | "conflict" | "solved";

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

function keyRun(dir: string, r: number, c: number): string {
  return `${dir}:${r},${c}`;
}

function extractKakuroState(snapshot: Snapshot): Partial<KakuroState> {
  if (!snapshot || typeof snapshot.state !== "object" || snapshot.state === null) {
    return {};
  }
  return snapshot.state as unknown as Partial<KakuroState>;
}

/**
 * Deterministic board-layout signature (invariant to player digit edits & animations).
 */
export function buildKakuroSignature(snapshot: Snapshot): string {
  const st = extractKakuroState(snapshot);
  const rows = typeof st.rows === "number" && st.rows > 0 ? st.rows : 0;
  const cols = typeof st.cols === "number" && st.cols > 0 ? st.cols : 0;
  const cells = Array.isArray(st.cells) ? st.cells : [];

  const encoded = cells
    .map((row) =>
      Array.isArray(row)
        ? row
            .map((cell) => {
              if (cell === null || cell === undefined) return "w";
              const d = typeof cell.down === "number" ? String(cell.down) : "";
              const a = typeof cell.across === "number" ? String(cell.across) : "";
              if (!d && !a) return "x";
              return `${d}\\${a}`;
            })
            .join(",")
        : "",
    )
    .join(";");

  return `${rows}x${cols}|${encoded}`;
}

export class KakuroSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private cluesGroup = new THREE.Group();
  private cellsGroup = new THREE.Group();

  private clueVisuals: ClueTileVisual[] = [];
  private whiteVisuals: WhiteCellVisual[] = [];
  private whiteByCoord = new Map<string, WhiteCellVisual>();

  private rows = 5;
  private cols = 5;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (marked userData.shared = true)
  private wallGeom: THREE.BufferGeometry | null = null;
  private clueBodyGeom: THREE.BufferGeometry | null = null;
  private clueFaceGeom: THREE.BufferGeometry | null = null;
  private clueGrooveGeom: THREE.BufferGeometry | null = null;
  private trimHGeom: THREE.BufferGeometry | null = null;
  private trimVGeom: THREE.BufferGeometry | null = null;
  private wellGeom: THREE.BufferGeometry | null = null;
  private capGeom: THREE.BufferGeometry | null = null;
  private digitPlaneGeom: THREE.BufferGeometry | null = null;
  private conflictRingGeom: THREE.BufferGeometry | null = null;

  private wallMat: THREE.MeshStandardMaterial | null = null;
  private clueBodyMat: THREE.MeshStandardMaterial | null = null;
  private grooveMat: THREE.MeshStandardMaterial | null = null;
  private wellMat: THREE.MeshStandardMaterial | null = null;
  private trimNormMat: THREE.MeshStandardMaterial | null = null;
  private trimSatMat: THREE.MeshStandardMaterial | null = null;
  private trimConfMat: THREE.MeshStandardMaterial | null = null;

  private clueMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private digitMaterials = new Map<string, THREE.MeshStandardMaterial>();

  private readonly colorCapNorm = new THREE.Color(0xfefcf7);
  private readonly colorCapSolvedA = new THREE.Color(0xecfdf5);
  private readonly colorCapSolvedB = new THREE.Color(0xd1fae5);
  private readonly colorCapConflict = new THREE.Color(0xfee2e2);
  private readonly colorEmissiveSolvedA = new THREE.Color(0x10b981);
  private readonly colorEmissiveSolvedB = new THREE.Color(0xf59e0b);
  private readonly tmpColor = new THREE.Color();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = extractKakuroState(snapshot);
    const span = this.computeVisualSpan(st);

    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [span * 0.85, span * 1.45, span * 0.92],
      shadowExtent: span * 0.75,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.cluesGroup);
    this.root.add(this.cellsGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  private computeVisualSpan(st: Partial<KakuroState>): number {
    const rows = typeof st.rows === "number" && st.rows > 0 ? st.rows : 5;
    const cols = typeof st.cols === "number" && st.cols > 0 ? st.cols : 5;
    return Math.max(6.2, Math.max(rows, cols) * CELL_STEP + 1.4);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = extractKakuroState(snapshot);
    const span = this.computeVisualSpan(st);
    return {
      position: [0, span * 1.16 + 0.65, span * 0.68 + 0.45],
      target: [0, 0, 0],
      fov: 40,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.wallGeom = createRoundedBoxGeometry(0.94, WALL_H, 0.94, 0.055, 2);
    this.wallGeom.userData.shared = true;

    this.clueBodyGeom = createRoundedBoxGeometry(0.94, CLUE_H, 0.94, 0.055, 2);
    this.clueBodyGeom.userData.shared = true;

    this.clueFaceGeom = new THREE.PlaneGeometry(0.84, 0.84);
    this.clueFaceGeom.rotateX(-Math.PI / 2);
    this.clueFaceGeom.userData.shared = true;

    this.clueGrooveGeom = new THREE.BoxGeometry(1.06, 0.014, 0.028);
    this.clueGrooveGeom.rotateY(-Math.PI / 4);
    this.clueGrooveGeom.userData.shared = true;

    this.trimHGeom = createRoundedBoxGeometry(0.76, 0.042, 0.072, 0.015, 1);
    this.trimHGeom.userData.shared = true;

    this.trimVGeom = createRoundedBoxGeometry(0.072, 0.042, 0.76, 0.015, 1);
    this.trimVGeom.userData.shared = true;

    this.wellGeom = createRoundedBoxGeometry(0.92, 0.07, 0.92, 0.03, 1);
    this.wellGeom.userData.shared = true;

    this.capGeom = createRoundedBoxGeometry(0.82, CAP_H, 0.82, 0.055, 2);
    this.capGeom.userData.shared = true;

    this.digitPlaneGeom = new THREE.PlaneGeometry(0.68, 0.68);
    this.digitPlaneGeom.rotateX(-Math.PI / 2);
    this.digitPlaneGeom.userData.shared = true;

    this.conflictRingGeom = new THREE.RingGeometry(0.41, 0.48, 4);
    this.conflictRingGeom.rotateZ(Math.PI / 4);
    this.conflictRingGeom.rotateX(-Math.PI / 2);
    this.conflictRingGeom.userData.shared = true;

    this.wallMat = new THREE.MeshStandardMaterial({
      color: 0x1a2332,
      roughness: 0.56,
      metalness: 0.24,
    });
    this.wallMat.userData.shared = true;

    this.clueBodyMat = new THREE.MeshStandardMaterial({
      color: 0x243247,
      roughness: 0.46,
      metalness: 0.22,
    });
    this.clueBodyMat.userData.shared = true;

    this.grooveMat = new THREE.MeshStandardMaterial({
      color: 0x0b1220,
      roughness: 0.78,
      metalness: 0.12,
    });
    this.grooveMat.userData.shared = true;

    this.wellMat = new THREE.MeshStandardMaterial({
      color: 0xe9e3d5,
      roughness: 0.62,
      metalness: 0.02,
    });
    this.wellMat.userData.shared = true;

    this.trimNormMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.52,
      metalness: 0.25,
    });
    this.trimNormMat.userData.shared = true;

    this.trimSatMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x10b981,
      emissiveIntensity: 0.72,
      roughness: 0.28,
      metalness: 0.12,
    });
    this.trimSatMat.userData.shared = true;

    this.trimConfMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xdc2626,
      emissiveIntensity: 0.65,
      roughness: 0.3,
      metalness: 0.12,
    });
    this.trimConfMat.userData.shared = true;

    this.buildDigitMaterials();
  }

  private buildDigitMaterials(): void {
    const toneStyles: Record<DigitTone, { fg: string; glow: string; emissive: number }> = {
      norm: { fg: "#1e293b", glow: "rgba(15, 23, 42, 0.08)", emissive: 0x000000 },
      conflict: { fg: "#991b1b", glow: "rgba(220, 38, 38, 0.32)", emissive: 0xdc2626 },
      solved: { fg: "#065f46", glow: "rgba(16, 185, 129, 0.28)", emissive: 0x10b981 },
    };

    for (let v = 1; v <= 9; v++) {
      for (const tone of ["norm", "conflict", "solved"] as const) {
        const style = toneStyles[tone];
        const tex = createHiDpiCanvasTexture(192, 192, (ctx, w, h) => {
          ctx.fillStyle = style.fg;
          ctx.font = "800 124px ui-sans-serif, system-ui, -apple-system, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.shadowColor = style.glow;
          ctx.shadowBlur = 8;
          ctx.fillText(String(v), w / 2, h / 2 + 5);
        });
        const mat = new THREE.MeshStandardMaterial({
          map: tex,
          transparent: true,
          roughness: 0.28,
          metalness: 0.05,
          depthWrite: false,
          emissive: style.emissive,
          emissiveMap: tone === "norm" ? null : tex,
          emissiveIntensity: tone === "norm" ? 0 : 0.28,
        });
        mat.userData.shared = true;
        this.digitMaterials.set(`${tone}:${v}`, mat);
      }
    }
  }

  private getClueFaceMaterial(
    down: number | null,
    across: number | null,
    downSat: boolean,
    acrossSat: boolean,
    downConf: boolean,
    acrossConf: boolean,
  ): THREE.MeshStandardMaterial {
    const dState = downConf ? "c" : downSat ? "s" : "n";
    const aState = acrossConf ? "c" : acrossSat ? "s" : "n";
    const key = `${down ?? "-"}|${across ?? "-"}|${dState}|${aState}`;
    const cached = this.clueMaterials.get(key);
    if (cached) return cached;

    const tex = createHiDpiCanvasTexture(256, 256, (ctx, w, h) => {
      // Bottom-left triangle (down clue half)
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(0, h);
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fillStyle =
        down === null
          ? "#162030"
          : downConf
            ? "#4c1d24"
            : downSat
              ? "#0f3d33"
              : "#1d293b";
      ctx.fill();

      // Top-right triangle (across clue half)
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(w, 0);
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fillStyle =
        across === null
          ? "#1a2436"
          : acrossConf
            ? "#55212a"
            : acrossSat
              ? "#13473b"
              : "#273549";
      ctx.fill();

      // Crisp diagonal split hairline
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(4, 4);
      ctx.lineTo(w - 4, h - 4);
      ctx.stroke();

      // Subtle inner inset border
      ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
      ctx.lineWidth = 5;
      ctx.strokeRect(3, 3, w - 6, h - 6);

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      if (down !== null) {
        ctx.fillStyle = downConf ? "#fca5a5" : downSat ? "#6ee7b7" : "#f1f5f9";
        ctx.font =
          down >= 10
            ? "800 72px ui-sans-serif, system-ui, -apple-system, sans-serif"
            : "800 78px ui-sans-serif, system-ui, -apple-system, sans-serif";
        ctx.fillText(String(down), w * 0.29, h * 0.74);
      }

      if (across !== null) {
        ctx.fillStyle = acrossConf ? "#fca5a5" : acrossSat ? "#6ee7b7" : "#f1f5f9";
        ctx.font =
          across >= 10
            ? "800 72px ui-sans-serif, system-ui, -apple-system, sans-serif"
            : "800 78px ui-sans-serif, system-ui, -apple-system, sans-serif";
        ctx.fillText(String(across), w * 0.71, h * 0.29);
      }
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.36,
      metalness: 0.14,
      emissive: downSat || acrossSat ? 0x059669 : 0x000000,
      emissiveIntensity: downSat && acrossSat ? 0.14 : downSat || acrossSat ? 0.08 : 0,
    });
    mat.userData.shared = true;
    this.clueMaterials.set(key, mat);
    return mat;
  }

  private cellWorldXZ(r: number, c: number): [number, number] {
    const x = (c - (this.cols - 1) * 0.5) * CELL_STEP;
    const z = (r - (this.rows - 1) * 0.5) * CELL_STEP;
    return [x, z];
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.cluesGroup);
    this.cluesGroup.clear();
    disposeObject3D(this.cellsGroup);
    this.cellsGroup.clear();

    this.clueVisuals = [];
    this.whiteVisuals = [];
    this.whiteByCoord.clear();

    const st = extractKakuroState(snapshot);
    this.rows = typeof st.rows === "number" && st.rows > 0 ? st.rows : 5;
    this.cols = typeof st.cols === "number" && st.cols > 0 ? st.cols : 5;
    this.boardSignature = buildKakuroSignature(snapshot);

    const boardW = this.cols * CELL_STEP;
    const boardD = this.rows * CELL_STEP;

    // Dark slate outer baseplate plinth
    const plinthMesh = new THREE.Mesh(
      createRoundedBoxGeometry(boardW + 0.86, 0.38, boardD + 0.86, 0.16, 2),
      new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        roughness: 0.74,
        metalness: 0.24,
      }),
    );
    plinthMesh.position.set(0, BOARD_BED_Y - 0.19, 0);
    plinthMesh.receiveShadow = true;
    this.staticGroup.add(plinthMesh);

    // Subtle brass-slate chamfer accent collar
    const collarMesh = new THREE.Mesh(
      createRoundedBoxGeometry(boardW + 0.34, 0.1, boardD + 0.34, 0.06, 1),
      new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        roughness: 0.58,
        metalness: 0.28,
      }),
    );
    collarMesh.position.set(0, BOARD_BED_Y - 0.02, 0);
    collarMesh.receiveShadow = true;
    this.staticGroup.add(collarMesh);

    const cells = Array.isArray(st.cells) ? st.cells : [];

    for (let r = 0; r < this.rows; r++) {
      const row = Array.isArray(cells[r]) ? cells[r] : [];
      for (let c = 0; c < this.cols; c++) {
        const spec = row[c] ?? null;
        const [wx, wz] = this.cellWorldXZ(r, c);

        if (spec === null) {
          // Recessed warm-white ceramic cell well
          const well = new THREE.Mesh(this.wellGeom!, this.wellMat!);
          well.position.set(wx, WELL_TOP_Y - 0.035, wz);
          well.receiveShadow = true;
          this.staticGroup.add(well);

          // Pop-up ceramic digit cap
          const capGroup = new THREE.Group();
          capGroup.position.set(wx, CAP_BASE_Y, wz);
          capGroup.visible = false;

          const capMat = new THREE.MeshStandardMaterial({
            color: this.colorCapNorm.getHex(),
            roughness: 0.32,
            metalness: 0.04,
          });
          const capMesh = new THREE.Mesh(this.capGeom!, capMat);
          capMesh.castShadow = true;
          capMesh.receiveShadow = true;
          capGroup.add(capMesh);

          const defaultDigitMat = this.digitMaterials.get("norm:1")!;
          const digitMesh = new THREE.Mesh(this.digitPlaneGeom!, defaultDigitMat);
          digitMesh.position.y = CAP_H * 0.5 + 0.004;
          capGroup.add(digitMesh);

          this.cellsGroup.add(capGroup);

          // Red conflict glow perimeter ring
          const conflictMat = new THREE.MeshStandardMaterial({
            color: 0xef4444,
            emissive: 0xdc2626,
            emissiveIntensity: 0.95,
            roughness: 0.25,
            transparent: true,
            opacity: 0.92,
            side: THREE.DoubleSide,
          });
          const conflictRing = new THREE.Mesh(this.conflictRingGeom!, conflictMat);
          conflictRing.position.set(wx, WELL_TOP_Y + 0.012, wz);
          conflictRing.visible = false;
          this.cellsGroup.add(conflictRing);

          const visual: WhiteCellVisual = {
            r,
            c,
            value: 0,
            inConflict: false,
            capGroup,
            capMesh,
            capMat,
            digitMesh,
            conflictRing,
            conflictMat,
            animKind: "none",
          };
          this.whiteVisuals.push(visual);
          this.whiteByCoord.set(keyRC(r, c), visual);
          continue;
        }

        const down = typeof spec.down === "number" ? spec.down : null;
        const across = typeof spec.across === "number" ? spec.across : null;

        if (down === null && across === null) {
          // Solid beveled dark wall block
          const wall = new THREE.Mesh(this.wallGeom!, this.wallMat!);
          wall.position.set(wx, BOARD_BED_Y + WALL_H * 0.5, wz);
          wall.castShadow = true;
          wall.receiveShadow = true;
          this.staticGroup.add(wall);
          continue;
        }

        // Diagonal-split beveled clue tile
        const body = new THREE.Mesh(this.clueBodyGeom!, this.clueBodyMat!);
        body.position.set(wx, BOARD_BED_Y + CLUE_H * 0.5, wz);
        body.castShadow = true;
        body.receiveShadow = true;
        this.cluesGroup.add(body);

        const faceMat = this.getClueFaceMaterial(
          down,
          across,
          false,
          false,
          false,
          false,
        );
        const faceMesh = new THREE.Mesh(this.clueFaceGeom!, faceMat);
        faceMesh.position.set(wx, BOARD_BED_Y + CLUE_H + 0.003, wz);
        this.cluesGroup.add(faceMesh);

        const groove = new THREE.Mesh(this.clueGrooveGeom!, this.grooveMat!);
        groove.position.set(wx, BOARD_BED_Y + CLUE_H + 0.002, wz);
        this.cluesGroup.add(groove);

        let acrossTrim: THREE.Mesh | null = null;
        if (across !== null) {
          acrossTrim = new THREE.Mesh(this.trimVGeom!, this.trimNormMat!);
          acrossTrim.position.set(wx + 0.445, BOARD_BED_Y + CLUE_H - 0.015, wz);
          this.cluesGroup.add(acrossTrim);
        }

        let downTrim: THREE.Mesh | null = null;
        if (down !== null) {
          downTrim = new THREE.Mesh(this.trimHGeom!, this.trimNormMat!);
          downTrim.position.set(wx, BOARD_BED_Y + CLUE_H - 0.015, wz + 0.445);
          this.cluesGroup.add(downTrim);
        }

        this.clueVisuals.push({
          r,
          c,
          down,
          across,
          faceMesh,
          acrossTrim,
          downTrim,
          downSat: false,
          acrossSat: false,
          downConf: false,
          acrossConf: false,
        });
      }
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = extractKakuroState(snapshot);
    const meta = (snapshot.meta ?? {}) as unknown as KakuroMeta;
    const hint = (snapshot.anim_hint ?? {}) as unknown as KakuroAnimHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildKakuroSignature(snapshot);
    const rebuilt = nextSig !== this.boardSignature || this.wallGeom === null;
    if (this.wallGeom === null) {
      this.initSharedAssets();
    }
    if (rebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = rebuilt || animateMs <= 0 || hint.type === "idle";

    // Index run satisfaction & conflict flags
    const runMap = new Map<string, KakuroRunStatus>();
    if (Array.isArray(st.satisfied_runs)) {
      for (const rs of st.satisfied_runs) {
        if (rs && typeof rs.r === "number" && typeof rs.c === "number") {
          runMap.set(keyRun(rs.dir, rs.r, rs.c), rs);
        }
      }
    }

    for (const cv of this.clueVisuals) {
      const dStatus = cv.down !== null ? runMap.get(keyRun("down", cv.r, cv.c)) : undefined;
      const aStatus =
        cv.across !== null ? runMap.get(keyRun("across", cv.r, cv.c)) : undefined;

      const dSat = Boolean(dStatus?.satisfied);
      const aSat = Boolean(aStatus?.satisfied);
      const dConf = Boolean(dStatus?.conflict);
      const aConf = Boolean(aStatus?.conflict);

      if (
        rebuilt ||
        dSat !== cv.downSat ||
        aSat !== cv.acrossSat ||
        dConf !== cv.downConf ||
        aConf !== cv.acrossConf
      ) {
        cv.downSat = dSat;
        cv.acrossSat = aSat;
        cv.downConf = dConf;
        cv.acrossConf = aConf;
        cv.faceMesh.material = this.getClueFaceMaterial(
          cv.down,
          cv.across,
          dSat,
          aSat,
          dConf,
          aConf,
        );
      }

      if (cv.acrossTrim) {
        cv.acrossTrim.material = aConf
          ? this.trimConfMat!
          : aSat
            ? this.trimSatMat!
            : this.trimNormMat!;
      }
      if (cv.downTrim) {
        cv.downTrim.material = dConf
          ? this.trimConfMat!
          : dSat
            ? this.trimSatMat!
            : this.trimNormMat!;
      }
    }

    // Index conflict white coordinates
    const conflictSet = new Set<string>();
    if (Array.isArray(st.conflicts)) {
      for (const pair of st.conflicts) {
        if (Array.isArray(pair) && pair.length >= 2) {
          conflictSet.add(keyRC(pair[0], pair[1]));
        }
      }
    }

    // Index animation deltas
    const deltaMap = new Map<string, KakuroCellDelta>();
    if (
      !snapInstant &&
      (hint.type === "set_cells" ||
        hint.type === "clear_board" ||
        hint.type === "solved") &&
      Array.isArray(hint.cells)
    ) {
      for (const d of hint.cells) {
        if (d && typeof d.r === "number" && typeof d.c === "number") {
          deltaMap.set(keyRC(d.r, d.c), d);
        }
      }
    }

    const grid = Array.isArray(st.grid) ? st.grid : [];
    for (const cell of this.whiteVisuals) {
      const rawVal = grid[cell.r]?.[cell.c];
      const nextVal =
        typeof rawVal === "number" && rawVal >= 1 && rawVal <= 9 ? rawVal : 0;
      const coordKey = keyRC(cell.r, cell.c);
      const delta = deltaMap.get(coordKey);
      const prevVal = typeof delta?.prev === "number" ? delta.prev : cell.value;
      const changed = nextVal !== cell.value;
      const inConflict = !this.solved && conflictSet.has(coordKey);

      cell.value = nextVal;
      cell.inConflict = inConflict;

      if (!snapInstant && (delta !== undefined || changed)) {
        if (nextVal > 0 && nextVal !== prevVal) {
          cell.animKind = "pop";
        } else if (nextVal === 0 && prevVal > 0) {
          cell.animKind = "shrink";
        } else {
          cell.animKind = "none";
        }
      } else {
        cell.animKind = "none";
      }

      if (nextVal > 0) {
        const tone: DigitTone = this.solved
          ? "solved"
          : inConflict
            ? "conflict"
            : "norm";
        const dMat = this.digitMaterials.get(`${tone}:${nextVal}`);
        if (dMat) {
          cell.digitMesh.material = dMat;
        }
      }

      if (this.solved) {
        cell.capMat.color.copy(this.colorCapSolvedA);
        cell.capMat.emissive.copy(this.colorEmissiveSolvedA);
        cell.capMat.emissiveIntensity = 0.22;
      } else if (inConflict) {
        cell.capMat.color.copy(this.colorCapConflict);
        cell.capMat.emissive.setHex(0xdc2626);
        cell.capMat.emissiveIntensity = 0.28;
      } else {
        cell.capMat.color.copy(this.colorCapNorm);
        cell.capMat.emissive.setHex(0x000000);
        cell.capMat.emissiveIntensity = 0;
      }

      cell.conflictRing.visible = inConflict;
      cell.capGroup.visible = nextVal > 0 || cell.animKind === "shrink";
    }

    this.animElapsed = 0;
    this.animDuration =
      !snapInstant && animateMs > 0 ? Math.max(0.06, animateMs / 1000) : 0;
    this.syncAnimation(this.animDuration === 0 ? 1 : 0);
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);
    const popOvershoot = t < 1 ? Math.sin(t * Math.PI) * 0.08 : 0;

    for (const cell of this.whiteVisuals) {
      if (cell.animKind === "pop") {
        cell.capGroup.visible = true;
        const sxz = lerp(0.56, 1.0, eased) + popOvershoot;
        const sy = lerp(0.12, 1.0, eased) + popOvershoot * 0.6;
        cell.capGroup.scale.set(sxz, sy, sxz);
        cell.capGroup.position.y =
          lerp(WELL_TOP_Y + 0.02, CAP_BASE_Y, eased) + popOvershoot * 0.45;
        if (t >= 1) cell.animKind = "none";
      } else if (cell.animKind === "shrink") {
        if (t >= 1) {
          cell.capGroup.visible = false;
          cell.capGroup.scale.set(1, 1, 1);
          cell.capGroup.position.y = CAP_BASE_Y;
          cell.animKind = "none";
        } else {
          cell.capGroup.visible = true;
          const s = lerp(1.0, 0.08, eased);
          cell.capGroup.scale.set(s, s, s);
          cell.capGroup.position.y = lerp(CAP_BASE_Y, WELL_TOP_Y + 0.01, eased);
        }
      } else {
        cell.capGroup.visible = cell.value > 0;
        cell.capGroup.scale.set(1, 1, 1);
        cell.capGroup.position.y = CAP_BASE_Y;
      }
    }
  }

  update(dt: number): void {
    if (!Number.isFinite(dt) || dt < 0) return;
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncAnimation(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.animDuration > 0) {
      return;
    }

    if (this.solved) {
      for (const cell of this.whiteVisuals) {
        if (cell.value <= 0) continue;
        const wave = 0.5 + 0.5 * Math.sin(this.clockSec * 3.1 - (cell.r + cell.c) * 0.42);
        this.tmpColor.lerpColors(this.colorCapSolvedA, this.colorCapSolvedB, wave);
        cell.capMat.color.copy(this.tmpColor);
        this.tmpColor.lerpColors(
          this.colorEmissiveSolvedA,
          this.colorEmissiveSolvedB,
          wave * 0.35,
        );
        cell.capMat.emissive.copy(this.tmpColor);
        cell.capMat.emissiveIntensity = 0.14 + 0.24 * wave;
        cell.capGroup.position.y = CAP_BASE_Y + 0.025 * wave;
      }
      return;
    }

    // Subtle red conflict glow pulse
    const pulse = 0.5 + 0.5 * Math.sin(this.clockSec * 5.2);
    for (const cell of this.whiteVisuals) {
      if (!cell.inConflict) continue;
      cell.conflictMat.emissiveIntensity = 0.55 + 0.65 * pulse;
      cell.conflictMat.opacity = 0.68 + 0.28 * pulse;
      if (cell.value > 0) {
        cell.capMat.emissiveIntensity = 0.18 + 0.22 * pulse;
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.staticGroup.clear();
    this.cluesGroup.clear();
    this.cellsGroup.clear();
    this.root.clear();

    this.wallGeom?.dispose();
    this.clueBodyGeom?.dispose();
    this.clueFaceGeom?.dispose();
    this.clueGrooveGeom?.dispose();
    this.trimHGeom?.dispose();
    this.trimVGeom?.dispose();
    this.wellGeom?.dispose();
    this.capGeom?.dispose();
    this.digitPlaneGeom?.dispose();
    this.conflictRingGeom?.dispose();

    this.wallMat?.dispose();
    this.clueBodyMat?.dispose();
    this.grooveMat?.dispose();
    this.wellMat?.dispose();
    this.trimNormMat?.dispose();
    this.trimSatMat?.dispose();
    this.trimConfMat?.dispose();

    this.wallGeom = null;
    this.clueBodyGeom = null;
    this.clueFaceGeom = null;
    this.clueGrooveGeom = null;
    this.trimHGeom = null;
    this.trimVGeom = null;
    this.wellGeom = null;
    this.capGeom = null;
    this.digitPlaneGeom = null;
    this.conflictRingGeom = null;

    this.wallMat = null;
    this.clueBodyMat = null;
    this.grooveMat = null;
    this.wellMat = null;
    this.trimNormMat = null;
    this.trimSatMat = null;
    this.trimConfMat = null;

    disposeSharedMaterialMap(this.clueMaterials);
    disposeSharedMaterialMap(this.digitMaterials);

    this.clueVisuals = [];
    this.whiteVisuals = [];
    this.whiteByCoord.clear();
    this.boardSignature = "";
    this.solved = false;
    this.animElapsed = 0;
    this.animDuration = 0;
  }
}

registerScene("kakuro", () => new KakuroSceneRenderer());
