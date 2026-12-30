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

export interface DominosaPlacedTile {
  r1: number;
  c1: number;
  r2: number;
  c2: number;
  pair: [number, number];
  duplicate: boolean;
}

export interface DominosaState {
  rows: number;
  cols: number;
  max_pip: number;
  grid: number[][];
  dominoes: DominosaPlacedTile[];
  duplicate_pairs: [number, number][];
}

interface DominosaMeta {
  placed_count?: number;
  total_dominoes?: number;
  total_steps?: number;
  solved?: boolean;
}

interface DominosaHint {
  type?: string;
  r1?: number;
  c1?: number;
  r2?: number;
  c2?: number;
  pair?: [number, number];
  duplicate?: boolean;
}

interface DominoVisual {
  key: string;
  group: THREE.Group;
  bodyMat: THREE.MeshPhysicalMaterial;
  rimMat: THREE.MeshStandardMaterial | null;
  duplicate: boolean;
  isNew: boolean;
  baseY: number;
}

const TRAY_TOP_Y = 0.04;
const DOMINO_H = 0.2;
const DOMINO_BASE_Y = TRAY_TOP_Y + DOMINO_H * 0.5 + 0.01;

export function buildDominosaSignature(st: DominosaState): string {
  const gridSig = (st.grid ?? [])
    .map((row) => (row ?? []).join(","))
    .join(";");
  return `${st.rows || 4}x${st.cols || 5}|n:${st.max_pip ?? 3}|${gridSig}`;
}

function dominoKey(r1: number, c1: number, r2: number, c2: number): string {
  return `${r1},${c1}-${r2},${c2}`;
}

export class DominosaSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private dominoesGroup = new THREE.Group();

  private dominoVisuals: DominoVisual[] = [];
  private prevKeys = new Set<string>();

  private rows = 4;
  private cols = 5;
  private gridData: number[][] = [];
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private basePipPlaneGeom: THREE.BufferGeometry | null = null;
  private tilePipPlaneGeom: THREE.BufferGeometry | null = null;
  private hDominoGeom: THREE.BufferGeometry | null = null;
  private vDominoGeom: THREE.BufferGeometry | null = null;
  private hDividerGeom: THREE.BufferGeometry | null = null;
  private vDividerGeom: THREE.BufferGeometry | null = null;
  private hWarnRimGeom: THREE.BufferGeometry | null = null;
  private vWarnRimGeom: THREE.BufferGeometry | null = null;

  private dividerMat: THREE.MeshStandardMaterial | null = null;
  private engravedMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private tilePipMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as DominosaState;
    const span = Math.max(5, st.rows || 4, st.cols || 5);
    setupStudioLighting(scene, {
      backgroundHex: 0x120d0a,
      keyPosition: [span * 0.9, span * 1.45, span * 1.0],
      shadowExtent: span * 0.88,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.dominoesGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as DominosaState;
    const span = Math.max(5, st.rows || 4, st.cols || 5);
    return {
      position: [0, span * 1.15 + 0.7, span * 0.85 + 0.5],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.basePipPlaneGeom = new THREE.PlaneGeometry(0.68, 0.68);
    this.basePipPlaneGeom.userData.shared = true;

    this.tilePipPlaneGeom = new THREE.PlaneGeometry(0.66, 0.66);
    this.tilePipPlaneGeom.userData.shared = true;

    this.hDominoGeom = createRoundedBoxGeometry(1.88, DOMINO_H, 0.88, 0.06, 2);
    this.hDominoGeom.userData.shared = true;

    this.vDominoGeom = createRoundedBoxGeometry(0.88, DOMINO_H, 1.88, 0.06, 2);
    this.vDominoGeom.userData.shared = true;

    this.hDividerGeom = createRoundedBoxGeometry(0.05, 0.03, 0.72, 0.01, 1);
    this.hDividerGeom.userData.shared = true;

    this.vDividerGeom = createRoundedBoxGeometry(0.72, 0.03, 0.05, 0.01, 1);
    this.vDividerGeom.userData.shared = true;

    this.hWarnRimGeom = createRoundedBoxGeometry(1.98, 0.08, 0.98, 0.06, 1);
    this.hWarnRimGeom.userData.shared = true;

    this.vWarnRimGeom = createRoundedBoxGeometry(0.98, 0.08, 1.98, 0.06, 1);
    this.vWarnRimGeom.userData.shared = true;

    this.dividerMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.25,
      metalness: 0.82,
    });
    this.dividerMat.userData.shared = true;
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private getEngravedMaterial(val: number): THREE.MeshStandardMaterial {
    const key = `engraved:${val}`;
    const existing = this.engravedMaterials.get(key);
    if (existing) return existing;

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = "#e6c79c";
      ctx.font = "700 78px ui-serif, Georgia, Cambria, serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(val), w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.55,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.engravedMaterials.set(key, mat);
    return mat;
  }

  private getTilePipMaterial(
    val: number,
    variant: "normal" | "duplicate" | "solved",
  ): THREE.MeshStandardMaterial {
    const key = `${val}:${variant}`;
    const existing = this.tilePipMaterials.get(key);
    if (existing) return existing;

    let fg = "#1e293b";
    if (variant === "duplicate") fg = "#991b1b";
    else if (variant === "solved") fg = "#065f46";

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = fg;
      ctx.font = "800 76px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(val), w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.28,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.tilePipMaterials.set(key, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.dominoesGroup);
    this.dominoesGroup.clear();
    this.dominoVisuals = [];
    this.prevKeys.clear();

    const st = snapshot.state as unknown as DominosaState;
    this.rows = Math.max(2, st.rows || 4);
    this.cols = Math.max(2, st.cols || 5);
    this.gridData = (st.grid ?? []).map((row) => [...row]);
    this.boardSignature = buildDominosaSignature(st);

    // Rich walnut tray outer frame
    const trayOuter = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.9, 0.34, this.rows + 0.9, 0.14, 2),
      new THREE.MeshStandardMaterial({
        color: 0x3b2114,
        roughness: 0.56,
        metalness: 0.08,
      }),
    );
    trayOuter.position.y = -0.14;
    trayOuter.receiveShadow = true;
    this.staticGroup.add(trayOuter);

    // Recessed walnut bed
    const bed = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.24, 0.1, this.rows + 0.24, 0.06, 2),
      new THREE.MeshStandardMaterial({
        color: 0x24130a,
        roughness: 0.72,
        metalness: 0.05,
      }),
    );
    bed.position.y = -0.02;
    bed.receiveShadow = true;
    this.staticGroup.add(bed);

    // Engraved cell pockets showing grid pip values 0..N
    const padGeom = createRoundedBoxGeometry(0.92, 0.04, 0.92, 0.03, 1);
    const padMatA = new THREE.MeshStandardMaterial({ color: 0x341c10, roughness: 0.68 });
    const padMatB = new THREE.MeshStandardMaterial({ color: 0x2c170d, roughness: 0.68 });

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.gridToWorld(r, c);
        const pad = new THREE.Mesh(padGeom, (r + c) % 2 === 0 ? padMatA : padMatB);
        pad.position.set(wx, TRAY_TOP_Y - 0.015, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);

        const val = this.gridData[r]?.[c] ?? 0;
        const pipMesh = new THREE.Mesh(
          this.basePipPlaneGeom!,
          this.getEngravedMaterial(val),
        );
        pipMesh.rotation.x = -Math.PI / 2;
        pipMesh.position.set(wx, TRAY_TOP_Y + 0.008, wz);
        this.staticGroup.add(pipMesh);
      }
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as DominosaState;
    const meta = (snapshot.meta ?? {}) as DominosaMeta;
    const hint = (snapshot.anim_hint ?? {}) as DominosaHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildDominosaSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.gridData.length !== this.rows;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    disposeObject3D(this.dominoesGroup);
    this.dominoesGroup.clear();
    this.dominoVisuals = [];

    const nextKeys = new Set<string>();
    for (const dom of st.dominoes ?? []) {
      const k = dominoKey(dom.r1, dom.c1, dom.r2, dom.c2);
      nextKeys.add(k);
      const isNew = !snapInstant && !this.prevKeys.has(k);
      const vis = this.createDominoVisual(dom, isNew);
      this.dominoesGroup.add(vis.group);
      this.dominoVisuals.push(vis);
    }
    this.prevKeys = nextKeys;

    this.animElapsed = 0;
    this.animDuration = !snapInstant && animateMs > 0 ? Math.max(0.06, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private createDominoVisual(
    dom: DominosaPlacedTile,
    isNew: boolean,
  ): DominoVisual {
    const [x1, z1] = this.gridToWorld(dom.r1, dom.c1);
    const [x2, z2] = this.gridToWorld(dom.r2, dom.c2);
    const cx = (x1 + x2) * 0.5;
    const cz = (z1 + z2) * 0.5;
    const isHorizontal = dom.r1 === dom.r2;

    const grp = new THREE.Group();
    grp.position.set(cx, DOMINO_BASE_Y, cz);

    const bodyMat = new THREE.MeshPhysicalMaterial({
      color: dom.duplicate ? 0xfef2f2 : this.solved ? 0xecfdf5 : 0xf5f0e6,
      emissive: dom.duplicate ? 0x991b1b : this.solved ? 0x10b981 : 0x000000,
      emissiveIntensity: dom.duplicate ? 0.25 : this.solved ? 0.16 : 0,
      roughness: 0.18,
      metalness: 0.04,
      clearcoat: 0.72,
      clearcoatRoughness: 0.15,
    });

    const body = new THREE.Mesh(
      isHorizontal ? this.hDominoGeom! : this.vDominoGeom!,
      bodyMat,
    );
    body.castShadow = true;
    body.receiveShadow = true;
    grp.add(body);

    // Center metal divider bar
    const divider = new THREE.Mesh(
      isHorizontal ? this.hDividerGeom! : this.vDividerGeom!,
      this.dividerMat!,
    );
    divider.position.y = DOMINO_H * 0.5 + 0.008;
    grp.add(divider);

    // Pip numerals on each half matching (r1, c1) and (r2, c2)
    const variant: "normal" | "duplicate" | "solved" = dom.duplicate
      ? "duplicate"
      : this.solved
        ? "solved"
        : "normal";

    const v1 = this.gridData[dom.r1]?.[dom.c1] ?? dom.pair[0];
    const pip1 = new THREE.Mesh(
      this.tilePipPlaneGeom!,
      this.getTilePipMaterial(v1, variant),
    );
    pip1.rotation.x = -Math.PI / 2;
    pip1.position.set(x1 - cx, DOMINO_H * 0.5 + 0.008, z1 - cz);
    grp.add(pip1);

    const v2 = this.gridData[dom.r2]?.[dom.c2] ?? dom.pair[1];
    const pip2 = new THREE.Mesh(
      this.tilePipPlaneGeom!,
      this.getTilePipMaterial(v2, variant),
    );
    pip2.rotation.x = -Math.PI / 2;
    pip2.position.set(x2 - cx, DOMINO_H * 0.5 + 0.008, z2 - cz);
    grp.add(pip2);

    // Glowing amber/crimson warning rim when duplicate === true
    let rimMat: THREE.MeshStandardMaterial | null = null;
    if (dom.duplicate) {
      rimMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xef4444,
        emissiveIntensity: 0.9,
        roughness: 0.24,
        transparent: true,
        opacity: 0.85,
      });
      const rim = new THREE.Mesh(
        isHorizontal ? this.hWarnRimGeom! : this.vWarnRimGeom!,
        rimMat,
      );
      rim.position.y = -0.05;
      grp.add(rim);
    }

    return {
      key: dominoKey(dom.r1, dom.c1, dom.r2, dom.c2),
      group: grp,
      bodyMat,
      rimMat,
      duplicate: dom.duplicate,
      isNew,
      baseY: DOMINO_BASE_Y,
    };
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);
    for (const vis of this.dominoVisuals) {
      if (vis.isNew && t < 1) {
        vis.group.position.y = lerp(vis.baseY + 0.58, vis.baseY, eased);
        const s = lerp(0.84, 1.0, eased);
        vis.group.scale.set(s, s, s);
      } else {
        vis.group.position.y = vis.baseY;
        vis.group.scale.set(1, 1, 1);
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

    // Pulse duplicate warning rims
    const warnPulse = 0.55 + 0.45 * Math.sin(this.clockSec * 5.2);
    for (const vis of this.dominoVisuals) {
      if (vis.duplicate && vis.rimMat) {
        vis.rimMat.emissiveIntensity = 0.6 + 0.55 * warnPulse;
        vis.bodyMat.emissiveIntensity = 0.16 + 0.18 * warnPulse;
      } else if (this.solved && this.animDuration === 0) {
        vis.bodyMat.emissiveIntensity = 0.14 + 0.12 * Math.sin(this.clockSec * 3.4);
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.basePipPlaneGeom?.dispose();
    this.tilePipPlaneGeom?.dispose();
    this.hDominoGeom?.dispose();
    this.vDominoGeom?.dispose();
    this.hDividerGeom?.dispose();
    this.vDividerGeom?.dispose();
    this.hWarnRimGeom?.dispose();
    this.vWarnRimGeom?.dispose();
    this.dividerMat?.dispose();

    this.basePipPlaneGeom = null;
    this.tilePipPlaneGeom = null;
    this.hDominoGeom = null;
    this.vDominoGeom = null;
    this.hDividerGeom = null;
    this.vDividerGeom = null;
    this.hWarnRimGeom = null;
    this.vWarnRimGeom = null;
    this.dividerMat = null;

    disposeSharedMaterialMap(this.engravedMaterials);
    disposeSharedMaterialMap(this.tilePipMaterials);
    this.dominoVisuals = [];
  }
}

registerScene("dominosa", () => new DominosaSceneRenderer());
