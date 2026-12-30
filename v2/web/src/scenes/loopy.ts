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

export type LoopyEdgeState = "on" | "off" | "clear";

export interface LoopyState {
  rows: number;
  cols: number;
  clues: (number | null)[][];
  h_edges: LoopyEdgeState[][];
  v_edges: LoopyEdgeState[][];
  invalid_vertices: [number, number][];
  invalid_cells: [number, number][];
}

interface LoopyMeta {
  on_count?: number;
  clued_satisfied?: number;
  clued_total?: number;
  total_steps?: number;
  solved?: boolean;
}

interface LoopyHint {
  type?: string;
  edge_type?: "h" | "v";
  r?: number;
  c?: number;
  state?: LoopyEdgeState;
  prev_state?: LoopyEdgeState;
}

interface CluePillarVisual {
  r: number;
  c: number;
  clue: number;
  pillarMat: THREE.MeshStandardMaterial;
  digitMesh: THREE.Mesh;
}

interface EdgeVisual {
  key: string;
  orientation: "h" | "v";
  state: LoopyEdgeState;
  tubeMesh: THREE.Mesh;
  tubeMat: THREE.MeshStandardMaterial;
  offGroup: THREE.Group;
  isNewOn: boolean;
}

interface VertexVisual {
  vr: number;
  vc: number;
  sphereMesh: THREE.Mesh;
  mat: THREE.MeshStandardMaterial;
  errRing: THREE.Mesh;
  isInvalid: boolean;
  onDeg: number;
}

const SLAB_TOP_Y = 0.06;

export function buildLoopySignature(st: LoopyState): string {
  const cluesSig = (st.clues ?? [])
    .map((row) =>
      (row ?? []).map((v) => (v === null || v === undefined ? "." : String(v))).join(""),
    )
    .join("/");
  return `${st.rows || 5}x${st.cols || 5}|${cluesSig}`;
}

function keyRC(r: number, c: number): string {
  return `${r},${c}`;
}

export class LoopySceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private cluesGroup = new THREE.Group();
  private edgesGroup = new THREE.Group();
  private verticesGroup = new THREE.Group();

  private clueVisuals: CluePillarVisual[] = [];
  private hEdgeVisuals: EdgeVisual[][] = [];
  private vEdgeVisuals: EdgeVisual[][] = [];
  private vertexVisuals: VertexVisual[][] = [];

  private rows = 5;
  private cols = 5;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private pillarGeom: THREE.BufferGeometry | null = null;
  private digitPlaneGeom: THREE.BufferGeometry | null = null;
  private edgeTubeGeom: THREE.BufferGeometry | null = null;
  private offBarGeom: THREE.BufferGeometry | null = null;
  private vertexGeom: THREE.BufferGeometry | null = null;
  private errRingGeom: THREE.BufferGeometry | null = null;

  private offMat: THREE.MeshStandardMaterial | null = null;
  private errRingMat: THREE.MeshStandardMaterial | null = null;
  private clueDigitMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as LoopyState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    setupStudioLighting(scene, {
      backgroundHex: 0x090f1d,
      keyPosition: [span * 0.9, span * 1.45, span * 1.0],
      shadowExtent: span * 0.85,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.cluesGroup);
    this.root.add(this.edgesGroup);
    this.root.add(this.verticesGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as LoopyState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    return {
      position: [0, span * 1.18 + 0.7, span * 0.84 + 0.5],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.pillarGeom = createRoundedBoxGeometry(0.66, 0.16, 0.66, 0.05, 2);
    this.pillarGeom.userData.shared = true;

    this.digitPlaneGeom = new THREE.PlaneGeometry(0.54, 0.54);
    this.digitPlaneGeom.userData.shared = true;

    this.edgeTubeGeom = new THREE.CylinderGeometry(0.055, 0.055, 0.88, 12);
    this.edgeTubeGeom.userData.shared = true;

    this.offBarGeom = new THREE.BoxGeometry(0.24, 0.03, 0.045);
    this.offBarGeom.userData.shared = true;

    this.vertexGeom = new THREE.SphereGeometry(0.088, 14, 10);
    this.vertexGeom.userData.shared = true;

    this.errRingGeom = new THREE.TorusGeometry(0.16, 0.024, 8, 20);
    this.errRingGeom.rotateX(Math.PI / 2);
    this.errRingGeom.userData.shared = true;

    this.offMat = new THREE.MeshStandardMaterial({
      color: 0xb45309,
      emissive: 0x92400e,
      emissiveIntensity: 0.45,
      roughness: 0.38,
    });
    this.offMat.userData.shared = true;

    this.errRingMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 1.0,
      roughness: 0.2,
    });
    this.errRingMat.userData.shared = true;
  }

  private getClueDigitMaterial(
    clue: number,
    status: "normal" | "satisfied" | "invalid",
  ): THREE.MeshStandardMaterial {
    const key = `${clue}:${status}`;
    const existing = this.clueDigitMaterials.get(key);
    if (existing) return existing;

    let fg = "#e2e8f0";
    let emissive = 0x38bdf8;
    let emissiveInt = 0.2;
    if (status === "satisfied") {
      fg = "#6ee7b7";
      emissive = 0x10b981;
      emissiveInt = 0.65;
    } else if (status === "invalid") {
      fg = "#fecaca";
      emissive = 0xef4444;
      emissiveInt = 0.85;
    }

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = fg;
      ctx.font = "800 84px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(clue), w / 2, h / 2 + 4);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive,
      emissiveMap: tex,
      emissiveIntensity: emissiveInt,
      transparent: true,
      roughness: 0.25,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.clueDigitMaterials.set(key, mat);
    return mat;
  }

  private vertexWorldXZ(vr: number, vc: number): [number, number] {
    return [vc - this.cols / 2, vr - this.rows / 2];
  }

  private cellWorldXZ(r: number, c: number): [number, number] {
    return [c + 0.5 - this.cols / 2, r + 0.5 - this.rows / 2];
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.cluesGroup);
    this.cluesGroup.clear();
    disposeObject3D(this.edgesGroup);
    this.edgesGroup.clear();
    disposeObject3D(this.verticesGroup);
    this.verticesGroup.clear();

    this.clueVisuals = [];
    this.hEdgeVisuals = [];
    this.vEdgeVisuals = [];
    this.vertexVisuals = [];

    const st = snapshot.state as unknown as LoopyState;
    this.rows = Math.max(1, st.rows || 5);
    this.cols = Math.max(1, st.cols || 5);
    this.boardSignature = buildLoopySignature(st);

    // Architectural dark-graphite base plinth
    const plinth = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 1.2, 0.26, this.rows + 1.2, 0.14, 2),
      new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        roughness: 0.72,
        metalness: 0.24,
      }),
    );
    plinth.position.y = -0.1;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    // Subtle inlaid grid cells on base slab
    const padGeom = createRoundedBoxGeometry(0.92, 0.04, 0.92, 0.03, 1);
    const padMatA = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.65 });
    const padMatB = new THREE.MeshStandardMaterial({ color: 0x172133, roughness: 0.65 });

    const clues = st.clues ?? [];
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.cellWorldXZ(r, c);
        const pad = new THREE.Mesh(padGeom, (r + c) % 2 === 0 ? padMatA : padMatB);
        pad.position.set(wx, 0.03, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);

        const clue = clues[r]?.[c];
        if (clue !== null && clue !== undefined) {
          const pillarMat = new THREE.MeshStandardMaterial({
            color: 0x334155,
            emissive: 0x0f172a,
            emissiveIntensity: 0.15,
            roughness: 0.28,
            metalness: 0.22,
          });
          const pillar = new THREE.Mesh(this.pillarGeom!, pillarMat);
          pillar.position.set(wx, SLAB_TOP_Y + 0.08, wz);
          pillar.castShadow = true;
          pillar.receiveShadow = true;
          this.cluesGroup.add(pillar);

          const digitMesh = new THREE.Mesh(
            this.digitPlaneGeom!,
            this.getClueDigitMaterial(clue, "normal"),
          );
          digitMesh.rotation.x = -Math.PI / 2;
          digitMesh.position.set(wx, SLAB_TOP_Y + 0.165, wz);
          this.cluesGroup.add(digitMesh);

          this.clueVisuals.push({
            r,
            c,
            clue,
            pillarMat,
            digitMesh,
          });
        }
      }
    }

    // Horizontal edges (rows + 1) x cols
    for (let r = 0; r <= this.rows; r++) {
      const rowList: EdgeVisual[] = [];
      for (let c = 0; c < this.cols; c++) {
        const wx = c + 0.5 - this.cols / 2;
        const wz = r - this.rows / 2;
        rowList.push(this.createEdgeVisual(`h:${r},${c}`, "h", wx, wz));
      }
      this.hEdgeVisuals.push(rowList);
    }

    // Vertical edges rows x (cols + 1)
    for (let r = 0; r < this.rows; r++) {
      const rowList: EdgeVisual[] = [];
      for (let c = 0; c <= this.cols; c++) {
        const wx = c - this.cols / 2;
        const wz = r + 0.5 - this.rows / 2;
        rowList.push(this.createEdgeVisual(`v:${r},${c}`, "v", wx, wz));
      }
      this.vEdgeVisuals.push(rowList);
    }

    // Vertex nodes (rows + 1) x (cols + 1)
    for (let vr = 0; vr <= this.rows; vr++) {
      const rowList: VertexVisual[] = [];
      for (let vc = 0; vc <= this.cols; vc++) {
        const [wx, wz] = this.vertexWorldXZ(vr, vc);
        const mat = new THREE.MeshStandardMaterial({
          color: 0x475569,
          emissive: 0x000000,
          emissiveIntensity: 0,
          roughness: 0.25,
          metalness: 0.65,
        });
        const sphereMesh = new THREE.Mesh(this.vertexGeom!, mat);
        sphereMesh.position.set(wx, SLAB_TOP_Y + 0.06, wz);
        sphereMesh.castShadow = true;
        this.verticesGroup.add(sphereMesh);

        const errRing = new THREE.Mesh(this.errRingGeom!, this.errRingMat!);
        errRing.position.set(wx, SLAB_TOP_Y + 0.03, wz);
        errRing.visible = false;
        this.verticesGroup.add(errRing);

        rowList.push({
          vr,
          vc,
          sphereMesh,
          mat,
          errRing,
          isInvalid: false,
          onDeg: 0,
        });
      }
      this.vertexVisuals.push(rowList);
    }
  }

  private createEdgeVisual(
    key: string,
    orientation: "h" | "v",
    wx: number,
    wz: number,
  ): EdgeVisual {
    const tubeMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.85,
      roughness: 0.16,
      metalness: 0.25,
    });
    const tubeMesh = new THREE.Mesh(this.edgeTubeGeom!, tubeMat);
    tubeMesh.position.set(wx, SLAB_TOP_Y + 0.06, wz);
    if (orientation === "h") {
      tubeMesh.rotation.z = Math.PI / 2;
    } else {
      tubeMesh.rotation.x = Math.PI / 2;
    }
    tubeMesh.castShadow = true;
    tubeMesh.visible = false;
    this.edgesGroup.add(tubeMesh);

    const offGroup = new THREE.Group();
    offGroup.position.set(wx, SLAB_TOP_Y + 0.025, wz);
    const barA = new THREE.Mesh(this.offBarGeom!, this.offMat!);
    barA.rotation.y = Math.PI / 4;
    offGroup.add(barA);
    const barB = new THREE.Mesh(this.offBarGeom!, this.offMat!);
    barB.rotation.y = -Math.PI / 4;
    offGroup.add(barB);
    offGroup.visible = false;
    this.edgesGroup.add(offGroup);

    return {
      key,
      orientation,
      state: "clear",
      tubeMesh,
      tubeMat,
      offGroup,
      isNewOn: false,
    };
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as LoopyState;
    const meta = (snapshot.meta ?? {}) as LoopyMeta;
    const hint = (snapshot.anim_hint ?? {}) as LoopyHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildLoopySignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.vertexVisuals.length === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    const hEdges = st.h_edges ?? [];
    const vEdges = st.v_edges ?? [];

    // Update horizontal & vertical edge visuals
    for (let r = 0; r <= this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const ev = this.hEdgeVisuals[r][c];
        const nextSt = (hEdges[r]?.[c] ?? "clear") as LoopyEdgeState;
        ev.isNewOn = !snapInstant && ev.state !== "on" && nextSt === "on";
        ev.state = nextSt;
        ev.tubeMesh.visible = nextSt === "on";
        ev.offGroup.visible = nextSt === "off";
        if (nextSt === "on") {
          ev.tubeMat.color.setHex(this.solved ? 0xfbbf24 : 0x38bdf8);
          ev.tubeMat.emissive.setHex(this.solved ? 0x38bdf8 : 0x0ea5e9);
        }
        ev.tubeMat.emissiveIntensity = 0.85;
      }
    }
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c <= this.cols; c++) {
        const ev = this.vEdgeVisuals[r][c];
        const nextSt = (vEdges[r]?.[c] ?? "clear") as LoopyEdgeState;
        ev.isNewOn = !snapInstant && ev.state !== "on" && nextSt === "on";
        ev.state = nextSt;
        ev.tubeMesh.visible = nextSt === "on";
        ev.offGroup.visible = nextSt === "off";
        if (nextSt === "on") {
          ev.tubeMat.color.setHex(this.solved ? 0xfbbf24 : 0x38bdf8);
          ev.tubeMat.emissive.setHex(this.solved ? 0x38bdf8 : 0x0ea5e9);
        }
        ev.tubeMat.emissiveIntensity = 0.85;
      }
    }

    // Update clued cell pillars
    const invalidCellSet = new Set(
      (st.invalid_cells ?? []).map(([r, c]) => keyRC(r, c)),
    );
    for (const cv of this.clueVisuals) {
      const isInvalid = invalidCellSet.has(keyRC(cv.r, cv.c));
      let onCnt = 0;
      if (hEdges[cv.r]?.[cv.c] === "on") onCnt++;
      if (hEdges[cv.r + 1]?.[cv.c] === "on") onCnt++;
      if (vEdges[cv.r]?.[cv.c] === "on") onCnt++;
      if (vEdges[cv.r]?.[cv.c + 1] === "on") onCnt++;

      if (isInvalid) {
        cv.pillarMat.color.setHex(0x7f1d1d);
        cv.pillarMat.emissive.setHex(0xef4444);
        cv.pillarMat.emissiveIntensity = 0.55;
        cv.digitMesh.material = this.getClueDigitMaterial(cv.clue, "invalid");
      } else if (onCnt === cv.clue) {
        cv.pillarMat.color.setHex(0x064e3b);
        cv.pillarMat.emissive.setHex(0x10b981);
        cv.pillarMat.emissiveIntensity = 0.4;
        cv.digitMesh.material = this.getClueDigitMaterial(cv.clue, "satisfied");
      } else {
        cv.pillarMat.color.setHex(0x334155);
        cv.pillarMat.emissive.setHex(0x0f172a);
        cv.pillarMat.emissiveIntensity = 0.15;
        cv.digitMesh.material = this.getClueDigitMaterial(cv.clue, "normal");
      }
    }

    // Update vertex nodes & invalid_vertices warning pulses
    const invalidVertSet = new Set(
      (st.invalid_vertices ?? []).map(([vr, vc]) => keyRC(vr, vc)),
    );
    for (let vr = 0; vr <= this.rows; vr++) {
      for (let vc = 0; vc <= this.cols; vc++) {
        const vv = this.vertexVisuals[vr][vc];
        let onDeg = 0;
        if (vc > 0 && hEdges[vr]?.[vc - 1] === "on") onDeg++;
        if (vc < this.cols && hEdges[vr]?.[vc] === "on") onDeg++;
        if (vr > 0 && vEdges[vr - 1]?.[vc] === "on") onDeg++;
        if (vr < this.rows && vEdges[vr]?.[vc] === "on") onDeg++;

        const isInvalid = invalidVertSet.has(keyRC(vr, vc));
        vv.isInvalid = isInvalid;
        vv.onDeg = onDeg;
        vv.errRing.visible = isInvalid;
        if (!isInvalid) {
          vv.errRing.scale.set(1, 1, 1);
        }

        if (isInvalid) {
          vv.mat.color.setHex(0xef4444);
          vv.mat.emissive.setHex(0xef4444);
          vv.mat.emissiveIntensity = 0.95;
        } else if (onDeg > 0) {
          vv.mat.color.setHex(this.solved ? 0xfbbf24 : 0x7dd3fc);
          vv.mat.emissive.setHex(this.solved ? 0xf59e0b : 0x38bdf8);
          vv.mat.emissiveIntensity = 0.72;
        } else {
          vv.mat.color.setHex(0x475569);
          vv.mat.emissive.setHex(0x000000);
          vv.mat.emissiveIntensity = 0;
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
    const eased = easeOutCubic(t);
    const applyEdge = (ev: EdgeVisual): void => {
      if (ev.isNewOn && t < 1) {
        const lenScale = lerp(0.08, 1.0, eased);
        ev.tubeMesh.scale.set(1.25, lenScale, 1.25);
      } else {
        ev.tubeMesh.scale.set(1, 1, 1);
      }
    };
    for (const row of this.hEdgeVisuals) {
      for (const ev of row) applyEdge(ev);
    }
    for (const row of this.vEdgeVisuals) {
      for (const ev of row) applyEdge(ev);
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

    // Crimson pulse on invalid vertices
    const pulse = 0.55 + 0.45 * Math.sin(this.clockSec * 5.6);
    for (const row of this.vertexVisuals) {
      for (const vv of row) {
        if (vv.isInvalid) {
          vv.mat.emissiveIntensity = 0.65 + 0.5 * pulse;
          const s = 0.88 + 0.35 * pulse;
          vv.errRing.scale.set(s, 1, s);
        } else if (this.solved && vv.onDeg > 0) {
          vv.mat.emissiveIntensity = 0.6 + 0.4 * Math.sin(this.clockSec * 3.8 + vv.vr + vv.vc);
        }
      }
    }

    // Golden-cyan victory shimmer along solved loop edges
    if (this.solved) {
      const updateSolvedEdge = (ev: EdgeVisual, phase: number): void => {
        if (ev.state === "on") {
          ev.tubeMat.emissiveIntensity = 0.65 + 0.45 * Math.sin(this.clockSec * 4.2 + phase);
        }
      };
      this.hEdgeVisuals.forEach((row, r) =>
        row.forEach((ev, c) => updateSolvedEdge(ev, r * 0.45 + c * 0.35)),
      );
      this.vEdgeVisuals.forEach((row, r) =>
        row.forEach((ev, c) => updateSolvedEdge(ev, r * 0.45 + c * 0.35 + 0.2)),
      );
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.pillarGeom?.dispose();
    this.digitPlaneGeom?.dispose();
    this.edgeTubeGeom?.dispose();
    this.offBarGeom?.dispose();
    this.vertexGeom?.dispose();
    this.errRingGeom?.dispose();

    this.offMat?.dispose();
    this.errRingMat?.dispose();

    this.pillarGeom = null;
    this.digitPlaneGeom = null;
    this.edgeTubeGeom = null;
    this.offBarGeom = null;
    this.vertexGeom = null;
    this.errRingGeom = null;
    this.offMat = null;
    this.errRingMat = null;

    disposeSharedMaterialMap(this.clueDigitMaterials);
    this.clueVisuals = [];
    this.hEdgeVisuals = [];
    this.vEdgeVisuals = [];
    this.vertexVisuals = [];
  }
}

registerScene("loopy", () => new LoopySceneRenderer());
