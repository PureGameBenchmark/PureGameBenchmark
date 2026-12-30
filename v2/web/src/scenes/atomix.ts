import * as THREE from "three";
import {
  clamp,
  createRoundedBoxGeometry,
  disposeObject3D,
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

interface AtomixPiece {
  id: string;
  kind: string;
  bonds: string;
  r: number;
  c: number;
}

interface AtomixTargetNode {
  kind: string;
  bonds: string;
  dr: number;
  dc: number;
}

interface AtomixState {
  rows: number;
  cols: number;
  walls: string[];
  pieces: AtomixPiece[];
  target: AtomixTargetNode[];
  matched_count?: number;
  total_pieces?: number;
}

interface AtomixMeta {
  chances_used?: number;
  max_chances?: number;
  steps_in_chance?: number;
  total_steps?: number;
  solved?: boolean;
}

interface AtomixSlideStep {
  id?: string;
  from?: [number, number];
  to?: [number, number];
}

interface AtomixAnimHint {
  type?: string;
  reason?: string;
  path?: AtomixSlideStep[];
}

interface PieceVisual {
  id: string;
  kind: string;
  bonds: string;
  group: THREE.Group;
  sphereMat: THREE.MeshStandardMaterial;
  fromX: number;
  fromZ: number;
  toX: number;
  toZ: number;
  animating: boolean;
}

const KIND_COLORS: Record<string, { color: number; emissive: number }> = {
  A: { color: 0xfb7185, emissive: 0x4c0519 }, // coral
  B: { color: 0x38bdf8, emissive: 0x082f49 }, // cyan
  C: { color: 0xfbbf24, emissive: 0x451a03 }, // amber
  D: { color: 0x34d399, emissive: 0x064e3b }, // emerald
};

const BOND_DIRS: Record<string, { dx: number; dz: number; rx: number; rz: number }> = {
  N: { dx: 0, dz: -1, rx: Math.PI * 0.5, rz: 0 },
  S: { dx: 0, dz: 1, rx: Math.PI * 0.5, rz: 0 },
  E: { dx: 1, dz: 0, rx: 0, rz: Math.PI * 0.5 },
  W: { dx: -1, dz: 0, rx: 0, rz: Math.PI * 0.5 },
};

const FLOOR_TOP_Y = 0.08;
const PIECE_CENTER_Y = FLOOR_TOP_Y + 0.34;
const SPHERE_RADIUS = 0.27;
const BOND_STUB_LEN = 0.24;
const BOND_STUB_RADIUS = 0.065;
const PLAQUE_W = 2.5;
const PLAQUE_H = 2.2;
const PLAQUE_GAP = 0.75;
const PLAQUE_TRIM_PAD = 0.05;

/**
 * Deterministic structural signature for immutable atomix board layout and target pattern.
 */
export function buildAtomixSignature(snapshot: Snapshot): string {
  const st = (snapshot.state ?? {}) as unknown as Partial<AtomixState>;
  const rows = Math.max(1, Number(st.rows) || 7);
  const cols = Math.max(1, Number(st.cols) || 7);
  const walls = Array.isArray(st.walls) ? st.walls.join("/") : "";
  const target = (Array.isArray(st.target) ? st.target : [])
    .map((t) => `${t.dr},${t.dc},${t.kind},${t.bonds}`)
    .sort()
    .join(";");
  return `${rows}x${cols}|w:${walls}|t:${target}`;
}

export class AtomixSceneRenderer implements GameSceneRenderer {
  private sceneRef: THREE.Scene | null = null;
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private piecesGroup = new THREE.Group();
  private plaqueGroup = new THREE.Group();
  private plaqueTrimMat: THREE.MeshStandardMaterial | null = null;

  private pieceVisuals = new Map<string, PieceVisual>();
  private labelMaterials = new Map<string, THREE.MeshBasicMaterial>();

  private rows = 7;
  private cols = 7;
  private signature = "";
  private animElapsed = 0;
  private animDuration = 0;
  private solved = false;
  private clockSec = 0;

  private wallGeom: THREE.BufferGeometry | null = null;
  private floorGeom: THREE.BufferGeometry | null = null;
  private sphereGeom: THREE.BufferGeometry | null = null;
  private bondCylGeom: THREE.BufferGeometry | null = null;
  private bondCollarGeom: THREE.BufferGeometry | null = null;
  private badgePlaneGeom: THREE.BufferGeometry | null = null;
  private bondMetalMat: THREE.MeshStandardMaterial | null = null;
  private bondCollarMat: THREE.MeshStandardMaterial | null = null;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    this.sceneRef = scene;
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [10, 17, 12],
      shadowExtent: 14,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.piecesGroup);
    this.root.add(this.plaqueGroup);

    this.wallGeom = createRoundedBoxGeometry(0.95, 0.56, 0.95, 0.08, 2);
    this.wallGeom.userData.shared = true;
    this.floorGeom = createRoundedBoxGeometry(0.94, 0.16, 0.94, 0.025, 1);
    this.floorGeom.userData.shared = true;
    this.sphereGeom = new THREE.SphereGeometry(SPHERE_RADIUS, 24, 20);
    this.sphereGeom.userData.shared = true;
    this.bondCylGeom = new THREE.CylinderGeometry(
      BOND_STUB_RADIUS,
      BOND_STUB_RADIUS,
      BOND_STUB_LEN,
      14,
    );
    this.bondCylGeom.userData.shared = true;
    this.bondCollarGeom = new THREE.CylinderGeometry(
      BOND_STUB_RADIUS * 1.45,
      BOND_STUB_RADIUS * 1.45,
      0.045,
      14,
    );
    this.bondCollarGeom.userData.shared = true;
    this.badgePlaneGeom = new THREE.PlaneGeometry(0.32, 0.32);
    this.badgePlaneGeom.userData.shared = true;

    this.bondMetalMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.22,
      metalness: 0.85,
    });
    this.bondMetalMat.userData.shared = true;
    this.bondCollarMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.3,
      metalness: 0.8,
    });
    this.bondCollarMat.userData.shared = true;

    this.rebuildStaticBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = (snapshot.state ?? {}) as unknown as Partial<AtomixState>;
    const rows = Math.max(4, Number(st.rows) || 7);
    const cols = Math.max(4, Number(st.cols) || 7);
    const minX = -(cols * 0.5 + 0.25);
    const maxX = cols * 0.5 + PLAQUE_GAP + PLAQUE_W + PLAQUE_TRIM_PAD;
    const centerX = (minX + maxX) * 0.5;
    const totalSpan = Math.max(rows + 0.5, maxX - minX);
    return {
      position: [centerX, totalSpan * 1.48, totalSpan * 1.14],
      target: [centerX, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private gridToWorld(r: number, c: number): [number, number] {
    const rr = Number.isFinite(r) ? r : 0;
    const cc = Number.isFinite(c) ? c : 0;
    return [cc - (this.cols - 1) / 2, rr - (this.rows - 1) / 2];
  }

  private getLabelMaterial(id: string): THREE.MeshBasicMaterial {
    const existing = this.labelMaterials.get(id);
    if (existing) return existing;
    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, 54, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 52px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(id, w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.labelMaterials.set(id, mat);
    return mat;
  }

  private createBondStubs(bonds: string, scale = 1): THREE.Group {
    const group = new THREE.Group();
    if (!this.bondCylGeom || !this.bondCollarGeom || !this.bondMetalMat || !this.bondCollarMat) {
      return group;
    }
    const offset = (SPHERE_RADIUS + BOND_STUB_LEN * 0.36) * scale;
    const collarOffset = (SPHERE_RADIUS + BOND_STUB_LEN * 0.76) * scale;
    for (const ch of bonds) {
      const cfg = BOND_DIRS[ch];
      if (!cfg) continue;
      const cyl = new THREE.Mesh(this.bondCylGeom, this.bondMetalMat);
      cyl.position.set(cfg.dx * offset, 0, cfg.dz * offset);
      cyl.rotation.set(cfg.rx, 0, cfg.rz);
      cyl.scale.setScalar(scale);
      group.add(cyl);

      const collar = new THREE.Mesh(this.bondCollarGeom, this.bondCollarMat);
      collar.position.set(cfg.dx * collarOffset, 0, cfg.dz * collarOffset);
      collar.rotation.set(cfg.rx, 0, cfg.rz);
      collar.scale.setScalar(scale);
      group.add(collar);
    }
    return group;
  }

  private rebuildStaticBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.plaqueGroup);
    this.plaqueGroup.clear();
    disposeObject3D(this.piecesGroup);
    this.piecesGroup.clear();
    this.pieceVisuals.clear();
    this.plaqueTrimMat = null;

    const st = (snapshot.state ?? {}) as unknown as Partial<AtomixState>;
    this.rows = Math.max(3, Number(st.rows) || 7);
    this.cols = Math.max(3, Number(st.cols) || 7);
    const walls = Array.isArray(st.walls) ? st.walls : [];
    const target = Array.isArray(st.target) ? st.target : [];

    // Laboratory plinth base
    const baseGeom = createRoundedBoxGeometry(this.cols + 0.5, 0.24, this.rows + 0.5, 0.08, 2);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.72,
      metalness: 0.22,
    });
    const baseMesh = new THREE.Mesh(baseGeom, baseMat);
    baseMesh.position.set(0, -0.14, 0);
    baseMesh.receiveShadow = true;
    this.staticGroup.add(baseMesh);

    const floorMatA = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.45,
      metalness: 0.18,
    });
    const floorMatB = new THREE.MeshStandardMaterial({
      color: 0x162032,
      roughness: 0.48,
      metalness: 0.16,
    });
    const wallMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.52,
      metalness: 0.35,
    });
    const wallCapMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.4,
      metalness: 0.42,
    });
    const capGeom = new THREE.BoxGeometry(0.76, 0.05, 0.76);
    capGeom.userData.shared = true;
    floorMatA.userData.shared = true;
    floorMatB.userData.shared = true;
    wallMat.userData.shared = true;
    wallCapMat.userData.shared = true;
    // Register local batch disposal helper by storing them on staticGroup userData
    this.staticGroup.userData.ownedGeoms = [capGeom];
    this.staticGroup.userData.ownedMats = [floorMatA, floorMatB, wallMat, wallCapMat];

    for (let r = 0; r < this.rows; r++) {
      const rowStr = walls[r] ?? "";
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.gridToWorld(r, c);
        const ch = rowStr[c] ?? "#";
        if (ch === "#" && this.wallGeom) {
          const wall = new THREE.Mesh(this.wallGeom, wallMat);
          wall.position.set(wx, 0.28, wz);
          wall.castShadow = true;
          wall.receiveShadow = true;
          this.staticGroup.add(wall);

          const cap = new THREE.Mesh(capGeom, wallCapMat);
          cap.position.set(wx, 0.565, wz);
          this.staticGroup.add(cap);
        } else if (this.floorGeom) {
          const tile = new THREE.Mesh(
            this.floorGeom,
            (r + c) % 2 === 0 ? floorMatA : floorMatB,
          );
          tile.position.set(wx, 0, wz);
          tile.receiveShadow = true;
          this.staticGroup.add(tile);
        }
      }
    }

    this.buildTargetPlaque(target);
    this.signature = buildAtomixSignature(snapshot);
  }

  private buildTargetPlaque(target: AtomixTargetNode[]): void {
    const maxDr = target.reduce((m, t) => Math.max(m, Number(t.dr) || 0), 0);
    const maxDc = target.reduce((m, t) => Math.max(m, Number(t.dc) || 0), 0);
    const spanR = Math.max(1, maxDr + 1);
    const spanC = Math.max(1, maxDc + 1);
    const plaqueW = PLAQUE_W;
    const plaqueH = PLAQUE_H;
    const unitScale = clamp(Math.min((plaqueW - 0.6) / spanC, (plaqueH - 0.6) / spanR), 0.35, 0.72);

    const panelGeom = createRoundedBoxGeometry(plaqueW, 0.12, plaqueH, 0.08, 2);
    const panelMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.35,
      metalness: 0.45,
      transparent: true,
      opacity: 0.92,
    });
    const panel = new THREE.Mesh(panelGeom, panelMat);
    this.plaqueGroup.add(panel);

    const trimGeom = createRoundedBoxGeometry(plaqueW + 0.1, 0.06, plaqueH + 0.1, 0.06, 1);
    this.plaqueTrimMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.5,
    });
    const trim = new THREE.Mesh(trimGeom, this.plaqueTrimMat);
    trim.position.set(0, -0.04, 0);
    this.plaqueGroup.add(trim);

    for (const node of target) {
      if (!this.sphereGeom) break;
      const palette = KIND_COLORS[node.kind] ?? KIND_COLORS.A;
      const nodeGroup = new THREE.Group();
      const sMat = new THREE.MeshStandardMaterial({
        color: palette.color,
        emissive: palette.emissive,
        emissiveIntensity: 0.25,
        roughness: 0.2,
        metalness: 0.25,
      });
      const sphere = new THREE.Mesh(this.sphereGeom, sMat);
      sphere.scale.setScalar(unitScale * 0.92);
      nodeGroup.add(sphere);

      const stubs = this.createBondStubs(String(node.bonds ?? ""), unitScale * 0.92);
      nodeGroup.add(stubs);

      const nx = ((Number(node.dc) || 0) - maxDc / 2) * unitScale;
      const nz = ((Number(node.dr) || 0) - maxDr / 2) * unitScale;
      nodeGroup.position.set(nx, 0.22, nz);
      this.plaqueGroup.add(nodeGroup);
    }

    const headerTex = createHiDpiCanvasTexture(256, 48, (ctx, w, h) => {
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "#38bdf8";
      ctx.font = "bold 26px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("TARGET", w / 2, h / 2);
    });
    const headerGeom = new THREE.PlaneGeometry(plaqueW * 0.65, 0.28);
    const headerMat = new THREE.MeshBasicMaterial({ map: headerTex, transparent: true });
    const header = new THREE.Mesh(headerGeom, headerMat);
    header.rotation.x = -Math.PI * 0.5;
    header.position.set(0, 0.068, -plaqueH * 0.5 + 0.2);
    this.plaqueGroup.add(header);

    this.plaqueGroup.position.set(
      this.cols * 0.5 + plaqueW * 0.5 + PLAQUE_GAP,
      0.85,
      -this.rows * 0.5 + plaqueH * 0.5 + 0.4,
    );
    this.plaqueGroup.rotation.x = 0.28;
  }

  private disposeStaticOwned(): void {
    const geoms = (this.staticGroup.userData.ownedGeoms as THREE.BufferGeometry[] | undefined) ?? [];
    for (const g of geoms) g.dispose();
    const mats = (this.staticGroup.userData.ownedMats as THREE.Material[] | undefined) ?? [];
    for (const m of mats) m.dispose();
    this.staticGroup.userData.ownedGeoms = [];
    this.staticGroup.userData.ownedMats = [];
  }

  private ensurePieceVisual(piece: AtomixPiece): PieceVisual {
    const existing = this.pieceVisuals.get(piece.id);
    if (existing && existing.kind === piece.kind && existing.bonds === piece.bonds) {
      return existing;
    }
    if (existing) {
      this.piecesGroup.remove(existing.group);
      existing.sphereMat.dispose();
      this.pieceVisuals.delete(piece.id);
    }

    const palette = KIND_COLORS[piece.kind] ?? KIND_COLORS.A;
    const group = new THREE.Group();
    group.name = `piece-${piece.id}`;
    const sphereMat = new THREE.MeshStandardMaterial({
      color: palette.color,
      emissive: palette.emissive,
      emissiveIntensity: 0.14,
      roughness: 0.18,
      metalness: 0.25,
    });
    if (this.sphereGeom) {
      const sphere = new THREE.Mesh(this.sphereGeom, sphereMat);
      sphere.castShadow = true;
      sphere.receiveShadow = true;
      group.add(sphere);
    }
    group.add(this.createBondStubs(piece.bonds, 1));

    if (this.badgePlaneGeom) {
      const badge = new THREE.Mesh(this.badgePlaneGeom, this.getLabelMaterial(piece.id));
      badge.rotation.x = -Math.PI * 0.5;
      badge.position.set(0, SPHERE_RADIUS + 0.03, 0);
      group.add(badge);
    }

    this.piecesGroup.add(group);
    const visual: PieceVisual = {
      id: piece.id,
      kind: piece.kind,
      bonds: piece.bonds,
      group,
      sphereMat,
      fromX: 0,
      fromZ: 0,
      toX: 0,
      toZ: 0,
      animating: false,
    };
    this.pieceVisuals.set(piece.id, visual);
    return visual;
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const nextSig = buildAtomixSignature(snapshot);
    if (nextSig !== this.signature) {
      this.disposeStaticOwned();
      this.rebuildStaticBoard(snapshot);
    }

    const st = (snapshot.state ?? {}) as unknown as Partial<AtomixState>;
    const meta = (snapshot.meta ?? {}) as unknown as Partial<AtomixMeta>;
    const hint = (snapshot.anim_hint ?? {}) as unknown as Partial<AtomixAnimHint>;
    const pieces = Array.isArray(st.pieces) ? st.pieces : [];
    const hintType = typeof hint.type === "string" ? hint.type : "idle";
    this.solved = Boolean(meta.solved) || hintType === "solved";

    const slideFromById = new Map<string, [number, number]>();
    if ((hintType === "slide" || hintType === "solved") && Array.isArray(hint.path)) {
      for (const step of hint.path) {
        if (
          step &&
          typeof step.id === "string" &&
          Array.isArray(step.from) &&
          step.from.length === 2
        ) {
          slideFromById.set(step.id, [Number(step.from[0]) || 0, Number(step.from[1]) || 0]);
        }
      }
    }

    const durationSec = Number.isFinite(animateMs) && animateMs > 0 ? animateMs / 1000 : 0;
    const canAnimate =
      durationSec > 0 && (hintType === "slide" || hintType === "solved") && slideFromById.size > 0;
    this.animElapsed = 0;
    this.animDuration = canAnimate ? durationSec : 0;

    const activeIds = new Set<string>();
    for (const p of pieces) {
      activeIds.add(p.id);
      const vis = this.ensurePieceVisual(p);
      const [toX, toZ] = this.gridToWorld(p.r, p.c);
      const hintFrom = slideFromById.get(p.id);
      if (canAnimate && hintFrom) {
        const [fromX, fromZ] = this.gridToWorld(hintFrom[0], hintFrom[1]);
        vis.fromX = fromX;
        vis.fromZ = fromZ;
        vis.toX = toX;
        vis.toZ = toZ;
        vis.animating = true;
        vis.group.position.set(fromX, PIECE_CENTER_Y, fromZ);
      } else {
        vis.fromX = toX;
        vis.fromZ = toZ;
        vis.toX = toX;
        vis.toZ = toZ;
        vis.animating = false;
        vis.group.position.set(toX, PIECE_CENTER_Y, toZ);
      }
    }

    for (const [id, vis] of this.pieceVisuals.entries()) {
      if (!activeIds.has(id)) {
        this.piecesGroup.remove(vis.group);
        vis.sphereMat.dispose();
        this.pieceVisuals.delete(id);
      }
    }

    if (this.plaqueTrimMat) {
      const fullMatch =
        Number(st.total_pieces) > 0 && Number(st.matched_count) === Number(st.total_pieces);
      if (this.solved || fullMatch) {
        this.plaqueTrimMat.color.setHex(0x10b981);
        this.plaqueTrimMat.emissive.setHex(0x059669);
        this.plaqueTrimMat.emissiveIntensity = 0.9;
      } else {
        this.plaqueTrimMat.color.setHex(0x38bdf8);
        this.plaqueTrimMat.emissive.setHex(0x0284c7);
        this.plaqueTrimMat.emissiveIntensity = 0.45;
      }
    }
  }

  update(dt: number): void {
    if (!Number.isFinite(dt) || dt <= 0) return;
    this.clockSec += dt;

    if (this.animDuration > 0) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      const t = clamp(this.animElapsed / this.animDuration, 0, 1);
      for (const vis of this.pieceVisuals.values()) {
        if (!vis.animating) continue;
        vis.group.position.x = lerp(vis.fromX, vis.toX, t);
        vis.group.position.z = lerp(vis.fromZ, vis.toZ, t);
        if (t >= 1) {
          vis.animating = false;
        }
      }
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.solved) {
      const pulse = 0.5 + 0.5 * Math.sin(this.clockSec * 5.0);
      for (const vis of this.pieceVisuals.values()) {
        vis.sphereMat.emissiveIntensity = 0.25 + pulse * 0.45;
        vis.group.position.y = PIECE_CENTER_Y + pulse * 0.05;
      }
    } else {
      for (const vis of this.pieceVisuals.values()) {
        vis.sphereMat.emissiveIntensity = 0.14;
        vis.group.position.y = PIECE_CENTER_Y;
      }
    }
  }

  dispose(): void {
    this.disposeStaticOwned();
    disposeObject3D(this.root);
    this.root.clear();
    this.staticGroup.clear();
    this.piecesGroup.clear();
    this.plaqueGroup.clear();
    this.pieceVisuals.clear();

    if (this.sceneRef) {
      this.sceneRef.remove(this.root);
    }
    this.sceneRef = null;

    const sharedGeoms = [
      this.wallGeom,
      this.floorGeom,
      this.sphereGeom,
      this.bondCylGeom,
      this.bondCollarGeom,
      this.badgePlaneGeom,
    ];
    for (const g of sharedGeoms) g?.dispose();
    this.bondMetalMat?.dispose();
    this.bondCollarMat?.dispose();
    disposeSharedMaterialMap(this.labelMaterials);

    this.wallGeom = null;
    this.floorGeom = null;
    this.sphereGeom = null;
    this.bondCylGeom = null;
    this.bondCollarGeom = null;
    this.badgePlaneGeom = null;
    this.bondMetalMat = null;
    this.bondCollarMat = null;
    this.plaqueTrimMat = null;
    this.signature = "";
  }
}

registerScene("atomix", () => new AtomixSceneRenderer());
