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

interface TangramPlacedPiece {
  id: string;
  x?: string;
  y?: string;
  x_float?: number;
  y_float?: number;
  angle: number;
  flipped: boolean;
  vertices_xy: [number, number][];
  overlaps: boolean;
  out_of_bounds: boolean;
}

interface TangramState {
  target_xy: [number, number][];
  target_q?: [string, string][];
  required_pieces: string[];
  placed: TangramPlacedPiece[];
  submits_used?: number;
  max_submits?: number;
}

interface TangramMeta {
  placed_count?: number;
  required_count?: number;
  total_steps?: number;
  solved?: boolean;
  failed?: boolean;
}

interface TangramHint {
  type?: string;
  pieces?: string[];
  submits_used?: number;
}

interface PieceVisual {
  id: string;
  poseSig: string;
  group: THREE.Group;
  bodyMat: THREE.MeshPhysicalMaterial;
  outlineMat: THREE.LineBasicMaterial;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  isNewDrop: boolean;
}

const PIECE_COLORS: Record<string, number> = {
  LT1: 0xef4444, // Ruby Crimson
  LT2: 0x3b82f6, // Sapphire Cobalt
  MT: 0x10b981, // Emerald Jade
  ST1: 0xf59e0b, // Amber Gold
  ST2: 0xa855f7, // Amethyst Violet
  SQ: 0x06b6d4, // Cyan Turquoise
  PL: 0xec4899, // Coral Magenta
};

const PIECE_THICKNESS = 0.16;
const TARGET_TOP_Y = 0.055;

export function buildTangramSignature(st: TangramState): string {
  const verts = (st.target_xy ?? [])
    .map(([x, y]) => `${Number(x).toFixed(4)},${Number(y).toFixed(4)}`)
    .join(";");
  const req = (st.required_pieces ?? []).join(",");
  return `t:${verts}|r:${req}`;
}

function computeTargetBounds(targetXy: [number, number][]): {
  centerX: number;
  centerY: number;
  spanX: number;
  spanY: number;
} {
  if (!targetXy || targetXy.length === 0) {
    return { centerX: 0, centerY: 0, spanX: 4, spanY: 4 };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [x, y] of targetXy) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  return {
    centerX: (minX + maxX) * 0.5,
    centerY: (minY + maxY) * 0.5,
    spanX: Math.max(1.5, maxX - minX),
    spanY: Math.max(1.5, maxY - minY),
  };
}

function polygonCentroid(verts: [number, number][]): [number, number] {
  if (verts.length === 0) return [0, 0];
  let sx = 0;
  let sy = 0;
  for (const [x, y] of verts) {
    sx += x;
    sy += y;
  }
  return [sx / verts.length, sy / verts.length];
}

export class TangramSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private piecesGroup = new THREE.Group();
  private pieces = new Map<string, PieceVisual>();

  private targetSilMat: THREE.MeshStandardMaterial | null = null;
  private targetOutlineMat: THREE.LineBasicMaterial | null = null;

  private centerX = 0;
  private centerY = 0;
  private boardSignature = "";
  private solved = false;
  private failed = false;
  private submitFailFlash = 0;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private badgeGeom: THREE.BufferGeometry | null = null;
  private badgeMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as TangramState;
    const bounds = computeTargetBounds(st.target_xy ?? []);
    const span = Math.max(4, bounds.spanX, bounds.spanY);

    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [span * 1.1, span * 1.7, span * 1.2],
      shadowExtent: Math.max(7, span * 0.9),
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.piecesGroup);

    this.badgeGeom = new THREE.PlaneGeometry(0.62, 0.62);
    this.badgeGeom.userData.shared = true;

    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as TangramState;
    const bounds = computeTargetBounds(st.target_xy ?? []);
    const span = Math.max(4.2, bounds.spanX, bounds.spanY);
    return {
      position: [0, span * 1.42, span * 0.86],
      target: [0, 0, 0],
      fov: 40,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private getBadgeMaterial(id: string): THREE.MeshStandardMaterial {
    const existing = this.badgeMaterials.get(id);
    if (existing) return existing;

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
      ctx.font = "800 42px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.shadowColor = "rgba(15, 23, 42, 0.75)";
      ctx.shadowBlur = 6;
      ctx.fillText(id, w / 2, h / 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.3,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.badgeMaterials.set(id, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.piecesGroup);
    this.piecesGroup.clear();
    this.pieces.clear();
    this.targetSilMat = null;
    this.targetOutlineMat = null;

    const st = snapshot.state as unknown as TangramState;
    this.boardSignature = buildTangramSignature(st);
    const targetXy = st.target_xy ?? [];
    const bounds = computeTargetBounds(targetXy);
    this.centerX = bounds.centerX;
    this.centerY = bounds.centerY;

    const trayW = bounds.spanX + 2.8;
    const trayD = bounds.spanY + 2.8;

    // Brushed dark-slate tray
    const trayGeom = createRoundedBoxGeometry(trayW, 0.24, trayD, 0.14, 2);
    const trayMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.56,
      metalness: 0.34,
    });
    const tray = new THREE.Mesh(trayGeom, trayMat);
    tray.position.y = -0.12;
    tray.receiveShadow = true;
    this.staticGroup.add(tray);

    // Subtle inset metallic bevel rim
    const baseRimGeom = createRoundedBoxGeometry(trayW + 0.26, 0.16, trayD + 0.26, 0.16, 2);
    const baseRimMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.72,
      metalness: 0.24,
    });
    const baseRim = new THREE.Mesh(baseRimGeom, baseRimMat);
    baseRim.position.y = -0.18;
    baseRim.receiveShadow = true;
    this.staticGroup.add(baseRim);

    if (targetXy.length >= 3) {
      const shape = new THREE.Shape();
      targetXy.forEach(([vx, vy], idx) => {
        const lx = vx - this.centerX;
        const ly = vy - this.centerY;
        if (idx === 0) shape.moveTo(lx, ly);
        else shape.lineTo(lx, ly);
      });
      shape.closePath();

      const silGeom = new THREE.ExtrudeGeometry(shape, {
        depth: 0.05,
        bevelEnabled: false,
      });
      this.targetSilMat = new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.28,
        roughness: 0.35,
        metalness: 0.15,
        transparent: true,
        opacity: 0.78,
      });
      const silMesh = new THREE.Mesh(silGeom, this.targetSilMat);
      silMesh.rotation.x = -Math.PI / 2;
      silMesh.position.y = 0.004;
      silMesh.receiveShadow = true;
      this.staticGroup.add(silMesh);

      const linePts = targetXy.map(
        ([vx, vy]) =>
          new THREE.Vector3(vx - this.centerX, TARGET_TOP_Y + 0.012, -(vy - this.centerY)),
      );
      const lineGeom = new THREE.BufferGeometry().setFromPoints(linePts);
      this.targetOutlineMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.92,
      });
      const outline = new THREE.LineLoop(lineGeom, this.targetOutlineMat);
      this.staticGroup.add(outline);
    }
  }

  private buildPieceVisual(
    pl: TangramPlacedPiece,
    layerIdx: number,
  ): PieceVisual {
    const verts = pl.vertices_xy ?? [];
    const [cx, cy] = polygonCentroid(verts);
    const wx = cx - this.centerX;
    const wz = -(cy - this.centerY);
    const wy = TARGET_TOP_Y + 0.01 + layerIdx * 0.005;

    const group = new THREE.Group();
    const shape = new THREE.Shape();
    verts.forEach(([vx, vy], idx) => {
      const lx = vx - cx;
      const ly = vy - cy;
      if (idx === 0) shape.moveTo(lx, ly);
      else shape.lineTo(lx, ly);
    });
    if (verts.length >= 3) shape.closePath();

    const geom = new THREE.ExtrudeGeometry(shape, {
      depth: PIECE_THICKNESS,
      bevelEnabled: true,
      bevelThickness: 0.02,
      bevelSize: 0.018,
      bevelSegments: 2,
    });
    geom.computeVertexNormals();

    const baseColor = PIECE_COLORS[pl.id] ?? 0x94a3b8;
    const bodyMat = new THREE.MeshPhysicalMaterial({
      color: baseColor,
      roughness: 0.14,
      metalness: 0.06,
      clearcoat: 0.72,
      clearcoatRoughness: 0.12,
      transparent: true,
      opacity: 0.92,
    });
    const mesh = new THREE.Mesh(geom, bodyMat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);

    const edgesGeom = new THREE.EdgesGeometry(geom, 24);
    const outlineMat = new THREE.LineBasicMaterial({
      color: 0xf8fafc,
      transparent: true,
      opacity: 0.55,
    });
    const edges = new THREE.LineSegments(edgesGeom, outlineMat);
    edges.rotation.x = -Math.PI / 2;
    group.add(edges);

    const badge = new THREE.Mesh(this.badgeGeom!, this.getBadgeMaterial(pl.id));
    badge.rotation.x = -Math.PI / 2;
    badge.position.y = PIECE_THICKNESS + 0.024;
    group.add(badge);

    group.position.set(wx, wy, wz);
    this.piecesGroup.add(group);

    return {
      id: pl.id,
      poseSig: `${pl.angle}|${pl.flipped}|${verts.map((v) => v.map((n) => n.toFixed(3)).join(",")).join(";")}`,
      group,
      bodyMat,
      outlineMat,
      fromPos: new THREE.Vector3(wx, wy, wz),
      toPos: new THREE.Vector3(wx, wy, wz),
      isNewDrop: false,
    };
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as TangramState;
    const meta = (snapshot.meta ?? {}) as TangramMeta;
    const hint = (snapshot.anim_hint ?? {}) as TangramHint;

    this.solved = Boolean(meta.solved);
    this.failed = Boolean(meta.failed);
    if (hint.type === "submit_fail" && animateMs > 0) {
      this.submitFailFlash = 1.0;
    }

    const nextSig = buildTangramSignature(st);
    const boardRebuilt = nextSig !== this.boardSignature;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const placedList = st.placed ?? [];
    const presentIds = new Set(placedList.map((p) => p.id));

    for (const [pid, pv] of Array.from(this.pieces.entries())) {
      if (!presentIds.has(pid)) {
        this.piecesGroup.remove(pv.group);
        disposeObject3D(pv.group);
        this.pieces.delete(pid);
      }
    }

    const hintedSet = new Set(Array.isArray(hint.pieces) ? hint.pieces : []);
    const snapInstant = boardRebuilt || animateMs <= 0;

    placedList.forEach((pl, idx) => {
      const verts = pl.vertices_xy ?? [];
      if (verts.length < 3) return;
      const [cx, cy] = polygonCentroid(verts);
      const wx = cx - this.centerX;
      const wz = -(cy - this.centerY);
      const wy = TARGET_TOP_Y + 0.01 + idx * 0.005;

      const nextPoseSig = `${pl.angle}|${pl.flipped}|${verts.map((v) => v.map((n) => n.toFixed(3)).join(",")).join(";")}`;
      let pv = this.pieces.get(pl.id);
      let isNew = false;

      if (!pv || pv.poseSig !== nextPoseSig) {
        if (pv) {
          this.piecesGroup.remove(pv.group);
          disposeObject3D(pv.group);
          this.pieces.delete(pl.id);
        }
        pv = this.buildPieceVisual(pl, idx);
        this.pieces.set(pl.id, pv);
        isNew = true;
      }

      if (snapInstant) {
        pv.fromPos.set(wx, wy, wz);
        pv.toPos.set(wx, wy, wz);
        pv.isNewDrop = false;
        pv.group.position.set(wx, wy, wz);
      } else if (isNew || hintedSet.has(pl.id)) {
        pv.fromPos.set(wx, wy + 0.65, wz);
        pv.toPos.set(wx, wy, wz);
        pv.isNewDrop = true;
        pv.group.position.copy(pv.fromPos);
      } else {
        pv.fromPos.copy(pv.group.position);
        pv.toPos.set(wx, wy, wz);
        pv.isNewDrop = false;
      }

      // Highlight overlaps / out-of-bounds warning borders
      if (pl.overlaps) {
        pv.outlineMat.color.setHex(0xef4444);
        pv.outlineMat.opacity = 1.0;
        pv.bodyMat.emissive.setHex(0x991b1b);
        pv.bodyMat.emissiveIntensity = 0.45;
      } else if (pl.out_of_bounds) {
        pv.outlineMat.color.setHex(0xf59e0b);
        pv.outlineMat.opacity = 0.95;
        pv.bodyMat.emissive.setHex(0x92400e);
        pv.bodyMat.emissiveIntensity = 0.35;
      } else {
        pv.outlineMat.color.setHex(0xf8fafc);
        pv.outlineMat.opacity = 0.55;
        pv.bodyMat.emissive.setHex(this.solved ? PIECE_COLORS[pl.id] ?? 0x10b981 : 0x000000);
        pv.bodyMat.emissiveIntensity = this.solved ? 0.25 : 0;
      }
    });

    this.animElapsed = 0;
    this.animDuration = snapInstant ? 0 : Math.max(0.06, animateMs / 1000);
    if (this.animDuration === 0) {
      this.syncPieces(1);
    }
  }

  private syncPieces(t: number): void {
    const eased = easeOutCubic(t);
    for (const pv of this.pieces.values()) {
      pv.group.position.set(
        lerp(pv.fromPos.x, pv.toPos.x, eased),
        lerp(pv.fromPos.y, pv.toPos.y, eased),
        lerp(pv.fromPos.z, pv.toPos.z, eased),
      );
      if (pv.isNewDrop) {
        const s = lerp(0.85, 1.0, eased);
        pv.group.scale.set(s, s, s);
      } else {
        pv.group.scale.set(1, 1, 1);
      }
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncPieces(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.submitFailFlash > 0) {
      this.submitFailFlash = Math.max(0, this.submitFailFlash - dt * 1.8);
    }

    if (this.targetSilMat && this.targetOutlineMat) {
      if (this.solved) {
        const shimmer = 0.55 + 0.4 * Math.sin(this.clockSec * 4.2);
        this.targetSilMat.emissive.setHex(0xfbbf24);
        this.targetSilMat.emissiveIntensity = shimmer * 0.7;
        this.targetOutlineMat.color.setHex(0xfde047);
      } else if (this.submitFailFlash > 0 || this.failed) {
        this.targetSilMat.emissive.setHex(0xef4444);
        this.targetSilMat.emissiveIntensity = this.failed ? 0.45 : 0.28 + 0.5 * this.submitFailFlash;
        this.targetOutlineMat.color.setHex(0xf87171);
      } else {
        this.targetSilMat.emissive.setHex(0x0ea5e9);
        this.targetSilMat.emissiveIntensity = 0.24 + 0.1 * Math.sin(this.clockSec * 2.2);
        this.targetOutlineMat.color.setHex(0x38bdf8);
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.badgeGeom?.dispose();
    this.badgeGeom = null;
    disposeSharedMaterialMap(this.badgeMaterials);
    this.pieces.clear();
    this.targetSilMat = null;
    this.targetOutlineMat = null;
  }
}

registerScene("tangram", () => new TangramSceneRenderer());
