import * as THREE from "three";
import {
  clamp,
  createRoundedBoxGeometry,
  disposeObject3D,
  easeOutCubic,
  lerp,
  orientCylinderBetween,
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

export interface BlackBoxRaySummary {
  port: string;
  result: string;
  exit_port: string | null;
  detour_id: number | null;
}

export interface BlackBoxRayPath extends BlackBoxRaySummary {
  path: [number, number][];
}

export interface BlackBoxPortMark {
  outcome: string;
  label: string;
  detour_id: number | null;
  exit_port: string | null;
}

export interface BlackBoxState {
  rows: number;
  cols: number;
  atom_count: number;
  max_rays: number;
  rays_used: number;
  guesses: [number, number][];
  submitted_atoms: [number, number][] | null;
  rays: BlackBoxRaySummary[];
  ports: Record<string, BlackBoxPortMark>;
  atoms?: [number, number][];
  ray_paths?: BlackBoxRayPath[];
}

interface BlackBoxMeta {
  rays_used?: number;
  max_rays?: number;
  guesses_count?: number;
  total_steps?: number;
  solved?: boolean;
  failed?: boolean;
  exact_match?: boolean | null;
}

interface BlackBoxHint {
  type?: string;
  port?: string;
  result?: string;
  exit_port?: string | null;
  detour_id?: number | null;
  cached?: boolean;
  cell?: [number, number];
  marked?: boolean;
  submitted_atoms?: [number, number][];
  exact_match?: boolean;
}

interface PortVisual {
  port: string;
  housingMat: THREE.MeshStandardMaterial;
  emitterMat: THREE.MeshStandardMaterial;
  badgeMesh: THREE.Mesh;
  worldX: number;
  worldZ: number;
}

interface LaserSegmentVisual {
  group: THREE.Group;
  points: THREE.Vector3[];
  cumLen: number[];
  totalLen: number;
  photonMesh: THREE.Mesh;
  speed: number;
  phaseOffset: number;
  isNew: boolean;
}

const EXIT_NEON_PALETTE: number[] = [
  0x38bdf8, // Sky Cyan
  0x34d399, // Mint Emerald
  0xa78bfa, // Pastel Violet
  0xf472b6, // Pastel Pink
  0xfacc15, // Pastel Gold
  0x60a5fa, // Cornflower Blue
  0x2dd4bf, // Aqua Teal
  0xfb923c, // Peach Coral
  0xc084fc, // Orchid Lavender
  0xa3e635, // Neon Lime
];

const EXIT_BADGE_CSS: string[] = [
  "#7dd3fc",
  "#6ee7b7",
  "#c4b5fd",
  "#f9a8d4",
  "#fde047",
  "#93c5fd",
  "#5eead4",
  "#fdba74",
  "#d8b4fe",
  "#bef264",
];

const LASER_Y = 0.28;
const BOX_HEIGHT = 0.56;

export function buildBlackBoxSignature(st: BlackBoxState): string {
  return `${st.rows || 5}x${st.cols || 5}|a:${st.atom_count ?? 0}|m:${st.max_rays ?? 0}`;
}

function detourColorHex(detourId: number | null): number {
  const idx = Math.max(0, (detourId ?? 1) - 1);
  return EXIT_NEON_PALETTE[idx % EXIT_NEON_PALETTE.length];
}

function detourBadgeCss(detourId: number | null): string {
  const idx = Math.max(0, (detourId ?? 1) - 1);
  return EXIT_BADGE_CSS[idx % EXIT_BADGE_CSS.length];
}

function rayOutcomeColor(result: string, detourId: number | null): number {
  if (result === "HIT") return 0xef4444;
  if (result === "REFLECT") return 0xf59e0b;
  return detourColorHex(detourId);
}

export class BlackBoxSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private portsGroup = new THREE.Group();
  private guessesGroup = new THREE.Group();
  private secretGroup = new THREE.Group();
  private raysGroup = new THREE.Group();

  private portVisuals = new Map<string, PortVisual>();
  private guessMeshes = new Map<string, THREE.Group>();
  private atomMeshes: THREE.Group[] = [];
  private laserPaths: LaserSegmentVisual[] = [];

  private rows = 5;
  private cols = 5;
  private boardSignature = "";
  private prevRayCount = 0;
  private prevRayPathKeys = new Set<string>();
  private solved = false;
  private failed = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (all marked userData.shared = true)
  private portHousingGeom: THREE.BufferGeometry | null = null;
  private portEmitterGeom: THREE.BufferGeometry | null = null;
  private portLabelPlaneGeom: THREE.BufferGeometry | null = null;
  private badgePlaneGeom: THREE.BufferGeometry | null = null;
  private guessOctGeom: THREE.BufferGeometry | null = null;
  private guessRingGeom: THREE.BufferGeometry | null = null;
  private submittedRingGeom: THREE.BufferGeometry | null = null;
  private atomCoreGeom: THREE.BufferGeometry | null = null;
  private atomHaloGeom: THREE.BufferGeometry | null = null;
  private unitCylinderGeom: THREE.BufferGeometry | null = null;
  private laserJointGeom: THREE.BufferGeometry | null = null;
  private photonGeom: THREE.BufferGeometry | null = null;

  private guessCoreMat: THREE.MeshStandardMaterial | null = null;
  private guessRingMat: THREE.MeshStandardMaterial | null = null;
  private submittedPassMat: THREE.MeshStandardMaterial | null = null;
  private submittedFailMat: THREE.MeshStandardMaterial | null = null;
  private atomCoreMat: THREE.MeshStandardMaterial | null = null;
  private atomCoreSolvedMat: THREE.MeshStandardMaterial | null = null;
  private atomHaloMat: THREE.MeshStandardMaterial | null = null;
  private photonMat: THREE.MeshStandardMaterial | null = null;

  private portLabelMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private badgeMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private laserMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as BlackBoxState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    setupStudioLighting(scene, {
      backgroundHex: 0x070d18,
      keyPosition: [span * 0.9, span * 1.45, span * 1.0],
      shadowExtent: span * 0.9,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.portsGroup);
    this.root.add(this.guessesGroup);
    this.root.add(this.secretGroup);
    this.root.add(this.raysGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as BlackBoxState;
    const span = Math.max(5, st.rows || 5, st.cols || 5);
    return {
      position: [0, span * 1.24 + 0.8, span * 0.98 + 0.6],
      target: [0, 0.1, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private initSharedAssets(): void {
    this.portHousingGeom = createRoundedBoxGeometry(0.46, 0.24, 0.34, 0.04, 2);
    this.portHousingGeom.userData.shared = true;

    this.portEmitterGeom = new THREE.CylinderGeometry(0.11, 0.13, 0.18, 16);
    this.portEmitterGeom.userData.shared = true;

    this.portLabelPlaneGeom = new THREE.PlaneGeometry(0.56, 0.56);
    this.portLabelPlaneGeom.userData.shared = true;

    this.badgePlaneGeom = new THREE.PlaneGeometry(0.42, 0.42);
    this.badgePlaneGeom.userData.shared = true;

    this.guessOctGeom = new THREE.OctahedronGeometry(0.2, 0);
    this.guessOctGeom.userData.shared = true;

    this.guessRingGeom = new THREE.TorusGeometry(0.28, 0.032, 10, 24);
    this.guessRingGeom.rotateX(Math.PI / 2);
    this.guessRingGeom.userData.shared = true;

    this.submittedRingGeom = new THREE.TorusGeometry(0.36, 0.036, 10, 28);
    this.submittedRingGeom.rotateX(Math.PI / 2);
    this.submittedRingGeom.userData.shared = true;

    this.atomCoreGeom = new THREE.SphereGeometry(0.25, 20, 16);
    this.atomCoreGeom.userData.shared = true;

    this.atomHaloGeom = new THREE.TorusGeometry(0.34, 0.024, 10, 28);
    this.atomHaloGeom.userData.shared = true;

    this.unitCylinderGeom = new THREE.CylinderGeometry(1, 1, 1, 12);
    this.unitCylinderGeom.userData.shared = true;

    this.laserJointGeom = new THREE.SphereGeometry(0.055, 12, 10);
    this.laserJointGeom.userData.shared = true;

    this.photonGeom = new THREE.SphereGeometry(0.088, 14, 10);
    this.photonGeom.userData.shared = true;

    this.guessCoreMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.72,
      roughness: 0.2,
      metalness: 0.3,
      transparent: true,
      opacity: 0.88,
    });
    this.guessCoreMat.userData.shared = true;

    this.guessRingMat = new THREE.MeshStandardMaterial({
      color: 0x7dd3fc,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.55,
      roughness: 0.25,
      transparent: true,
      opacity: 0.8,
    });
    this.guessRingMat.userData.shared = true;

    this.submittedPassMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x34d399,
      emissiveIntensity: 0.85,
      roughness: 0.2,
      metalness: 0.35,
    });
    this.submittedPassMat.userData.shared = true;

    this.submittedFailMat = new THREE.MeshStandardMaterial({
      color: 0xf97316,
      emissive: 0xef4444,
      emissiveIntensity: 0.85,
      roughness: 0.25,
      metalness: 0.3,
    });
    this.submittedFailMat.userData.shared = true;

    this.atomCoreMat = new THREE.MeshStandardMaterial({
      color: 0x8b5cf6,
      emissive: 0x10b981,
      emissiveIntensity: 0.9,
      roughness: 0.14,
      metalness: 0.35,
    });
    this.atomCoreMat.userData.shared = true;

    this.atomCoreSolvedMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x34d399,
      emissiveIntensity: 1.05,
      roughness: 0.14,
      metalness: 0.35,
    });
    this.atomCoreSolvedMat.userData.shared = true;

    this.atomHaloMat = new THREE.MeshStandardMaterial({
      color: 0xa78bfa,
      emissive: 0x8b5cf6,
      emissiveIntensity: 0.85,
      roughness: 0.2,
      transparent: true,
      opacity: 0.85,
    });
    this.atomHaloMat.userData.shared = true;

    this.photonMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0xffffff,
      emissiveIntensity: 1.35,
      roughness: 0.1,
    });
    this.photonMat.userData.shared = true;
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private portWorldInfo(port: string): {
    wx: number;
    wz: number;
    lx: number;
    lz: number;
    rotY: number;
    nozzleX: number;
    nozzleZ: number;
  } {
    const edge = port[0];
    const idx = Number(port.slice(1));
    const halfW = this.cols / 2;
    const halfD = this.rows / 2;
    if (edge === "T") {
      const wx = idx - (this.cols - 1) / 2;
      return {
        wx,
        wz: -halfD - 0.22,
        lx: wx,
        lz: -halfD - 0.66,
        rotY: 0,
        nozzleX: wx,
        nozzleZ: -halfD - 0.04,
      };
    }
    if (edge === "B") {
      const wx = idx - (this.cols - 1) / 2;
      return {
        wx,
        wz: halfD + 0.22,
        lx: wx,
        lz: halfD + 0.66,
        rotY: 0,
        nozzleX: wx,
        nozzleZ: halfD + 0.04,
      };
    }
    if (edge === "L") {
      const wz = idx - (this.rows - 1) / 2;
      return {
        wx: -halfW - 0.22,
        wz,
        lx: -halfW - 0.66,
        lz: wz,
        rotY: Math.PI / 2,
        nozzleX: -halfW - 0.04,
        nozzleZ: wz,
      };
    }
    const wz = idx - (this.rows - 1) / 2;
    return {
      wx: halfW + 0.22,
      wz,
      lx: halfW + 0.66,
      lz: wz,
      rotY: Math.PI / 2,
      nozzleX: halfW + 0.04,
      nozzleZ: wz,
    };
  }

  private getPortIdMaterial(port: string): THREE.MeshStandardMaterial {
    const existing = this.portLabelMaterials.get(port);
    if (existing) return existing;
    const tex = createHiDpiCanvasTexture(96, 96, (ctx, w, h) => {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "700 38px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(port, w / 2, h / 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.4,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.portLabelMaterials.set(port, mat);
    return mat;
  }

  private getOutcomeBadgeMaterial(
    label: string,
    outcome: string,
    detourId: number | null,
  ): THREE.MeshStandardMaterial {
    const key = `${label}|${outcome}|${detourId ?? ""}`;
    const existing = this.badgeMaterials.get(key);
    if (existing) return existing;

    let fg = "#f8fafc";
    let bg = "rgba(15, 23, 42, 0.9)";
    let ring = "#64748b";
    if (outcome === "HIT") {
      fg = "#fecaca";
      bg = "rgba(153, 27, 27, 0.92)";
      ring = "#f87171";
    } else if (outcome === "REFLECT") {
      fg = "#fef3c7";
      bg = "rgba(146, 64, 14, 0.92)";
      ring = "#fbbf24";
    } else {
      fg = detourBadgeCss(detourId);
      bg = "rgba(15, 23, 42, 0.92)";
      ring = fg;
    }

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, 54, 0, Math.PI * 2);
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.lineWidth = 6;
      ctx.strokeStyle = ring;
      ctx.stroke();

      ctx.fillStyle = fg;
      ctx.font =
        label.length > 1
          ? "800 54px ui-sans-serif, system-ui, sans-serif"
          : "800 66px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, w / 2, h / 2 + 2);
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive: 0xffffff,
      emissiveMap: tex,
      emissiveIntensity: 0.45,
      transparent: true,
      roughness: 0.25,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.badgeMaterials.set(key, mat);
    return mat;
  }

  private getLaserMaterial(colorHex: number): THREE.MeshStandardMaterial {
    const key = `laser:${colorHex}`;
    const existing = this.laserMaterials.get(key);
    if (existing) return existing;
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      emissive: colorHex,
      emissiveIntensity: 1.05,
      roughness: 0.16,
      metalness: 0.2,
      transparent: true,
      opacity: 0.94,
    });
    mat.userData.shared = true;
    this.laserMaterials.set(key, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.portsGroup);
    this.portsGroup.clear();
    disposeObject3D(this.guessesGroup);
    this.guessesGroup.clear();
    disposeObject3D(this.secretGroup);
    this.secretGroup.clear();
    disposeObject3D(this.raysGroup);
    this.raysGroup.clear();

    this.portVisuals.clear();
    this.guessMeshes.clear();
    this.atomMeshes = [];
    this.laserPaths = [];
    this.prevRayPathKeys.clear();

    const st = snapshot.state as unknown as BlackBoxState;
    this.rows = Math.max(1, st.rows || 5);
    this.cols = Math.max(1, st.cols || 5);
    this.boardSignature = buildBlackBoxSignature(st);

    // Outer brushed steel base plinth
    const plinthGeom = createRoundedBoxGeometry(
      this.cols + 2.1,
      0.26,
      this.rows + 2.1,
      0.2,
      2,
    );
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.55,
      metalness: 0.42,
    });
    const plinth = new THREE.Mesh(plinthGeom, plinthMat);
    plinth.position.y = -0.15;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    // Brushed steel collar frame around the smoked-glass chamber
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.28,
      metalness: 0.82,
    });
    const rimH = 0.14;
    const rimT = 0.16;
    const hRimGeom = createRoundedBoxGeometry(
      this.cols + rimT * 2,
      rimH,
      rimT,
      0.03,
      1,
    );
    const vRimGeom = createRoundedBoxGeometry(
      rimT,
      rimH,
      this.rows + rimT * 2,
      0.03,
      1,
    );
    for (const sign of [-1, 1]) {
      const hRim = new THREE.Mesh(hRimGeom, steelMat);
      hRim.position.set(0, 0.04, sign * (this.rows / 2 + rimT / 2));
      hRim.castShadow = true;
      hRim.receiveShadow = true;
      this.staticGroup.add(hRim);

      const vRim = new THREE.Mesh(vRimGeom, steelMat);
      vRim.position.set(sign * (this.cols / 2 + rimT / 2), 0.04, 0);
      vRim.castShadow = true;
      vRim.receiveShadow = true;
      this.staticGroup.add(vRim);
    }

    // Interior recessed dark floor grid pads
    const padGeom = createRoundedBoxGeometry(0.92, 0.04, 0.92, 0.03, 1);
    const padMatA = new THREE.MeshStandardMaterial({
      color: 0x111827,
      roughness: 0.62,
      metalness: 0.2,
    });
    const padMatB = new THREE.MeshStandardMaterial({
      color: 0x0b1220,
      roughness: 0.62,
      metalness: 0.2,
    });
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = this.gridToWorld(r, c);
        const pad = new THREE.Mesh(padGeom, (r + c) % 2 === 0 ? padMatA : padMatB);
        pad.position.set(wx, 0.0, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);
      }
    }

    // Smoked dark translucent glass box housing
    const glassGeom = createRoundedBoxGeometry(
      this.cols + 0.04,
      BOX_HEIGHT,
      this.rows + 0.04,
      0.06,
      2,
    );
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0x0f172a,
      roughness: 0.14,
      metalness: 0.1,
      transmission: 0.25,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      clearcoat: 0.85,
      clearcoatRoughness: 0.12,
    });
    const glassMesh = new THREE.Mesh(glassGeom, glassMat);
    glassMesh.position.y = BOX_HEIGHT * 0.5 + 0.02;
    this.staticGroup.add(glassMesh);

    // Subtle glowing cyan wireframe outline on top of smoked glass box
    const edgeBoxGeom = new THREE.BoxGeometry(
      this.cols + 0.04,
      BOX_HEIGHT,
      this.rows + 0.04,
    );
    const edgeLines = new THREE.LineSegments(
      new THREE.EdgesGeometry(edgeBoxGeom),
      new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.35,
      }),
    );
    edgeBoxGeom.dispose();
    edgeLines.position.y = BOX_HEIGHT * 0.5 + 0.02;
    this.staticGroup.add(edgeLines);

    // Build all border port emitters (T/B/L/R)
    const portNames: string[] = [];
    for (let c = 0; c < this.cols; c++) portNames.push(`T${c}`);
    for (let c = 0; c < this.cols; c++) portNames.push(`B${c}`);
    for (let r = 0; r < this.rows; r++) portNames.push(`L${r}`);
    for (let r = 0; r < this.rows; r++) portNames.push(`R${r}`);

    for (const port of portNames) {
      const info = this.portWorldInfo(port);
      const housingMat = new THREE.MeshStandardMaterial({
        color: 0x334155,
        roughness: 0.35,
        metalness: 0.72,
      });
      const housing = new THREE.Mesh(this.portHousingGeom!, housingMat);
      housing.position.set(info.wx, 0.12, info.wz);
      housing.rotation.y = info.rotY;
      housing.castShadow = true;
      housing.receiveShadow = true;
      this.portsGroup.add(housing);

      const emitterMat = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: 0.25,
        metalness: 0.45,
      });
      const emitter = new THREE.Mesh(this.portEmitterGeom!, emitterMat);
      emitter.position.set(info.wx, 0.24, info.wz);
      this.portsGroup.add(emitter);

      const badgeMesh = new THREE.Mesh(
        this.badgePlaneGeom!,
        this.getOutcomeBadgeMaterial(".", "IDLE", null),
      );
      badgeMesh.rotation.x = -Math.PI / 2;
      badgeMesh.position.set(info.wx, 0.34, info.wz);
      badgeMesh.visible = false;
      this.portsGroup.add(badgeMesh);

      const idLabel = new THREE.Mesh(
        this.portLabelPlaneGeom!,
        this.getPortIdMaterial(port),
      );
      idLabel.rotation.x = -Math.PI / 2;
      idLabel.position.set(info.lx, 0.01, info.lz);
      this.portsGroup.add(idLabel);

      this.portVisuals.set(port, {
        port,
        housingMat,
        emitterMat,
        badgeMesh,
        worldX: info.wx,
        worldZ: info.wz,
      });
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as BlackBoxState;
    const meta = (snapshot.meta ?? {}) as BlackBoxMeta;
    const hint = (snapshot.anim_hint ?? {}) as BlackBoxHint;

    this.solved = Boolean(meta.solved);
    this.failed = Boolean(meta.failed);

    const nextSig = buildBlackBoxSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.portVisuals.size === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const curRays = st.rays ?? [];
    const isCrossLevelReset =
      boardRebuilt ||
      animateMs <= 0 ||
      curRays.length < this.prevRayCount ||
      (meta.total_steps ?? 0) === 0;
    this.prevRayCount = curRays.length;

    // 1. Update border port emitters & badges
    const portsMap = st.ports ?? {};
    for (const [port, pv] of this.portVisuals.entries()) {
      const mark = portsMap[port];
      if (!mark) {
        pv.housingMat.color.setHex(0x334155);
        pv.emitterMat.color.setHex(0x1e293b);
        pv.emitterMat.emissive.setHex(0x000000);
        pv.emitterMat.emissiveIntensity = 0;
        pv.badgeMesh.visible = false;
        continue;
      }
      const hex = rayOutcomeColor(mark.outcome, mark.detour_id);
      pv.housingMat.color.setHex(0x475569);
      pv.emitterMat.color.setHex(hex);
      pv.emitterMat.emissive.setHex(hex);
      pv.emitterMat.emissiveIntensity =
        hint.type === "fire" && (hint.port === port || hint.exit_port === port)
          ? 1.25
          : 0.78;
      pv.badgeMesh.material = this.getOutcomeBadgeMaterial(
        mark.label,
        mark.outcome,
        mark.detour_id,
      );
      pv.badgeMesh.visible = true;
    }

    // 2. Update floating cyan guess markers & submitted rings
    disposeObject3D(this.guessesGroup);
    this.guessesGroup.clear();
    this.guessMeshes.clear();

    for (const [r, c] of st.guesses ?? []) {
      const [wx, wz] = this.gridToWorld(r, c);
      const grp = new THREE.Group();
      grp.position.set(wx, 0.25, wz);

      const oct = new THREE.Mesh(this.guessOctGeom!, this.guessCoreMat!);
      oct.castShadow = true;
      grp.add(oct);

      const ring = new THREE.Mesh(this.guessRingGeom!, this.guessRingMat!);
      ring.position.y = -0.14;
      grp.add(ring);

      this.guessesGroup.add(grp);
      this.guessMeshes.set(`${r},${c}`, grp);
    }

    if (Array.isArray(st.submitted_atoms)) {
      const subMat = this.solved ? this.submittedPassMat! : this.submittedFailMat!;
      for (const [r, c] of st.submitted_atoms) {
        const [wx, wz] = this.gridToWorld(r, c);
        const ring = new THREE.Mesh(this.submittedRingGeom!, subMat);
        ring.position.set(wx, 0.06, wz);
        this.guessesGroup.add(ring);
      }
    }

    // 3. Reveal secret atoms ONLY when st.atoms is present (reveal_secret / truth overlay)
    disposeObject3D(this.secretGroup);
    this.secretGroup.clear();
    this.atomMeshes = [];

    if (Array.isArray(st.atoms)) {
      const coreMat = this.solved ? this.atomCoreSolvedMat! : this.atomCoreMat!;
      for (const [r, c] of st.atoms) {
        const [wx, wz] = this.gridToWorld(r, c);
        const atomGrp = new THREE.Group();
        atomGrp.position.set(wx, 0.3, wz);

        const core = new THREE.Mesh(this.atomCoreGeom!, coreMat);
        core.castShadow = true;
        atomGrp.add(core);

        const haloA = new THREE.Mesh(this.atomHaloGeom!, this.atomHaloMat!);
        haloA.rotation.x = Math.PI / 3;
        atomGrp.add(haloA);

        const haloB = new THREE.Mesh(this.atomHaloGeom!, this.atomHaloMat!);
        haloB.rotation.x = -Math.PI / 3;
        haloB.rotation.y = Math.PI / 4;
        atomGrp.add(haloB);

        this.secretGroup.add(atomGrp);
        this.atomMeshes.push(atomGrp);
      }
    }

    // 4. Reveal internal laser tubes ONLY when st.ray_paths is explicitly present!
    disposeObject3D(this.raysGroup);
    this.raysGroup.clear();
    this.laserPaths = [];

    const nextRayKeys = new Set<string>();
    if (Array.isArray(st.ray_paths)) {
      st.ray_paths.forEach((rp, idx) => {
        nextRayKeys.add(rp.port);
        const isNew = !isCrossLevelReset && !this.prevRayPathKeys.has(rp.port);
        const laserVis = this.buildLaserPathVisual(rp, idx, isNew);
        if (laserVis) {
          this.raysGroup.add(laserVis.group);
          this.laserPaths.push(laserVis);
        }
      });
    }
    this.prevRayPathKeys = nextRayKeys;

    this.animElapsed = 0;
    this.animDuration = !isCrossLevelReset && animateMs > 0 ? Math.max(0.08, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private buildLaserPathVisual(
    rp: BlackBoxRayPath,
    idx: number,
    isNew: boolean,
  ): LaserSegmentVisual | null {
    const ptsRaw = rp.path ?? [];
    if (ptsRaw.length === 0) return null;

    const colorHex = rayOutcomeColor(rp.result, rp.detour_id);
    const mat = this.getLaserMaterial(colorHex);
    const grp = new THREE.Group();

    const points: THREE.Vector3[] = [];
    if (ptsRaw.length === 1) {
      // Border edge reflection right at the entry port mouth (never enters interior)
      const info = this.portWorldInfo(rp.port);
      const pEntry = new THREE.Vector3(info.wx, LASER_Y, info.wz);
      const pBounce = new THREE.Vector3(info.nozzleX, LASER_Y + 0.08, info.nozzleZ);
      const pExit = new THREE.Vector3(info.wx, LASER_Y + 0.02, info.wz);
      points.push(pEntry, pBounce, pExit);
    } else {
      ptsRaw.forEach(([r, c], i) => {
        const [wx, wz] = this.gridToWorld(r, c);
        if (i === 0) {
          const info = this.portWorldInfo(rp.port);
          points.push(new THREE.Vector3(info.wx, LASER_Y, info.wz));
        } else if (i === ptsRaw.length - 1 && rp.exit_port) {
          const info = this.portWorldInfo(rp.exit_port);
          points.push(new THREE.Vector3(info.wx, LASER_Y, info.wz));
        } else {
          points.push(new THREE.Vector3(wx, LASER_Y, wz));
        }
      });
    }

    const cumLen: number[] = [0];
    let totalLen = 0;
    for (let i = 0; i < points.length - 1; i++) {
      const seg = new THREE.Mesh(this.unitCylinderGeom!, mat);
      orientCylinderBetween(seg, points[i], points[i + 1], 0.042);
      grp.add(seg);

      const joint = new THREE.Mesh(this.laserJointGeom!, mat);
      joint.position.copy(points[i]);
      grp.add(joint);

      totalLen += points[i].distanceTo(points[i + 1]);
      cumLen.push(totalLen);
    }
    const lastJoint = new THREE.Mesh(this.laserJointGeom!, mat);
    lastJoint.position.copy(points[points.length - 1]);
    grp.add(lastJoint);

    const photonMesh = new THREE.Mesh(this.photonGeom!, this.photonMat!);
    photonMesh.position.copy(points[0]);
    grp.add(photonMesh);

    return {
      group: grp,
      points,
      cumLen,
      totalLen: Math.max(0.01, totalLen),
      photonMesh,
      speed: 2.8,
      phaseOffset: idx * 0.37,
      isNew,
    };
  }

  private samplePathPoint(vis: LaserSegmentVisual, frac: number): THREE.Vector3 {
    const targetDist = clamp(frac, 0, 1) * vis.totalLen;
    const { points, cumLen } = vis;
    for (let i = 0; i < points.length - 1; i++) {
      if (targetDist <= cumLen[i + 1] + 1e-6) {
        const segLen = Math.max(1e-6, cumLen[i + 1] - cumLen[i]);
        const localT = clamp((targetDist - cumLen[i]) / segLen, 0, 1);
        return new THREE.Vector3().lerpVectors(points[i], points[i + 1], localT);
      }
    }
    return points[points.length - 1].clone();
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);
    for (const vis of this.laserPaths) {
      if (vis.isNew && t < 1) {
        const s = lerp(0.15, 1.0, eased);
        vis.group.scale.set(s, 1, s);
      } else {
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

    // Gentle hover & spin on floating guess octahedra
    let gIdx = 0;
    for (const grp of this.guessMeshes.values()) {
      grp.position.y = 0.25 + Math.sin(this.clockSec * 2.6 + gIdx * 0.7) * 0.035;
      grp.rotation.y = this.clockSec * 1.1 + gIdx * 0.5;
      gIdx++;
    }

    // Orbiting atom halos when revealed
    this.atomMeshes.forEach((atomGrp, idx) => {
      atomGrp.rotation.y = this.clockSec * 1.4 + idx;
      const pulse = 1.0 + 0.06 * Math.sin(this.clockSec * 4.0 + idx);
      atomGrp.scale.set(pulse, pulse, pulse);
    });

    // Traveling luminous photon pulses along revealed laser tubes
    for (const vis of this.laserPaths) {
      const frac = ((this.clockSec * vis.speed) / vis.totalLen + vis.phaseOffset) % 1;
      const pos = this.samplePathPoint(vis, frac);
      vis.photonMesh.position.copy(pos);
    }

    if (this.failed) {
      for (const pv of this.portVisuals.values()) {
        if (pv.badgeMesh.visible) {
          pv.emitterMat.emissiveIntensity = 0.65 + 0.25 * Math.sin(this.clockSec * 5.0);
        }
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.portHousingGeom?.dispose();
    this.portEmitterGeom?.dispose();
    this.portLabelPlaneGeom?.dispose();
    this.badgePlaneGeom?.dispose();
    this.guessOctGeom?.dispose();
    this.guessRingGeom?.dispose();
    this.submittedRingGeom?.dispose();
    this.atomCoreGeom?.dispose();
    this.atomHaloGeom?.dispose();
    this.unitCylinderGeom?.dispose();
    this.laserJointGeom?.dispose();
    this.photonGeom?.dispose();

    this.guessCoreMat?.dispose();
    this.guessRingMat?.dispose();
    this.submittedPassMat?.dispose();
    this.submittedFailMat?.dispose();
    this.atomCoreMat?.dispose();
    this.atomCoreSolvedMat?.dispose();
    this.atomHaloMat?.dispose();
    this.photonMat?.dispose();

    this.portHousingGeom = null;
    this.portEmitterGeom = null;
    this.portLabelPlaneGeom = null;
    this.badgePlaneGeom = null;
    this.guessOctGeom = null;
    this.guessRingGeom = null;
    this.submittedRingGeom = null;
    this.atomCoreGeom = null;
    this.atomHaloGeom = null;
    this.unitCylinderGeom = null;
    this.laserJointGeom = null;
    this.photonGeom = null;

    this.guessCoreMat = null;
    this.guessRingMat = null;
    this.submittedPassMat = null;
    this.submittedFailMat = null;
    this.atomCoreMat = null;
    this.atomCoreSolvedMat = null;
    this.atomHaloMat = null;
    this.photonMat = null;

    disposeSharedMaterialMap(this.portLabelMaterials);
    disposeSharedMaterialMap(this.badgeMaterials);
    disposeSharedMaterialMap(this.laserMaterials);

    this.portVisuals.clear();
    this.guessMeshes.clear();
    this.atomMeshes = [];
    this.laserPaths = [];
  }
}

registerScene("blackbox", () => new BlackBoxSceneRenderer());
