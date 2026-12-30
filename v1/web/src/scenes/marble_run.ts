import * as THREE from "three";
import {
  clamp,
  createRoundedBoxGeometry,
  disposeObject3D,
  easeInOutCubic,
  easeOutCubic,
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

export type MarbleRunBlockKind =
  | "straight"
  | "turn"
  | "drop"
  | "ramp"
  | "cross"
  | "spacer";

export interface VoxelCoord {
  r: number;
  c: number;
  z: number;
}

export interface StartVoxel extends VoxelCoord {
  exit_face: string;
}

export interface GoalVoxel extends VoxelCoord {
  entry_face: string;
}

export interface PlacedVoxelBlock extends VoxelCoord {
  kind: MarbleRunBlockKind;
  rot: number;
}

export interface SimPathNode extends VoxelCoord {
  entry_face: string | null;
  exit_face: string | null;
  momentum: number;
}

export interface LastSimPayload {
  ok: boolean;
  reason: string;
  checkpoints_hit?: VoxelCoord[];
  stop_voxel?: VoxelCoord;
  stop_face?: string | null;
  final_momentum?: number;
  path?: SimPathNode[];
}

export interface BallPosPayload {
  x: number;
  y: number;
  z: number;
  progress: number;
}

export interface MarbleRunState {
  rows: number;
  cols: number;
  layers: number;
  max_momentum: number;
  start: StartVoxel;
  goal: GoalVoxel;
  obstacles: VoxelCoord[];
  checkpoints: VoxelCoord[];
  blocks: PlacedVoxelBlock[];
  inventory_remaining?: Record<string, number>;
  last_sim?: LastSimPayload | null;
  ball_pos?: BallPosPayload | null;
}

interface MarbleRunMeta {
  placed_count?: number;
  remaining_total?: number;
  checkpoints_total?: number;
  checkpoints_hit?: number;
  sim_count?: number;
  total_steps?: number;
  solved?: boolean;
}

interface MarbleRunHint {
  type?: string;
  changed?: VoxelCoord[];
  sim_path?: SimPathNode[];
}

interface BlockVisual {
  key: string;
  kind: MarbleRunBlockKind;
  rot: number;
  coord: VoxelCoord;
  group: THREE.Group;
  popActive: boolean;
}

interface CheckpointVisual {
  key: string;
  coord: VoxelCoord;
  ring: THREE.Mesh;
  mat: THREE.MeshStandardMaterial;
  baseY: number;
  hit: boolean;
}

const CELL_SIZE = 1.0;
const BASE_TOP_Y = 0.08;
const SPHERE_RADIUS = 0.175;
const CROSS_UPPER_Y = 0.2;
const CROSS_LOWER_Y = -0.14;

function coordKey(r: number, c: number, z: number): string {
  return `${r},${c},${z}`;
}

function faceVector(face: string | null | undefined): [number, number, number] {
  switch (face) {
    case "N":
      return [0, 0, -1];
    case "E":
      return [1, 0, 0];
    case "S":
      return [0, 0, 1];
    case "W":
      return [-1, 0, 0];
    case "T":
      return [0, 1, 0];
    case "B":
      return [0, -1, 0];
    default:
      return [0, 0, 0];
  }
}

function yawForFace(face: string): number {
  switch (face) {
    case "E":
      return 0;
    case "S":
      return -Math.PI * 0.5;
    case "W":
      return Math.PI;
    case "N":
      return Math.PI * 0.5;
    default:
      return 0;
  }
}

function normalizeRot(kind: MarbleRunBlockKind, rot: number): number {
  const safe = Number.isFinite(rot) ? ((Math.round(rot / 90) * 90) % 360 + 360) % 360 : 0;
  if (kind === "cross" || kind === "spacer") return 0;
  if (kind === "straight") return safe % 180;
  return safe;
}

/**
 * Compute a deterministic structural signature for the immutable puzzle geometry.
 */
export function buildMarbleRunSignature(snapshot: Snapshot): string {
  const st = (snapshot.state ?? {}) as unknown as Partial<MarbleRunState>;
  const rows = Math.max(1, Number(st.rows) || 4);
  const cols = Math.max(1, Number(st.cols) || 4);
  const layers = Math.max(1, Number(st.layers) || 3);
  const maxMom = Math.max(1, Number(st.max_momentum) || 3);
  const s = st.start
    ? `${st.start.r},${st.start.c},${st.start.z},${st.start.exit_face}`
    : "none";
  const g = st.goal
    ? `${st.goal.r},${st.goal.c},${st.goal.z},${st.goal.entry_face}`
    : "none";
  const obs = (Array.isArray(st.obstacles) ? st.obstacles : [])
    .map((o) => `${o.r},${o.c},${o.z}`)
    .sort()
    .join(";");
  const cps = (Array.isArray(st.checkpoints) ? st.checkpoints : [])
    .map((cp) => `${cp.r},${cp.c},${cp.z}`)
    .sort()
    .join(";");
  return `${rows}x${cols}x${layers}|m:${maxMom}|s:${s}|g:${g}|o:${obs}|cp:${cps}`;
}

export class MarbleRunSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private blocksGroup = new THREE.Group();
  private checkpointsGroup = new THREE.Group();
  private trailGroup = new THREE.Group();

  private blockVisuals = new Map<string, BlockVisual>();
  private checkpointVisuals: CheckpointVisual[] = [];
  private labelMaterials = new Map<string, THREE.MeshStandardMaterial>();

  private sphereMesh: THREE.Mesh | null = null;
  private sphereMat: THREE.MeshStandardMaterial | null = null;
  private statusRingMesh: THREE.Mesh | null = null;
  private statusRingMat: THREE.MeshStandardMaterial | null = null;
  private goalGlowMat: THREE.MeshStandardMaterial | null = null;

  // Shared geometries (userData.shared = true)
  private padGeom: THREE.BufferGeometry | null = null;
  private labelPlaneGeom: THREE.BufferGeometry | null = null;
  private obstacleGeom: THREE.BufferGeometry | null = null;
  private obstacleBandGeom: THREE.BufferGeometry | null = null;
  private fixedBodyGeom: THREE.BufferGeometry | null = null;
  private spacerGeom: THREE.BufferGeometry | null = null;
  private spacerBandGeom: THREE.BufferGeometry | null = null;
  private straightBaseGeom: THREE.BufferGeometry | null = null;
  private straightWallGeom: THREE.BufferGeometry | null = null;
  private straightGrooveGeom: THREE.BufferGeometry | null = null;
  private straightRailGeom: THREE.BufferGeometry | null = null;
  private turnBaseGeom: THREE.BufferGeometry | null = null;
  private turnArcGeom: THREE.BufferGeometry | null = null;
  private turnOuterXGeom: THREE.BufferGeometry | null = null;
  private turnOuterZGeom: THREE.BufferGeometry | null = null;
  private turnInnerPostGeom: THREE.BufferGeometry | null = null;
  private shellGlassGeom: THREE.BufferGeometry | null = null;
  private dropShaftGeom: THREE.BufferGeometry | null = null;
  private dropFunnelGeom: THREE.BufferGeometry | null = null;
  private dropIntakeGeom: THREE.BufferGeometry | null = null;
  private chevronGeom: THREE.BufferGeometry | null = null;
  private rampChuteGeom: THREE.BufferGeometry | null = null;
  private rampFunnelGeom: THREE.BufferGeometry | null = null;
  private crossUpperTroughGeom: THREE.BufferGeometry | null = null;
  private crossUpperRailGeom: THREE.BufferGeometry | null = null;
  private crossTunnelGeom: THREE.BufferGeometry | null = null;
  private crossCollarGeom: THREE.BufferGeometry | null = null;
  private checkpointRingGeom: THREE.BufferGeometry | null = null;

  // Shared materials (userData.shared = true)
  private padMatA: THREE.MeshStandardMaterial | null = null;
  private padMatB: THREE.MeshStandardMaterial | null = null;
  private obstacleMat: THREE.MeshStandardMaterial | null = null;
  private obstacleBandMat: THREE.MeshStandardMaterial | null = null;
  private startMat: THREE.MeshStandardMaterial | null = null;
  private startAccentMat: THREE.MeshStandardMaterial | null = null;
  private goalMat: THREE.MeshStandardMaterial | null = null;
  private portDarkMat: THREE.MeshStandardMaterial | null = null;
  private woodMat: THREE.MeshStandardMaterial | null = null;
  private woodTranslucentMat: THREE.MeshStandardMaterial | null = null;
  private crossWoodMat: THREE.MeshStandardMaterial | null = null;
  private spacerMat: THREE.MeshStandardMaterial | null = null;
  private spacerBandMat: THREE.MeshStandardMaterial | null = null;
  private grooveMat: THREE.MeshStandardMaterial | null = null;
  private brassMat: THREE.MeshStandardMaterial | null = null;
  private shaftMat: THREE.MeshStandardMaterial | null = null;
  private dropAccentMat: THREE.MeshStandardMaterial | null = null;
  private rampChuteMat: THREE.MeshStandardMaterial | null = null;
  private rampAccentMat: THREE.MeshStandardMaterial | null = null;
  private crossTunnelMat: THREE.MeshStandardMaterial | null = null;
  private crossCollarMat: THREE.MeshStandardMaterial | null = null;
  private ghostPostMat: THREE.MeshStandardMaterial | null = null;

  private rows = 4;
  private cols = 4;
  private layers = 3;
  private signature = "";
  private solved = false;
  private lastSimFailed = false;
  private clockSec = 0;

  // Block pop animation state
  private popElapsed = 0;
  private popDuration = 0;

  // Sphere animation polyline state
  private hasBall = false;
  private ballWaypoints: THREE.Vector3[] = [];
  private ballCumLengths: number[] = [];
  private ballTotalLen = 0;
  private ballAnimElapsed = 0;
  private ballAnimDuration = 0;
  private currentBallWorld = new THREE.Vector3();
  private lastTrailKey = "";

  // Scratch vectors / colors
  private readonly tmpVec = new THREE.Vector3();
  private readonly goldColor = new THREE.Color(0xfbbf24);
  private readonly hitColor = new THREE.Color(0x34d399);
  private readonly failColor = new THREE.Color(0xef4444);
  private readonly solveColor = new THREE.Color(0x10b981);

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = (snapshot.state ?? {}) as unknown as Partial<MarbleRunState>;
    const span = this.computeSpan(st);
    const layers = Math.max(2, Number(st.layers) || 3);

    setupStudioLighting(scene, {
      backgroundHex: 0x0c1322,
      fogHex: 0x0c1322,
      fogNear: span * 3.4,
      fogFar: span * 8.5,
      keyPosition: [span * 1.15, layers * 1.6 + span * 1.4, span * 1.25],
      keyIntensity: 1.5,
      shadowExtent: Math.max(8, span + layers * 0.8),
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.blocksGroup);
    this.root.add(this.checkpointsGroup);
    this.root.add(this.trailGroup);

    this.initSharedAssets();
    this.initBallAndRing();
    this.rebuildStaticBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  private computeSpan(st: Partial<MarbleRunState>): number {
    const rows = Math.max(2, Number(st.rows) || 4);
    const cols = Math.max(2, Number(st.cols) || 4);
    const layers = Math.max(1, Number(st.layers) || 3);
    return Math.max(5.5, rows + 1.5, cols + 1.5, layers * 1.45 + 1.5);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = (snapshot.state ?? {}) as unknown as Partial<MarbleRunState>;
    const span = this.computeSpan(st);
    const layers = Math.max(1, Number(st.layers) || 3);
    const centerY = BASE_TOP_Y + layers * 0.44;
    return {
      position: [span * 0.92, centerY + span * 0.88, span * 1.18],
      target: [0, centerY, 0],
      fov: 40,
      maxPolarAngle: Math.PI * 0.48,
    };
  }

  private voxelToWorld(r: number, c: number, z: number, out?: THREE.Vector3): THREE.Vector3 {
    const x = (c - (this.cols - 1) * 0.5) * CELL_SIZE;
    const y = BASE_TOP_Y + (z + 0.5) * CELL_SIZE;
    const zW = (r - (this.rows - 1) * 0.5) * CELL_SIZE;
    if (out) {
      return out.set(x, y, zW);
    }
    return new THREE.Vector3(x, y, zW);
  }

  private markShared<T extends THREE.BufferGeometry | THREE.Material>(asset: T): T {
    asset.userData.shared = true;
    return asset;
  }

  private initSharedAssets(): void {
    this.padGeom = this.markShared(createRoundedBoxGeometry(0.95, 0.04, 0.95, 0.025, 1));
    this.labelPlaneGeom = this.markShared(new THREE.PlaneGeometry(0.56, 0.34));

    this.obstacleGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.96, 0.94, 0.055, 2));
    this.obstacleBandGeom = this.markShared(new THREE.BoxGeometry(0.96, 0.12, 0.96));
    this.fixedBodyGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.96, 0.94, 0.07, 2));

    this.spacerGeom = this.markShared(createRoundedBoxGeometry(0.9, 0.94, 0.9, 0.06, 2));
    this.spacerBandGeom = this.markShared(new THREE.BoxGeometry(0.92, 0.08, 0.92));

    // Straight (rot=0: W <-> E along X)
    this.straightBaseGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.56, 0.94, 0.045, 2));
    this.straightWallGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.4, 0.24, 0.035, 1));
    this.straightGrooveGeom = this.markShared(new THREE.BoxGeometry(0.95, 0.08, 0.44));
    this.straightRailGeom = this.markShared(new THREE.BoxGeometry(0.94, 0.035, 0.04));

    // Turn (rot=0: N <-> E)
    this.turnBaseGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.56, 0.94, 0.045, 2));
    this.turnArcGeom = this.markShared(
      new THREE.TorusGeometry(0.47, 0.095, 10, 18, Math.PI * 0.5),
    );
    this.turnOuterXGeom = this.markShared(createRoundedBoxGeometry(0.94, 0.4, 0.22, 0.035, 1));
    this.turnOuterZGeom = this.markShared(createRoundedBoxGeometry(0.22, 0.4, 0.72, 0.035, 1));
    this.turnInnerPostGeom = this.markShared(createRoundedBoxGeometry(0.22, 0.4, 0.22, 0.04, 1));

    // Translucent outer housing for drop / ramp / cross
    this.shellGlassGeom = this.markShared(createRoundedBoxGeometry(0.93, 0.95, 0.93, 0.06, 2));

    // Drop (rot=0: W -> B, T -> B)
    this.dropShaftGeom = this.markShared(new THREE.CylinderGeometry(0.21, 0.21, 0.96, 18));
    this.dropFunnelGeom = this.markShared(new THREE.TorusGeometry(0.24, 0.05, 10, 20));
    this.dropIntakeGeom = this.markShared(new THREE.BoxGeometry(0.5, 0.22, 0.34));
    this.chevronGeom = this.markShared(new THREE.ConeGeometry(0.11, 0.22, 4));

    // Ramp (rot=0: T -> E)
    const rampCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0.46, 0),
      new THREE.Vector3(0.03, 0.22, 0),
      new THREE.Vector3(0.2, 0.04, 0),
      new THREE.Vector3(0.47, 0.0, 0),
    ]);
    this.rampChuteGeom = this.markShared(new THREE.TubeGeometry(rampCurve, 14, 0.145, 12, false));
    this.rampFunnelGeom = this.markShared(new THREE.TorusGeometry(0.21, 0.042, 10, 18));

    // Cross (rot=0: W<->E upper groove + N<->S lower orthogonal tunnel)
    this.crossUpperTroughGeom = this.markShared(new THREE.BoxGeometry(0.95, 0.1, 0.38));
    this.crossUpperRailGeom = this.markShared(new THREE.BoxGeometry(0.94, 0.16, 0.07));
    this.crossTunnelGeom = this.markShared(new THREE.CylinderGeometry(0.16, 0.16, 0.95, 16));
    this.crossCollarGeom = this.markShared(new THREE.TorusGeometry(0.18, 0.04, 8, 16));

    // Checkpoint hovering torus ring
    this.checkpointRingGeom = this.markShared(new THREE.TorusGeometry(0.32, 0.048, 12, 28));

    // Materials
    this.padMatA = this.markShared(
      new THREE.MeshStandardMaterial({ color: 0xd6b588, roughness: 0.72, metalness: 0.04 }),
    );
    this.padMatB = this.markShared(
      new THREE.MeshStandardMaterial({ color: 0xc8a474, roughness: 0.76, metalness: 0.04 }),
    );
    this.obstacleMat = this.markShared(
      new THREE.MeshStandardMaterial({ color: 0x2a3444, roughness: 0.85, metalness: 0.14 }),
    );
    this.obstacleBandMat = this.markShared(
      new THREE.MeshStandardMaterial({ color: 0x1a2230, roughness: 0.75, metalness: 0.22 }),
    );
    this.startMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x0891b2,
        emissive: 0x06b6d4,
        emissiveIntensity: 0.28,
        roughness: 0.3,
        metalness: 0.32,
      }),
    );
    this.startAccentMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x67e8f9,
        emissive: 0x22d3ee,
        emissiveIntensity: 0.55,
        roughness: 0.22,
        metalness: 0.35,
      }),
    );
    this.goalMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x059669,
        emissive: 0x10b981,
        emissiveIntensity: 0.28,
        roughness: 0.3,
        metalness: 0.32,
      }),
    );
    this.portDarkMat = this.markShared(
      new THREE.MeshStandardMaterial({ color: 0x090f1a, roughness: 0.9, metalness: 0.1 }),
    );
    this.woodMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xd9a05b,
        roughness: 0.52,
        metalness: 0.05,
      }),
    );
    this.woodTranslucentMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xe3b170,
        roughness: 0.36,
        metalness: 0.05,
        transparent: true,
        opacity: 0.62,
        depthWrite: false,
      }),
    );
    this.crossWoodMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xe6a84c,
        roughness: 0.32,
        metalness: 0.08,
        transparent: true,
        opacity: 0.52,
        depthWrite: false,
      }),
    );
    this.spacerMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x9ca3af,
        roughness: 0.78,
        metalness: 0.06,
      }),
    );
    this.spacerBandMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x64748b,
        roughness: 0.72,
        metalness: 0.14,
      }),
    );
    this.grooveMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x4b2e19,
        roughness: 0.42,
        metalness: 0.18,
      }),
    );
    this.brassMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        roughness: 0.28,
        metalness: 0.65,
      }),
    );
    this.shaftMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x1e1b2e,
        roughness: 0.38,
        metalness: 0.35,
      }),
    );
    this.dropAccentMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xe879f9,
        emissive: 0xc026d3,
        emissiveIntensity: 0.45,
        roughness: 0.28,
        metalness: 0.3,
      }),
    );
    this.rampChuteMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x3b82f6,
        emissive: 0x1d4ed8,
        emissiveIntensity: 0.25,
        roughness: 0.28,
        metalness: 0.52,
      }),
    );
    this.rampAccentMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x7dd3fc,
        emissive: 0x38bdf8,
        emissiveIntensity: 0.45,
        roughness: 0.25,
        metalness: 0.35,
      }),
    );
    this.crossTunnelMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x78350f,
        roughness: 0.35,
        metalness: 0.42,
      }),
    );
    this.crossCollarMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0xfbbf24,
        emissive: 0xd97706,
        emissiveIntensity: 0.35,
        roughness: 0.26,
        metalness: 0.6,
      }),
    );
    this.ghostPostMat = this.markShared(
      new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.6,
        metalness: 0.2,
        transparent: true,
        opacity: 0.32,
      }),
    );
  }

  private initBallAndRing(): void {
    this.sphereMat = new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      metalness: 0.94,
      roughness: 0.1,
      emissive: 0x000000,
      emissiveIntensity: 0,
    });
    this.sphereMesh = new THREE.Mesh(
      new THREE.SphereGeometry(SPHERE_RADIUS, 24, 18),
      this.sphereMat,
    );
    this.sphereMesh.castShadow = true;
    this.sphereMesh.visible = false;
    this.root.add(this.sphereMesh);

    this.statusRingMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 0.85,
      roughness: 0.25,
      transparent: true,
      opacity: 0.9,
    });
    this.statusRingMesh = new THREE.Mesh(
      new THREE.TorusGeometry(0.4, 0.05, 10, 28),
      this.statusRingMat,
    );
    this.statusRingMesh.rotation.x = Math.PI * 0.5;
    this.statusRingMesh.visible = false;
    this.root.add(this.statusRingMesh);
  }

  private getLabelMaterial(text: string): THREE.MeshStandardMaterial {
    const existing = this.labelMaterials.get(text);
    if (existing) return existing;
    const tex = createHiDpiCanvasTexture(128, 72, (ctx, w, h) => {
      ctx.fillStyle = "rgba(15, 23, 42, 0)";
      ctx.fillRect(0, 0, w, h);
      ctx.font = "700 36px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(text, w * 0.5, h * 0.52);
    });
    const mat = this.markShared(
      new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        roughness: 0.7,
        metalness: 0.05,
        depthWrite: false,
      }),
    );
    this.labelMaterials.set(text, mat);
    return mat;
  }

  private rebuildStaticBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.checkpointsGroup);
    this.checkpointsGroup.clear();
    this.checkpointVisuals = [];
    this.goalGlowMat = null;

    const st = (snapshot.state ?? {}) as unknown as Partial<MarbleRunState>;
    this.rows = Math.max(1, Number(st.rows) || 4);
    this.cols = Math.max(1, Number(st.cols) || 4);
    this.layers = Math.max(1, Number(st.layers) || 3);
    this.signature = buildMarbleRunSignature(snapshot);

    // Outer dark slate plinth with oak inner deck
    const outerW = this.cols + 1.15;
    const outerD = this.rows + 1.15;
    const plinth = new THREE.Mesh(
      createRoundedBoxGeometry(outerW, 0.24, outerD, 0.08, 2),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.65, metalness: 0.18 }),
    );
    plinth.position.y = -0.08;
    plinth.receiveShadow = true;
    this.staticGroup.add(plinth);

    const trim = new THREE.Mesh(
      createRoundedBoxGeometry(this.cols + 0.16, 0.06, this.rows + 0.16, 0.03, 1),
      new THREE.MeshStandardMaterial({ color: 0x7c5c3e, roughness: 0.7, metalness: 0.06 }),
    );
    trim.position.y = 0.04;
    trim.receiveShadow = true;
    this.staticGroup.add(trim);

    // Subtle oak checkerboard floor tiles
    if (this.padGeom && this.padMatA && this.padMatB) {
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const pad = new THREE.Mesh(
            this.padGeom,
            (r + c) % 2 === 0 ? this.padMatA : this.padMatB,
          );
          const x = (c - (this.cols - 1) * 0.5) * CELL_SIZE;
          const zW = (r - (this.rows - 1) * 0.5) * CELL_SIZE;
          pad.position.set(x, BASE_TOP_Y - 0.02, zW);
          pad.receiveShadow = true;
          this.staticGroup.add(pad);
        }
      }
    }

    // Coordinate border labels (r0.., c0..)
    if (this.labelPlaneGeom) {
      for (let c = 0; c < this.cols; c++) {
        const lbl = new THREE.Mesh(this.labelPlaneGeom, this.getLabelMaterial(`c${c}`));
        lbl.rotation.x = -Math.PI * 0.5;
        lbl.position.set(
          (c - (this.cols - 1) * 0.5) * CELL_SIZE,
          0.048,
          this.rows * 0.5 + 0.34,
        );
        this.staticGroup.add(lbl);
      }
      for (let r = 0; r < this.rows; r++) {
        const lbl = new THREE.Mesh(this.labelPlaneGeom, this.getLabelMaterial(`r${r}`));
        lbl.rotation.x = -Math.PI * 0.5;
        lbl.position.set(
          -this.cols * 0.5 - 0.34,
          0.048,
          (r - (this.rows - 1) * 0.5) * CELL_SIZE,
        );
        this.staticGroup.add(lbl);
      }
    }

    // Subtle vertical corner height guides marking z=0..layers-1
    if (this.ghostPostMat && this.layers > 1) {
      const postH = this.layers * CELL_SIZE;
      const postGeom = new THREE.CylinderGeometry(0.018, 0.018, postH, 6);
      const tickGeom = new THREE.BoxGeometry(0.12, 0.018, 0.12);
      const halfX = this.cols * 0.5 + 0.06;
      const halfZ = this.rows * 0.5 + 0.06;
      const corners: [number, number][] = [
        [-halfX, -halfZ],
        [halfX, -halfZ],
        [-halfX, halfZ],
        [halfX, halfZ],
      ];
      for (const [cx, cz] of corners) {
        const post = new THREE.Mesh(postGeom, this.ghostPostMat);
        post.position.set(cx, BASE_TOP_Y + postH * 0.5, cz);
        this.staticGroup.add(post);
        for (let z = 1; z <= this.layers; z++) {
          const tick = new THREE.Mesh(tickGeom, this.ghostPostMat);
          tick.position.set(cx, BASE_TOP_Y + z * CELL_SIZE, cz);
          this.staticGroup.add(tick);
        }
      }
    }

    // Obstacles (matte charcoal pillars)
    if (this.obstacleGeom && this.obstacleBandGeom && this.obstacleMat && this.obstacleBandMat) {
      for (const obs of Array.isArray(st.obstacles) ? st.obstacles : []) {
        const grp = new THREE.Group();
        const body = new THREE.Mesh(this.obstacleGeom, this.obstacleMat);
        body.castShadow = true;
        body.receiveShadow = true;
        grp.add(body);
        const band = new THREE.Mesh(this.obstacleBandGeom, this.obstacleBandMat);
        grp.add(band);
        this.voxelToWorld(obs.r, obs.c, obs.z, grp.position);
        this.staticGroup.add(grp);
      }
    }

    // Start launcher voxel (cyan)
    if (st.start && this.fixedBodyGeom && this.startMat && this.startAccentMat && this.portDarkMat) {
      const grp = new THREE.Group();
      const body = new THREE.Mesh(this.fixedBodyGeom, this.startMat);
      body.castShadow = true;
      body.receiveShadow = true;
      grp.add(body);

      const orient = new THREE.Group();
      orient.rotation.y = yawForFace(st.start.exit_face);
      const port = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.14, 18), this.portDarkMat);
      port.rotation.z = Math.PI * 0.5;
      port.position.set(0.42, 0.02, 0);
      orient.add(port);

      const collar = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.045, 10, 20), this.startAccentMat);
      collar.rotation.y = Math.PI * 0.5;
      collar.position.set(0.47, 0.02, 0);
      orient.add(collar);

      if (this.chevronGeom) {
        const arrow = new THREE.Mesh(this.chevronGeom, this.startAccentMat);
        arrow.rotation.z = -Math.PI * 0.5;
        arrow.position.set(0.12, 0.52, 0);
        orient.add(arrow);
      }
      grp.add(orient);
      this.voxelToWorld(st.start.r, st.start.c, st.start.z, grp.position);
      this.staticGroup.add(grp);
    }

    // Goal catch-gate voxel (emerald)
    if (st.goal && this.fixedBodyGeom && this.goalMat && this.portDarkMat) {
      const grp = new THREE.Group();
      const body = new THREE.Mesh(this.fixedBodyGeom, this.goalMat);
      body.castShadow = true;
      body.receiveShadow = true;
      grp.add(body);

      this.goalGlowMat = new THREE.MeshStandardMaterial({
        color: 0x6ee7b7,
        emissive: 0x10b981,
        emissiveIntensity: 0.55,
        roughness: 0.22,
        metalness: 0.4,
      });

      if (st.goal.entry_face === "T") {
        const port = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.14, 18), this.portDarkMat);
        port.position.set(0, 0.43, 0);
        grp.add(port);
        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.055, 10, 22), this.goalGlowMat);
        rim.rotation.x = Math.PI * 0.5;
        rim.position.set(0, 0.48, 0);
        grp.add(rim);
      } else {
        const orient = new THREE.Group();
        orient.rotation.y = yawForFace(st.goal.entry_face);
        const port = new THREE.Mesh(
          new THREE.CylinderGeometry(0.24, 0.24, 0.14, 18),
          this.portDarkMat,
        );
        port.rotation.z = Math.PI * 0.5;
        port.position.set(0.42, 0.02, 0);
        orient.add(port);
        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.27, 0.055, 10, 22), this.goalGlowMat);
        rim.rotation.y = Math.PI * 0.5;
        rim.position.set(0.47, 0.02, 0);
        orient.add(rim);
        if (this.chevronGeom) {
          // Point inward from entry_face toward goal center
          const arrow = new THREE.Mesh(this.chevronGeom, this.goalGlowMat);
          arrow.rotation.z = Math.PI * 0.5;
          arrow.position.set(0.12, 0.52, 0);
          orient.add(arrow);
        }
        grp.add(orient);
      }

      this.voxelToWorld(st.goal.r, st.goal.c, st.goal.z, grp.position);
      this.staticGroup.add(grp);
    }

    // Checkpoints (hovering golden glowing torus rings)
    if (this.checkpointRingGeom) {
      for (const cp of Array.isArray(st.checkpoints) ? st.checkpoints : []) {
        const mat = new THREE.MeshStandardMaterial({
          color: 0xfbbf24,
          emissive: 0xf59e0b,
          emissiveIntensity: 0.72,
          roughness: 0.2,
          metalness: 0.65,
        });
        const ring = new THREE.Mesh(this.checkpointRingGeom, mat);
        const pos = this.voxelToWorld(cp.r, cp.c, cp.z);
        const baseY = pos.y + 0.34;
        ring.position.set(pos.x, baseY, pos.z);
        ring.rotation.x = Math.PI * 0.5;
        this.checkpointsGroup.add(ring);
        this.checkpointVisuals.push({
          key: coordKey(cp.r, cp.c, cp.z),
          coord: { r: cp.r, c: cp.c, z: cp.z },
          ring,
          mat,
          baseY,
          hit: false,
        });
      }
    }
  }

  private buildBlockGroup(kind: MarbleRunBlockKind, rot: number): THREE.Group {
    const outer = new THREE.Group();
    const normRot = normalizeRot(kind, rot);
    // Clockwise top-down rotation around +Y is negative angle.
    outer.rotation.y = -(normRot * Math.PI) / 180;

    if (kind === "spacer") {
      if (this.spacerGeom && this.spacerMat) {
        const body = new THREE.Mesh(this.spacerGeom, this.spacerMat);
        body.castShadow = true;
        body.receiveShadow = true;
        outer.add(body);
      }
      if (this.spacerBandGeom && this.spacerBandMat) {
        const topB = new THREE.Mesh(this.spacerBandGeom, this.spacerBandMat);
        topB.position.y = 0.26;
        outer.add(topB);
        const botB = new THREE.Mesh(this.spacerBandGeom, this.spacerBandMat);
        botB.position.y = -0.26;
        outer.add(botB);
      }
      return outer;
    }

    if (kind === "straight") {
      if (this.straightBaseGeom && this.woodMat) {
        const base = new THREE.Mesh(this.straightBaseGeom, this.woodMat);
        base.position.y = -0.2;
        base.castShadow = true;
        base.receiveShadow = true;
        outer.add(base);
      }
      if (this.straightWallGeom && this.woodMat) {
        const wallN = new THREE.Mesh(this.straightWallGeom, this.woodMat);
        wallN.position.set(0, 0.27, -0.35);
        wallN.castShadow = true;
        wallN.receiveShadow = true;
        outer.add(wallN);
        const wallS = new THREE.Mesh(this.straightWallGeom, this.woodMat);
        wallS.position.set(0, 0.27, 0.35);
        wallS.castShadow = true;
        wallS.receiveShadow = true;
        outer.add(wallS);
      }
      if (this.straightGrooveGeom && this.grooveMat) {
        const groove = new THREE.Mesh(this.straightGrooveGeom, this.grooveMat);
        groove.position.y = 0.08;
        outer.add(groove);
      }
      if (this.straightRailGeom && this.brassMat) {
        const rN = new THREE.Mesh(this.straightRailGeom, this.brassMat);
        rN.position.set(0, 0.47, -0.24);
        outer.add(rN);
        const rS = new THREE.Mesh(this.straightRailGeom, this.brassMat);
        rS.position.set(0, 0.47, 0.24);
        outer.add(rS);
      }
      return outer;
    }

    if (kind === "turn") {
      // Connects N (0,0,-0.47) and E (+0.47,0,0)
      if (this.turnBaseGeom && this.woodMat) {
        const base = new THREE.Mesh(this.turnBaseGeom, this.woodMat);
        base.position.y = -0.2;
        base.castShadow = true;
        base.receiveShadow = true;
        outer.add(base);
      }
      if (this.turnOuterXGeom && this.woodMat) {
        const wallS = new THREE.Mesh(this.turnOuterXGeom, this.woodMat);
        wallS.position.set(0, 0.27, 0.36);
        wallS.castShadow = true;
        outer.add(wallS);
      }
      if (this.turnOuterZGeom && this.woodMat) {
        const wallW = new THREE.Mesh(this.turnOuterZGeom, this.woodMat);
        wallW.position.set(-0.36, 0.27, -0.11);
        wallW.castShadow = true;
        outer.add(wallW);
      }
      if (this.turnInnerPostGeom && this.woodMat) {
        const post = new THREE.Mesh(this.turnInnerPostGeom, this.woodMat);
        post.position.set(0.36, 0.27, -0.36);
        post.castShadow = true;
        outer.add(post);
      }
      if (this.turnArcGeom && this.grooveMat) {
        const arc = new THREE.Mesh(this.turnArcGeom, this.grooveMat);
        arc.rotation.order = "YXZ";
        arc.rotation.x = Math.PI * 0.5;
        arc.rotation.y = -Math.PI * 0.5;
        arc.position.set(0.47, 0.14, -0.47);
        outer.add(arc);
      }
      if (this.turnArcGeom && this.brassMat) {
        const highlight = new THREE.Mesh(this.turnArcGeom, this.brassMat);
        highlight.rotation.order = "YXZ";
        highlight.rotation.x = Math.PI * 0.5;
        highlight.rotation.y = -Math.PI * 0.5;
        highlight.scale.set(1, 1, 0.35);
        highlight.position.set(0.47, 0.22, -0.47);
        outer.add(highlight);
      }
      return outer;
    }

    if (kind === "drop") {
      // rot=0: side entry from W (-X) -> B, and T -> B always open
      if (this.dropShaftGeom && this.shaftMat) {
        const shaft = new THREE.Mesh(this.dropShaftGeom, this.shaftMat);
        outer.add(shaft);
      }
      if (this.dropFunnelGeom && this.dropAccentMat) {
        const topRim = new THREE.Mesh(this.dropFunnelGeom, this.dropAccentMat);
        topRim.rotation.x = Math.PI * 0.5;
        topRim.position.y = 0.45;
        outer.add(topRim);
        const botRim = new THREE.Mesh(this.dropFunnelGeom, this.dropAccentMat);
        botRim.rotation.x = Math.PI * 0.5;
        botRim.position.y = -0.45;
        outer.add(botRim);
      }
      if (this.dropIntakeGeom && this.grooveMat) {
        const intake = new THREE.Mesh(this.dropIntakeGeom, this.grooveMat);
        intake.position.set(-0.23, 0.08, 0);
        outer.add(intake);
      }
      if (this.chevronGeom && this.dropAccentMat) {
        // Entry chevron pointing from W (-X) inward (+X)
        const chev = new THREE.Mesh(this.chevronGeom, this.dropAccentMat);
        chev.rotation.z = -Math.PI * 0.5;
        chev.position.set(-0.34, 0.42, 0);
        outer.add(chev);
      }
      if (this.shellGlassGeom && this.woodTranslucentMat) {
        const shell = new THREE.Mesh(this.shellGlassGeom, this.woodTranslucentMat);
        shell.renderOrder = 2;
        outer.add(shell);
      }
      return outer;
    }

    if (kind === "ramp") {
      // rot=0: T -> E (+X)
      if (this.rampChuteGeom && this.rampChuteMat) {
        const chute = new THREE.Mesh(this.rampChuteGeom, this.rampChuteMat);
        outer.add(chute);
      }
      if (this.rampFunnelGeom && this.rampAccentMat) {
        const topRing = new THREE.Mesh(this.rampFunnelGeom, this.rampAccentMat);
        topRing.rotation.x = Math.PI * 0.5;
        topRing.position.y = 0.45;
        outer.add(topRing);
      }
      if (this.chevronGeom && this.rampAccentMat) {
        const exitArrow = new THREE.Mesh(this.chevronGeom, this.rampAccentMat);
        exitArrow.rotation.z = -Math.PI * 0.5;
        exitArrow.position.set(0.35, 0.36, 0);
        outer.add(exitArrow);
      }
      if (this.shellGlassGeom && this.woodTranslucentMat) {
        const shell = new THREE.Mesh(this.shellGlassGeom, this.woodTranslucentMat);
        shell.renderOrder = 2;
        outer.add(shell);
      }
      return outer;
    }

    // kind === "cross": upper W<->E groove + orthogonal inner lower N<->S tunnel
    if (this.crossUpperTroughGeom && this.grooveMat) {
      const trough = new THREE.Mesh(this.crossUpperTroughGeom, this.grooveMat);
      trough.position.y = CROSS_UPPER_Y;
      outer.add(trough);
    }
    if (this.crossUpperRailGeom && this.brassMat) {
      const railN = new THREE.Mesh(this.crossUpperRailGeom, this.brassMat);
      railN.position.set(0, CROSS_UPPER_Y + 0.12, -0.22);
      outer.add(railN);
      const railS = new THREE.Mesh(this.crossUpperRailGeom, this.brassMat);
      railS.position.set(0, CROSS_UPPER_Y + 0.12, 0.22);
      outer.add(railS);
    }
    if (this.crossTunnelGeom && this.crossTunnelMat) {
      const tunnel = new THREE.Mesh(this.crossTunnelGeom, this.crossTunnelMat);
      tunnel.rotation.x = Math.PI * 0.5;
      tunnel.position.y = CROSS_LOWER_Y;
      outer.add(tunnel);
    }
    if (this.crossCollarGeom && this.crossCollarMat) {
      const colN = new THREE.Mesh(this.crossCollarGeom, this.crossCollarMat);
      colN.position.set(0, CROSS_LOWER_Y, -0.46);
      outer.add(colN);
      const colS = new THREE.Mesh(this.crossCollarGeom, this.crossCollarMat);
      colS.position.set(0, CROSS_LOWER_Y, 0.46);
      outer.add(colS);
    }
    if (this.shellGlassGeom && this.crossWoodMat) {
      const shell = new THREE.Mesh(this.shellGlassGeom, this.crossWoodMat);
      shell.renderOrder = 2;
      outer.add(shell);
    }
    return outer;
  }

  private syncBlocks(
    blocks: PlacedVoxelBlock[],
    changedKeys: Set<string>,
    animateMs: number,
  ): void {
    const incoming = new Map<string, PlacedVoxelBlock>();
    for (const blk of blocks) {
      incoming.set(coordKey(blk.r, blk.c, blk.z), blk);
    }

    // Remove deleted or replaced blocks
    for (const [key, vis] of Array.from(this.blockVisuals.entries())) {
      const next = incoming.get(key);
      if (
        !next ||
        next.kind !== vis.kind ||
        normalizeRot(next.kind, next.rot) !== vis.rot
      ) {
        this.blocksGroup.remove(vis.group);
        disposeObject3D(vis.group);
        this.blockVisuals.delete(key);
      }
    }

    let anyPop = false;
    for (const [key, blk] of incoming.entries()) {
      const normRot = normalizeRot(blk.kind, blk.rot);
      let vis = this.blockVisuals.get(key);
      if (!vis) {
        const grp = this.buildBlockGroup(blk.kind, normRot);
        this.voxelToWorld(blk.r, blk.c, blk.z, grp.position);
        const shouldPop = animateMs > 0 && changedKeys.has(key);
        if (shouldPop) {
          grp.scale.set(0.2, 0.2, 0.2);
          anyPop = true;
        }
        this.blocksGroup.add(grp);
        vis = {
          key,
          kind: blk.kind,
          rot: normRot,
          coord: { r: blk.r, c: blk.c, z: blk.z },
          group: grp,
          popActive: shouldPop,
        };
        this.blockVisuals.set(key, vis);
      } else {
        vis.popActive = animateMs > 0 && changedKeys.has(key);
        if (vis.popActive) {
          vis.group.scale.set(0.65, 0.65, 0.65);
          anyPop = true;
        } else {
          vis.group.scale.set(1, 1, 1);
        }
      }
    }

    if (anyPop && animateMs > 0) {
      this.popElapsed = 0;
      this.popDuration = Math.min(0.45, Math.max(0.12, animateMs / 1000));
    } else {
      this.popElapsed = 0;
      this.popDuration = 0;
    }
  }

  private nodeWorldPoint(
    node: SimPathNode,
    kindLookup: Map<string, MarbleRunBlockKind>,
  ): THREE.Vector3 {
    const base = this.voxelToWorld(node.r, node.c, node.z);
    const kind = kindLookup.get(coordKey(node.r, node.c, node.z));
    if (kind === "cross") {
      const face = node.entry_face ?? node.exit_face;
      if (face === "W" || face === "E") {
        base.y += CROSS_UPPER_Y + 0.08;
      } else if (face === "N" || face === "S") {
        base.y += CROSS_LOWER_Y;
      }
    } else if (kind === "straight" || kind === "turn") {
      base.y += 0.2;
    }
    return base;
  }

  private buildWorldPolyline(
    path: SimPathNode[],
    kindLookup: Map<string, MarbleRunBlockKind>,
    reason: string | undefined,
  ): THREE.Vector3[] {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < path.length; i++) {
      const node = path[i];
      const center = this.nodeWorldPoint(node, kindLookup);
      if (i > 0 && node.entry_face) {
        const [fx, fy, fz] = faceVector(node.entry_face);
        const entryPt = new THREE.Vector3(
          center.x + fx * 0.45,
          center.y + fy * 0.45,
          center.z + fz * 0.45,
        );
        if (pts.length === 0 || pts[pts.length - 1].distanceToSquared(entryPt) > 1e-4) {
          pts.push(entryPt);
        }
      }
      if (pts.length === 0 || pts[pts.length - 1].distanceToSquared(center) > 1e-4) {
        pts.push(center);
      }
    }
    if (reason === "out_of_bounds" && path.length > 0) {
      const last = path[path.length - 1];
      if (last.exit_face) {
        const [fx, fy, fz] = faceVector(last.exit_face);
        const end = pts[pts.length - 1].clone().add(
          new THREE.Vector3(fx * 0.55, fy * 0.55, fz * 0.55),
        );
        pts.push(end);
      }
    }
    return pts;
  }

  private syncTrail(
    simPath: SimPathNode[],
    kindLookup: Map<string, MarbleRunBlockKind>,
    lastSim: LastSimPayload | null | undefined,
  ): void {
    const key =
      simPath.length === 0
        ? ""
        : `${lastSim?.ok ? "1" : "0"}:${lastSim?.reason ?? ""}:${simPath
            .map((p) => `${p.r},${p.c},${p.z},${p.exit_face ?? ""}`)
            .join(";")}`;
    if (key === this.lastTrailKey) return;
    this.lastTrailKey = key;

    disposeObject3D(this.trailGroup);
    this.trailGroup.clear();

    if (simPath.length < 2) return;
    const pts = this.buildWorldPolyline(simPath, kindLookup, lastSim?.reason);
    if (pts.length < 2) return;

    const curve = new THREE.CatmullRomCurve3(pts, false, "catmullrom", 0.25);
    const tubeGeom = new THREE.TubeGeometry(curve, Math.max(12, pts.length * 4), 0.042, 8, false);
    const isOk = Boolean(lastSim?.ok);
    const tubeColor = isOk ? 0x34d399 : 0x38bdf8;
    const tubeMat = new THREE.MeshStandardMaterial({
      color: tubeColor,
      emissive: tubeColor,
      emissiveIntensity: isOk ? 0.65 : 0.45,
      roughness: 0.25,
      transparent: true,
      opacity: 0.82,
    });
    const tube = new THREE.Mesh(tubeGeom, tubeMat);
    tube.renderOrder = 3;
    this.trailGroup.add(tube);
  }

  private setBallAnimationPath(waypoints: THREE.Vector3[], durationSec: number): void {
    if (waypoints.length === 0) {
      this.hasBall = false;
      if (this.sphereMesh) this.sphereMesh.visible = false;
      return;
    }
    this.hasBall = true;
    this.ballWaypoints = waypoints;
    this.ballCumLengths = [0];
    let acc = 0;
    for (let i = 1; i < waypoints.length; i++) {
      acc += waypoints[i - 1].distanceTo(waypoints[i]);
      this.ballCumLengths.push(acc);
    }
    this.ballTotalLen = acc;
    this.ballAnimElapsed = 0;
    this.ballAnimDuration = acc > 1e-4 ? Math.max(0, durationSec) : 0;

    if (this.ballAnimDuration <= 0) {
      this.currentBallWorld.copy(waypoints[waypoints.length - 1]);
    } else {
      this.currentBallWorld.copy(waypoints[0]);
    }
    if (this.sphereMesh) {
      this.sphereMesh.position.copy(this.currentBallWorld);
      this.sphereMesh.visible = true;
    }
  }

  private sampleBallAt(tNorm: number, out: THREE.Vector3): THREE.Vector3 {
    const pts = this.ballWaypoints;
    if (pts.length === 0) return out.set(0, 0, 0);
    if (pts.length === 1 || this.ballTotalLen <= 1e-6) return out.copy(pts[pts.length - 1]);

    const dist = clamp(tNorm, 0, 1) * this.ballTotalLen;
    for (let i = 1; i < pts.length; i++) {
      const segEnd = this.ballCumLengths[i];
      if (dist <= segEnd || i === pts.length - 1) {
        const segStart = this.ballCumLengths[i - 1];
        const segLen = Math.max(1e-6, segEnd - segStart);
        const alpha = clamp((dist - segStart) / segLen, 0, 1);
        return out.lerpVectors(pts[i - 1], pts[i], alpha);
      }
    }
    return out.copy(pts[pts.length - 1]);
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const nextSig = buildMarbleRunSignature(snapshot);
    if (nextSig !== this.signature) {
      this.rebuildStaticBoard(snapshot);
      this.lastTrailKey = "";
      this.hasBall = false;
    }

    const st = (snapshot.state ?? {}) as unknown as Partial<MarbleRunState>;
    const meta = (snapshot.meta ?? {}) as MarbleRunMeta;
    const hint = (snapshot.anim_hint ?? {}) as MarbleRunHint;

    const blocks = Array.isArray(st.blocks) ? st.blocks : [];
    const changedKeys = new Set<string>();
    if (hint.type === "place" && Array.isArray(hint.changed)) {
      for (const ch of hint.changed) {
        changedKeys.add(coordKey(ch.r, ch.c, ch.z));
      }
    }
    this.syncBlocks(blocks, changedKeys, animateMs);

    const kindLookup = new Map<string, MarbleRunBlockKind>();
    for (const blk of blocks) {
      kindLookup.set(coordKey(blk.r, blk.c, blk.z), blk.kind);
    }

    this.solved = Boolean(meta.solved || hint.type === "solved");
    const lastSim = st.last_sim ?? null;
    const simPath =
      Array.isArray(hint.sim_path) && hint.sim_path.length > 0
        ? hint.sim_path
        : Array.isArray(lastSim?.path)
          ? lastSim.path
          : [];

    this.lastSimFailed = Boolean(lastSim && !lastSim.ok && simPath.length > 0);

    // Update checkpoint hit highlights
    const hitSet = new Set<string>();
    if (lastSim && Array.isArray(lastSim.checkpoints_hit)) {
      for (const cp of lastSim.checkpoints_hit) {
        hitSet.add(coordKey(cp.r, cp.c, cp.z));
      }
    }
    for (const cv of this.checkpointVisuals) {
      cv.hit = hitSet.has(cv.key);
      cv.mat.color.copy(cv.hit ? this.hitColor : this.goldColor);
      cv.mat.emissive.copy(cv.hit ? this.hitColor : this.goldColor);
      cv.mat.emissiveIntensity = cv.hit ? 0.95 : 0.65;
    }

    // Update trail line
    this.syncTrail(simPath, kindLookup, lastSim);

    // Update metallic chrome sphere position & roll animation
    const ballPos = st.ball_pos ?? null;
    const showSim = Boolean(
      ballPos ||
        ((hint.type === "simulate" || hint.type === "solved") && simPath.length > 0),
    );

    if (!showSim) {
      this.hasBall = false;
      this.ballWaypoints = [];
      this.ballAnimDuration = 0;
      if (this.sphereMesh) this.sphereMesh.visible = false;
      if (this.statusRingMesh) this.statusRingMesh.visible = false;
      return;
    }

    const durSec = animateMs > 0 ? clamp(animateMs / 1000, 0.08, 2.4) : 0;
    const fullPoly =
      simPath.length > 0
        ? this.buildWorldPolyline(simPath, kindLookup, lastSim?.reason)
        : [];

    if (ballPos) {
      const targetPt = this.voxelToWorld(ballPos.y, ballPos.x, ballPos.z);
      const bKey = coordKey(Math.round(ballPos.y), Math.round(ballPos.x), Math.round(ballPos.z));
      const bKind = kindLookup.get(bKey);
      if (bKind === "straight" || bKind === "turn") {
        targetPt.y += 0.2;
      } else if (bKind === "cross" && simPath.length > 0) {
        const approxIdx = clamp(
          Math.round(ballPos.progress * Math.max(0, simPath.length - 1)),
          0,
          simPath.length - 1,
        );
        const node = simPath[approxIdx];
        const f = node?.entry_face ?? node?.exit_face;
        if (f === "W" || f === "E") targetPt.y += CROSS_UPPER_Y + 0.08;
        else if (f === "N" || f === "S") targetPt.y += CROSS_LOWER_Y;
      }
      if (
        lastSim?.reason === "out_of_bounds" &&
        ballPos.progress >= 0.999 &&
        fullPoly.length > 0
      ) {
        targetPt.copy(fullPoly[fullPoly.length - 1]);
      }

      if (durSec > 0 && this.hasBall) {
        this.setBallAnimationPath([this.currentBallWorld.clone(), targetPt], durSec);
      } else if (durSec > 0 && fullPoly.length >= 2 && ballPos.progress >= 0.99) {
        this.setBallAnimationPath(fullPoly, durSec);
      } else {
        this.setBallAnimationPath([targetPt], 0);
      }
    } else if (fullPoly.length > 0) {
      this.setBallAnimationPath(fullPoly, durSec);
    }

    // Status flash ring at final node (red flash on fail, emerald glow on solved)
    if (this.statusRingMesh && this.statusRingMat) {
      const atEnd = !ballPos || ballPos.progress >= 0.99;
      if (this.solved && atEnd && st.goal) {
        const gp = this.voxelToWorld(st.goal.r, st.goal.c, st.goal.z);
        this.statusRingMesh.position.set(gp.x, gp.y + 0.54, gp.z);
        this.statusRingMat.color.copy(this.solveColor);
        this.statusRingMat.emissive.copy(this.solveColor);
        this.statusRingMesh.visible = true;
      } else if (this.lastSimFailed && atEnd && lastSim?.stop_voxel) {
        const sv = lastSim.stop_voxel;
        const sp = this.voxelToWorld(sv.r, sv.c, sv.z);
        this.statusRingMesh.position.set(sp.x, sp.y + 0.05, sp.z);
        this.statusRingMat.color.copy(this.failColor);
        this.statusRingMat.emissive.copy(this.failColor);
        this.statusRingMesh.visible = true;
      } else {
        this.statusRingMesh.visible = false;
      }
    }

    if (this.sphereMat) {
      if (this.solved && (!ballPos || ballPos.progress >= 0.99)) {
        this.sphereMat.emissive.copy(this.solveColor);
        this.sphereMat.emissiveIntensity = 0.45;
      } else if (this.lastSimFailed && (!ballPos || ballPos.progress >= 0.99)) {
        this.sphereMat.emissive.copy(this.failColor);
        this.sphereMat.emissiveIntensity = 0.45;
      } else {
        this.sphereMat.emissive.setHex(0x000000);
        this.sphereMat.emissiveIntensity = 0;
      }
    }
  }

  update(dt: number): void {
    const safeDt = Math.max(0, Math.min(0.25, dt));
    this.clockSec += safeDt;

    // Pop-in animation for newly placed/updated blocks
    if (this.popDuration > 0) {
      this.popElapsed = Math.min(this.popDuration, this.popElapsed + safeDt);
      const t = easeOutCubic(this.popElapsed / this.popDuration);
      const scale = 0.2 + 0.8 * t;
      for (const vis of this.blockVisuals.values()) {
        if (vis.popActive) {
          vis.group.scale.set(scale, scale, scale);
          if (this.popElapsed >= this.popDuration) {
            vis.group.scale.set(1, 1, 1);
            vis.popActive = false;
          }
        }
      }
      if (this.popElapsed >= this.popDuration) {
        this.popDuration = 0;
      }
    }

    // Hover & gently spin checkpoint rings
    for (let i = 0; i < this.checkpointVisuals.length; i++) {
      const cv = this.checkpointVisuals[i];
      const phase = this.clockSec * 2.6 + i * 1.1;
      cv.ring.position.y = cv.baseY + Math.sin(phase) * 0.045;
      cv.ring.rotation.z = this.clockSec * (cv.hit ? 1.8 : 0.85);
      const pulse = cv.hit ? 1.04 + 0.06 * Math.sin(phase * 1.5) : 1.0;
      cv.ring.scale.set(pulse, pulse, pulse);
    }

    // Smooth sphere rolling along waypoints
    if (this.hasBall && this.ballAnimDuration > 0 && this.sphereMesh) {
      this.ballAnimElapsed = Math.min(this.ballAnimDuration, this.ballAnimElapsed + safeDt);
      const rawT = this.ballAnimElapsed / this.ballAnimDuration;
      const eased = this.ballWaypoints.length > 2 ? rawT : easeInOutCubic(rawT);
      this.sampleBallAt(eased, this.tmpVec);
      const dx = this.tmpVec.x - this.currentBallWorld.x;
      const dz = this.tmpVec.z - this.currentBallWorld.z;
      this.currentBallWorld.copy(this.tmpVec);
      this.sphereMesh.position.copy(this.currentBallWorld);
      this.sphereMesh.rotation.z -= dx / SPHERE_RADIUS;
      this.sphereMesh.rotation.x += dz / SPHERE_RADIUS;
      if (this.ballAnimElapsed >= this.ballAnimDuration) {
        this.ballAnimDuration = 0;
      }
    }

    // Pulse fail / solved ring and goal beacon
    if (this.statusRingMesh?.visible && this.statusRingMat) {
      const speed = this.solved ? 3.5 : 6.0;
      const wave = 0.5 + 0.5 * Math.sin(this.clockSec * speed);
      const sc = 0.92 + 0.22 * wave;
      this.statusRingMesh.scale.set(sc, sc, 1);
      this.statusRingMat.opacity = 0.45 + 0.5 * wave;
      this.statusRingMat.emissiveIntensity = 0.55 + 0.65 * wave;
    }

    if (this.goalGlowMat) {
      const wave = 0.5 + 0.5 * Math.sin(this.clockSec * (this.solved ? 5.0 : 2.2));
      this.goalGlowMat.emissiveIntensity = this.solved
        ? 0.85 + 0.65 * wave
        : 0.4 + 0.25 * wave;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.staticGroup.clear();
    this.blocksGroup.clear();
    this.checkpointsGroup.clear();
    this.trailGroup.clear();
    this.blockVisuals.clear();
    this.checkpointVisuals = [];

    const sharedGeoms: (THREE.BufferGeometry | null)[] = [
      this.padGeom,
      this.labelPlaneGeom,
      this.obstacleGeom,
      this.obstacleBandGeom,
      this.fixedBodyGeom,
      this.spacerGeom,
      this.spacerBandGeom,
      this.straightBaseGeom,
      this.straightWallGeom,
      this.straightGrooveGeom,
      this.straightRailGeom,
      this.turnBaseGeom,
      this.turnArcGeom,
      this.turnOuterXGeom,
      this.turnOuterZGeom,
      this.turnInnerPostGeom,
      this.shellGlassGeom,
      this.dropShaftGeom,
      this.dropFunnelGeom,
      this.dropIntakeGeom,
      this.chevronGeom,
      this.rampChuteGeom,
      this.rampFunnelGeom,
      this.crossUpperTroughGeom,
      this.crossUpperRailGeom,
      this.crossTunnelGeom,
      this.crossCollarGeom,
      this.checkpointRingGeom,
    ];
    for (const g of sharedGeoms) {
      g?.dispose();
    }

    const sharedMats: (THREE.Material | null)[] = [
      this.padMatA,
      this.padMatB,
      this.obstacleMat,
      this.obstacleBandMat,
      this.startMat,
      this.startAccentMat,
      this.goalMat,
      this.portDarkMat,
      this.woodMat,
      this.woodTranslucentMat,
      this.crossWoodMat,
      this.spacerMat,
      this.spacerBandMat,
      this.grooveMat,
      this.brassMat,
      this.shaftMat,
      this.dropAccentMat,
      this.rampChuteMat,
      this.rampAccentMat,
      this.crossTunnelMat,
      this.crossCollarMat,
      this.ghostPostMat,
    ];
    for (const m of sharedMats) {
      m?.dispose();
    }

    disposeSharedMaterialMap(this.labelMaterials);

    this.padGeom = null;
    this.labelPlaneGeom = null;
    this.obstacleGeom = null;
    this.obstacleBandGeom = null;
    this.fixedBodyGeom = null;
    this.spacerGeom = null;
    this.spacerBandGeom = null;
    this.straightBaseGeom = null;
    this.straightWallGeom = null;
    this.straightGrooveGeom = null;
    this.straightRailGeom = null;
    this.turnBaseGeom = null;
    this.turnArcGeom = null;
    this.turnOuterXGeom = null;
    this.turnOuterZGeom = null;
    this.turnInnerPostGeom = null;
    this.shellGlassGeom = null;
    this.dropShaftGeom = null;
    this.dropFunnelGeom = null;
    this.dropIntakeGeom = null;
    this.chevronGeom = null;
    this.rampChuteGeom = null;
    this.rampFunnelGeom = null;
    this.crossUpperTroughGeom = null;
    this.crossUpperRailGeom = null;
    this.crossTunnelGeom = null;
    this.crossCollarGeom = null;
    this.checkpointRingGeom = null;

    this.padMatA = null;
    this.padMatB = null;
    this.obstacleMat = null;
    this.obstacleBandMat = null;
    this.startMat = null;
    this.startAccentMat = null;
    this.goalMat = null;
    this.portDarkMat = null;
    this.woodMat = null;
    this.woodTranslucentMat = null;
    this.crossWoodMat = null;
    this.spacerMat = null;
    this.spacerBandMat = null;
    this.grooveMat = null;
    this.brassMat = null;
    this.shaftMat = null;
    this.dropAccentMat = null;
    this.rampChuteMat = null;
    this.rampAccentMat = null;
    this.crossTunnelMat = null;
    this.crossCollarMat = null;
    this.ghostPostMat = null;

    this.sphereMesh = null;
    this.sphereMat = null;
    this.statusRingMesh = null;
    this.statusRingMat = null;
    this.goalGlowMat = null;
    this.ballWaypoints = [];
    this.ballCumLengths = [];
    this.hasBall = false;
    this.signature = "";
    this.lastTrailKey = "";
  }
}

registerScene("marble_run", () => new MarbleRunSceneRenderer());
